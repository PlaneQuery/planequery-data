"""Attach an offline evaluation to just the flight rows it evaluated.

Only lookup_icao is a whole-address answer. Keep the observed span and
the single-day registration in separate columns. Neither is an anchor.
The prepared row number is zero based, before filtering on either date.
With a source audit, suppress assignments on suspected rebroadcasts.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pia.local import flight_window

C = pl.col
ID = "pia_icao"
TARGET = "predicted_icao"
TIMES = ["takeoff_time", "landing_time"]
BOUNDS = ["scope_start", "scope_end"]
DAY = [ID, "day"]


def _read(folder, name, **fields):
    schema = {ID: pl.String, "in_catalogue": pl.Boolean, **fields}
    return pl.read_csv(
        folder / f"{name}.csv", columns=list(schema), schema_overrides=schema
    ).select(*schema)


def _claims(folder, name, **fields):
    data = _read(folder, name, predicted_icao=pl.String, **fields)
    key = DAY if "day" in fields else [ID]
    if (
        data.n_unique(key) != len(data)
        or data.select(pl.any_horizontal(C(*key, TARGET).is_null()).any()).item()
        or data.filter(
            (C(ID) == C(TARGET)) | ~C(TARGET).str.contains(r"^[a-f0-9]{6}$")
        ).height
    ):
        raise ValueError(f"Invalid or repeated prediction in {name}")
    return data


def _decisions(folder: Path, expected: pl.DataFrame) -> pl.DataFrame:
    bounds = dict.fromkeys(BOUNDS, pl.Date)
    lookup = _claims(
        folder,
        "uncontested",
        **bounds,
        timeline_compatible=pl.Boolean,
        registered_serials=pl.Int64,
        reason=pl.String,
    )
    accepted = _claims(folder, "accepted", **bounds, reason=pl.String)
    if (
        lookup.filter(pl.any_horizontal(C(*BOUNDS).is_not_null())).height
        or lookup["timeline_compatible"].has_nulls()
    ):
        raise ValueError("Expected unscoped lookup rows with a timeline flag")
    for frame in (lookup, accepted):
        if frame.join(expected, on=[ID, "in_catalogue"], how="anti").height:
            raise ValueError("Different evaluation populations")
    dated = accepted.filter(pl.any_horizontal(C(*BOUNDS).is_not_null()))
    if (
        accepted.filter(C("reason") == "observed_span").height != len(dated)
        or dated.filter(
            pl.any_horizontal(C(*BOUNDS, "reason").is_null())
            | (C("scope_start") > C("scope_end"))
            | (C("reason") != "observed_span")
        ).height
        or dated.join(lookup, on=ID, how="semi").height
    ):
        raise ValueError("Invalid or conflicting scope")
    # Overlap-only links are absent from accepted.csv. Compatible
    # timelines must agree with both files.
    if (
        lookup.filter("timeline_compatible")
        .join(accepted, on=[ID, TARGET], how="anti")
        .height
    ):
        raise ValueError("Timeline disagrees with accepted assignment")
    return expected.join(
        lookup.select(
            ID,
            "timeline_compatible",
            "registered_serials",
            lookup_icao=TARGET,
            lookup_reason="reason",
        ),
        on=ID,
        how="left",
        validate="1:1",
    ).join(
        dated.select(ID, *BOUNDS, span_icao=TARGET), on=ID, how="left", validate="1:1"
    )


def _registration_days(folder: Path, flights: pl.DataFrame) -> pl.DataFrame:
    source = folder / "registration_days.csv"
    if not source.is_file():
        if (folder / "registration_days.json").exists():
            raise ValueError("Missing registration_days.csv")
        return flights.with_columns(
            day_icao=pl.lit(None, pl.String), day_source=pl.lit(None, pl.String)
        )
    days = _claims(
        folder,
        "registration_days",
        day=pl.Date,
        source=pl.String,
        support_days=pl.Int64,
        flight_rows=pl.Int64,
    )
    # A flight spanning midnight blocks every UTC day it touches. Do
    # not propagate an observation to a different day or fill a gap.
    blocked = (
        flights.filter(
            (C("takeoff_time") >= C("landing_time"))
            | (C("day") != C("landing_time").dt.date())
        )
        .select(ID, pl.date_ranges("day", C("landing_time").dt.date()).alias("day"))
        .explode("day", empty_as_null=False)
    )
    key = [*DAY, "in_catalogue"]
    totals = flights.group_by(key).len(name="flight_rows")
    if (
        days.filter((C("support_days") < 2).fill_null(True)).height
        or days.join(blocked, on=DAY, how="semi").height
        or days.join(totals, on=[*key, "flight_rows"], how="anti").height
    ):
        raise ValueError("Registration dates do not match complete flight days")
    rows = flights.join(
        days.select(*DAY, day_icao=TARGET, day_source="source"),
        on=DAY,
        how="left",
        validate="m:1",
    )
    if rows.filter(C("day_icao") != pl.coalesce("lookup_icao", "span_icao")).height:
        raise ValueError("Registration day conflicts with another assignment")
    return rows


def _apply_sources(
    rows: pl.DataFrame, original: pl.DataFrame, source_audit: Path
) -> pl.DataFrame:
    """Check the full input order before applying a possibly date-limited export."""
    keys = ["prepared_row", ID, *TIMES]
    audit = pl.read_parquet(source_audit).sort("prepared_row")
    if not audit.select(keys).equals(original.select(keys)):
        raise ValueError("Source audit does not match the prepared rows")
    fields = ["radio_check", "direct_positions", "relayed_positions", "aligned_times"]
    label = C("radio_check")
    direct = C("direct_positions") > 0
    relay = C("relayed_positions") > 0
    aligned = C("aligned_times") > 0
    # A partial interval can have positions of any type. A supported
    # relay takes precedence even if only one of two days was readable.
    valid = (
        pl.when(aligned & direct)
        .then(label == "mixed_relay")
        .when(aligned)
        .then(label == "suspect_relay")
        .when(direct)
        .then(label.is_in(["direct", "partial"]))
        .when(relay)
        .then(label.is_in(["relay_only", "relay_and_other", "partial"]))
        .otherwise(label.is_in(["unobserved", "other", "partial"]))
    )
    if (
        not all(audit.schema[k].is_integer() for k in fields[1:])
        or len(audit.drop_nulls(fields)) != len(audit)
        or audit.filter(
            ~valid
            | pl.any_horizontal(C(*fields[1:]) < 0)
            | (C("aligned_times") > C("relayed_positions"))
        ).height
    ):
        raise ValueError("Inconsistent radio source audit")
    result = rows.join(
        audit.select("prepared_row", *fields),
        on="prepared_row",
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    # The neighbouring address explains a position. It is never an
    # alternate assignment. Clear every kind of attribution on this row.
    return result.with_columns(
        pl.when(C("radio_check") != "suspect_relay").then(C(k)).alias(k)
        for k in (
            "lookup_icao",
            "lookup_reason",
            "timeline_compatible",
            "registered_serials",
            "span_icao",
            *BOUNDS,
            "day_icao",
            "day_source",
        )
    )


def flight_lookups(
    prepared: Path, results: Path, *, source_audit: Path | None = None
) -> pl.DataFrame:
    """Preserve every evaluated PIA row, including every abstention."""
    metrics = json.loads((results / "metrics.json").read_text())
    manifest = json.loads((prepared / "manifest.json").read_text())
    manifest.pop("input_files", None)
    if manifest != metrics["flight_cache"]:
        raise ValueError("Different prepared flight cache")
    since, through = (
        date.fromisoformat(metrics[k]) if metrics[k] else None
        for k in ("since", "as_of")
    )
    raw = (
        pl.read_parquet(prepared / "pia.parquet", columns=["icao", *TIMES])
        .with_row_index("prepared_row")
        .rename({"icao": ID})
    )
    inputs = flight_window(raw, through, since)
    expected = _read(results, "diagnostics", flight_count=pl.Int64)
    observed = inputs.group_by(ID).len().sort(ID)
    flown = expected.filter(C("flight_count") > 0).select(ID, "flight_count").sort(ID)
    if (
        expected[ID].n_unique() != len(expected)
        or expected.drop_nulls().height != len(expected)
        or expected.filter(C("flight_count") < 0).height
        or not observed.rename({"len": "flight_count"}).equals(flown)
        or inputs.drop_nulls().height != len(inputs)
        or len(expected.filter("in_catalogue")) != metrics["catalogue"]
    ):
        raise ValueError("Flight counts differ from the evaluation")
    decisions = _decisions(results, expected)
    rows = inputs.join(
        decisions.drop("flight_count"), on=ID, how="left", validate="m:1"
    )
    rows = rows.with_columns(day=C("takeoff_time").dt.date())
    inside = (
        (C("takeoff_time") <= C("landing_time"))
        & (C("day") >= C("scope_start"))
        & (C("landing_time").dt.date() <= C("scope_end"))
    )
    rows = rows.with_columns(pl.when(inside).then(C("span_icao")).alias("span_icao"))
    rows = _registration_days(results, rows).drop("day").sort("prepared_row")
    catalogue = rows.filter("in_catalogue")
    check = metrics["uncontested_identities"]
    if (
        len(rows) != len(inputs)
        or len(catalogue) != metrics["catalogue_flight_rows"]
        or catalogue[ID].n_unique() != metrics["catalogue_with_flights"]
        or decisions.filter("in_catalogue")["lookup_icao"].count()
        != check["catalogue_matches"]
        or catalogue["lookup_icao"].count()
        != check["activity"]["assigned_catalogue_flight_rows"]
        or catalogue.filter("timeline_compatible").height
        != check["timelines"]["catalogue_flight_rows"]
    ):
        raise ValueError("Result totals differ from the evaluation")
    if source_audit is not None:
        return _apply_sources(rows, raw, source_audit)
    return rows


def counts(rows: pl.DataFrame) -> dict[str, int]:
    """Count each row at most once, preferring whole-address evidence."""
    return {
        "flight_rows": len(rows),
        "lookup": rows["lookup_icao"].count(),
        "span": rows["span_icao"].count(),
        "day_only": rows.filter(
            C("lookup_icao").is_null(),
            C("span_icao").is_null(),
            C("day_icao").is_not_null(),
        ).height,
        "unassigned": rows.filter(
            pl.all_horizontal(C("lookup_icao", "span_icao", "day_icao").is_null())
        ).height,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "results", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--source-audit",
        type=Path,
        help="Use sources.parquet from audit_flight_sources.py to withhold suspected rebroadcasts",
    )
    args = parser.parse_args()
    rows = flight_lookups(args.prepared, args.results, source_audit=args.source_audit)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows.write_parquet(args.output / "flights.parquet")
    rows.write_csv(args.output / "flights.csv")
    totals = {"catalogue": counts(rows.filter("in_catalogue")), "all": counts(rows)}
    (args.output / "counts.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(totals)
