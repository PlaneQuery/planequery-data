"""Compare lookup coverage and stability by months since the first recorded landing.

Use unseeded historical evaluations with a fixed dated model. A second
set may include direct filings through each cutoff. Agreement between
replays is a stability check and cannot verify the aircraft's identity.
See replays.md for inputs and limitations.
"""

from __future__ import annotations

import argparse
import json
import sys
from calendar import monthrange
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.local import CATALOGUE

C = pl.col
KEY = "pia_icao"
TARGET = "predicted_icao"
AGES = [0, 1, 3, 6, 12]
TYPES = {KEY: pl.String, TARGET: pl.String, "in_catalogue": pl.Boolean}


def month(d: date) -> int:
    return d.year * 12 + d.month - 1


def is_end(d: date) -> bool:
    return d.day == monthrange(d.year, d.month)[1]


def landing_days(prepared: Path) -> pl.DataFrame:
    rows = pl.read_parquet(prepared / "pia.parquet", columns=["icao", "landing_time"])
    if any(rows.null_count().row(0)):
        raise ValueError("Missing alias or landing time")
    return rows.select(pia_icao="icao", landed=C("landing_time").dt.date())


def read_run(
    path: Path,
    cutoff: date,
    counts: dict,
    catalogue: set[str],
    model: dict,
    *,
    direct: bool,
):
    info = json.loads((path / "metrics.json").read_text())
    if (
        info.get("as_of") != cutoff.isoformat()
        or info.get("since")
        or info.get("known_mappings_supplied") != 0
        or info.get("pia_callsigns_hidden")
        or info.get("service_callsigns_only")
        or info.get("aircraft_types")
        or info.get("filing_links")
        or bool(info.get("plan_input")) != direct
        or (direct and Path(info["plan_input"]).name != "registrations.parquet")
    ):
        raise ValueError(f"Unexpected date, seed or source settings in {path}")
    if (
        not model.get("model_sha256")
        or info.get("model_sha256") != model["model_sha256"]
        or date.fromisoformat(model["as_of"]) > cutoff
    ):
        raise ValueError(f"Late or different model in {path}")
    status = pl.read_csv(
        path / "diagnostics.csv",
        schema_overrides={KEY: pl.String, "in_catalogue": pl.Boolean},
        columns=[KEY, "in_catalogue", "flight_count"],
    )
    roster = catalogue | counts.keys()
    recorded = dict(status.select(KEY, "flight_count").rows())
    if (
        len(recorded) != len(status)
        or status["in_catalogue"].has_nulls()
        or set(recorded) != roster
        or any(n != counts.get(k, 0) for k, n in recorded.items())
        or set(status.filter("in_catalogue")[KEY]) != catalogue
        or info["catalogue"] != len(catalogue)
        or info["catalogue_with_flights"] != len(catalogue & counts.keys())
        or info["all_flown"] != len(counts)
        or info["catalogue_flight_rows"] != sum(counts.get(k, 0) for k in catalogue)
    ):
        raise ValueError(f"Unexpected flight counts or catalogue in {path}")
    rows = pl.read_csv(path / "uncontested.csv", schema_overrides=TYPES)
    assigned = rows.select(KEY, TARGET, "in_catalogue")
    if (
        any(assigned.null_count().row(0))
        or len(rows) != rows.n_unique(KEY)
        or not set(rows[KEY]) <= roster
        or any(k in roster or not k for k in rows[TARGET])
        or any(
            (k in catalogue) != inc
            for k, inc in rows.select(KEY, "in_catalogue").rows()
        )
        or len(rows)
        != info["coverage_by_population"]["catalogue_plus_flown"]["uncontested"][
            "matched"
        ]
        or rows["in_catalogue"].sum()
        != info["uncontested_identities"]["catalogue_matches"]
        or rows["scope_start"].count()
        or rows["scope_end"].count()
    ):
        raise ValueError(f"Inconsistent or dated address lookup in {path}")
    return dict(rows.select(KEY, TARGET).rows()), info


def read_series(study: Path, runs: Path, direct_runs: Path):
    """Pair the two runs, sharing the baseline only before the first filing."""
    flights = landing_days(study / "flight/prepared")
    first = dict(flights.group_by(KEY).agg(C("landed").min()).rows())
    catalogue = set(
        pl.read_csv(CATALOGUE, schema_overrides={"icao": pl.String})["icao"]
    )
    model = json.loads((study / "controls/fit2024.txt.json").read_text())
    filings = pl.read_parquet(study / "tracked-signals/registrations.parquet")
    if (
        not len(filings)
        or filings["day"].has_nulls()
        or ("via_route" in filings and filings["via_route"].any())
    ):
        raise ValueError("Need dated direct filings")
    first_plan = filings["day"].min()
    frames = []
    for path in sorted(p for p in runs.glob("20??-??-??") if p.is_dir()):
        cutoff = date.fromisoformat(path.name)
        counts = dict(flights.filter(C("landed") <= cutoff).group_by(KEY).len().rows())
        base, info = read_run(path, cutoff, counts, catalogue, model, direct=False)
        combined = base
        if cutoff >= first_plan:
            combined, other = read_run(
                direct_runs / path.name, cutoff, counts, catalogue, model, direct=True
            )
            if any(
                info[k] != other[k]
                for k in (
                    "policy",
                    "flight_rows",
                    "ordinary_icaos",
                    "callsign_input",
                    "altitudes",
                    "lower_altitudes",
                    "signatures",
                    "aircraft_register",
                    "handoff_traces",
                )
            ):
                raise ValueError(f"Different evaluation settings at {cutoff}")
        for alias in sorted(counts):
            frames.append(
                (
                    alias,
                    alias in catalogue,
                    first[alias],
                    cutoff,
                    counts[alias],
                    base.get(alias),
                    combined.get(alias),
                )
            )
    if not frames:
        raise ValueError("No dated results with flights")
    return pl.DataFrame(
        frames,
        schema={
            KEY: pl.String,
            "in_catalogue": pl.Boolean,
            "first_landing": pl.Date,
            "cutoff": pl.Date,
            "flights": pl.UInt32,
            "without": pl.String,
            "with_direct": pl.String,
        },
        orient="row",
    )


def monthly(frame: pl.DataFrame) -> pl.DataFrame:
    same = (C("without") == C("with_direct")).fill_null(False)
    assigned = C("with_direct").is_not_null()
    base = C("without").is_not_null()
    return (
        frame.group_by("in_catalogue", "cutoff")
        .agg(
            flown=pl.len(),
            without=base.sum(),
            with_direct=assigned.sum(),
            same=same.sum(),
            gained=(~base & assigned).sum(),
            lost=(base & ~assigned).sum(),
            changed=(base & assigned & ~same).sum(),
            flights=C("flights").sum(),
            covered=C("flights").filter(assigned).sum(),
        )
        .sort("in_catalogue", "cutoff")
    )


def follow(frame: pl.DataFrame) -> pl.DataFrame:
    """Use only month ends, including months where the solver abstained."""
    dates = sorted(day for day in set(frame["cutoff"]) if is_end(day))
    if not dates or month(dates[-1]) - month(dates[0]) + 1 != len(dates):
        raise ValueError("Need consecutive month ends")
    if frame.n_unique([KEY, "cutoff"]) != len(frame):
        raise ValueError("Expected a single outcome per alias and cutoff")
    records = []
    first_month = month(dates[0])
    last_month = month(dates[-1])
    for (alias,), group in (
        frame.filter(C("cutoff").is_in(dates))
        .sort(KEY, "cutoff")
        .group_by(KEY, maintain_order=True)
    ):
        first = group["first_landing"][0]
        if month(first) < first_month:
            continue
        if (
            group["first_landing"].n_unique() != 1
            or month(first) + len(group) - 1 != last_month
            or group["cutoff"][0] < first
        ):
            raise ValueError(f"Incomplete follow-up for {alias}")
        for variant in ("without", "with_direct"):
            targets = set()
            for age, (day, target) in enumerate(group.select("cutoff", variant).rows()):
                if target:
                    targets.add(target)
                if age in AGES:
                    records.append(
                        (
                            alias,
                            group["in_catalogue"][0],
                            first,
                            variant,
                            age,
                            day,
                            last_month - month(first),
                            target,
                            bool(target),
                            bool(targets),
                            len(targets) > 1,
                        )
                    )
    return pl.DataFrame(
        records,
        schema={
            KEY: pl.String,
            "in_catalogue": pl.Boolean,
            "first_landing": pl.Date,
            "condition": pl.String,
            "month": pl.Int32,
            "cutoff": pl.Date,
            "months_available": pl.Int32,
            TARGET: pl.String,
            "assigned": pl.Boolean,
            "ever": pl.Boolean,
            "changed": pl.Boolean,
        },
        orient="row",
    )


def by_age(data: pl.DataFrame, since: date) -> pl.DataFrame:
    if since.day != 1:
        raise ValueError("Start cohorts on the first of a month")
    available = data.filter(C("first_landing") >= since)
    rows = pl.concat(
        [
            available.with_columns(cohort=pl.lit("available")),
            *(
                available.filter(
                    C("months_available") >= m, C("month") <= m
                ).with_columns(cohort=pl.lit(f"fixed_{m}"))
                for m in (6, 12)
            ),
        ]
    )
    return (
        rows.group_by("cohort", "condition", "in_catalogue", "month")
        .agg(
            n=pl.len(),
            assigned=C("assigned").sum(),
            ever=C("ever").sum(),
            changed=C("changed").sum(),
            no_longer=(C("ever") & ~C("assigned")).sum(),
            coverage=C("assigned").mean(),
        )
        .sort("cohort", "condition", "in_catalogue", "month")
    )


def run(study, runs, direct_runs, since, output):
    table = read_series(study, runs, direct_runs)
    histories = follow(table)
    counts = by_age(histories, since)
    if counts.is_empty():
        raise ValueError("No new aliases with complete months")
    output.mkdir(exist_ok=False, parents=True, mode=0o700)
    table.write_parquet(output / "outcomes.parquet")
    histories.write_parquet(output / "follow.parquet")
    monthly(table).write_csv(output / "monthly.csv")
    counts.write_csv(output / "age.csv")
    print("Dated outcomes", len(table), "ages", len(histories))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "runs", "direct-runs", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--since", type=date.fromisoformat, default=date(2025, 1, 1))
    run(**vars(parser.parse_args()))
