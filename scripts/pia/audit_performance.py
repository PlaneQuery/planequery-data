"""Flag proposed matches that warrant a closer look at the original tracks.

This full-window audit uses the daily measurements made by scan_signatures.py.
The speed limit here is an empirical review threshold. Winds, equipment changes,
reporting errors, model name collisions and address reuse can all affect it.
An unflagged or unmeasured proposal is not confirmation of a match.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pia.airframes import read_register, registered_airframes

C = pl.col
DAYS = 5
MIN_PEERS = 20
MIN_EXCESS_KT = 50
MIN_RATIO = 1.30
PAIR = ["pia_icao", "predicted_icao"]


def registrations(register: pl.DataFrame) -> pl.DataFrame:
    """Use one valid, self-consistent aircraft key throughout the register."""
    codes = set(register["icao"].drop_nulls())
    stable = registered_airframes(register, codes)
    return (
        pl.DataFrame(
            [(address, model, key) for address, (_, model, _, key) in stable.items()],
            schema={"icao": pl.String, "model": pl.String, "key": pl.String},
            orient="row",
        )
        .with_columns(C("model").str.to_uppercase().str.replace_all("[^A-Z0-9]", ""))
        .filter(C("model") != "")
    )


def profiles(days: pl.LazyFrame) -> pl.DataFrame:
    """Each date gets one vote. Keep missing measurements separate from zeros."""
    speed = C("p95_gs").filter(C("p95_gs").is_finite())
    status = C("nic_baro")
    data = (
        days.group_by("icao")
        .agg(
            rows=pl.len(),
            dates=C("day").drop_nulls().n_unique(),
            speed_days=speed.len(),
            typical_kt=speed.quantile(0.5, interpolation="nearest"),
            status_days=status.count(),
            low=status.min(),
            high=status.max(),
        )
        .collect(engine="streaming")
    )
    if data.filter(C("icao").is_null() | (C("dates") != C("rows"))).height:
        raise ValueError("Expected one daily record per address and date")
    return data.select(
        "icao",
        "speed_days",
        "typical_kt",
        "status_days",
        constant_nic_baro=pl.when(
            (C("status_days") >= DAYS)
            & (C("low") == C("high"))
            & C("low").is_in([0, 1])
        ).then(C("low").cast(pl.Int8, strict=False)),
    )


def panel(
    roster: pl.DataFrame, measurements: pl.DataFrame, excluded: set[str]
) -> dict[str, list[tuple[float, str]]]:
    """Exclude aliases, lookup targets, reused airframes and short histories."""
    others = (
        roster.filter(
            pl.len().over("key") == 1,
            ~C("icao").is_in(sorted(excluded)),
        )
        .join(measurements, on="icao", validate="1:1")
        .filter(C("speed_days") >= DAYS, C("typical_kt").is_finite())
        .select("model", "typical_kt", "icao")
        .sort("model", "typical_kt", "icao")
    )
    result = defaultdict(list)
    for model, speed, code in others.iter_rows():
        result[model].append((speed, code))
    return dict(result)


def benchmark(
    peers: list[tuple[float, str]], subject: str, target: str
) -> tuple[int, float | None]:
    """Nearest-rank 95th percentile, excluding both addresses, even on ties."""
    values = [speed for speed, code in peers if code != subject and code != target]
    n = len(values)
    if n < MIN_PEERS:
        return n, None
    return n, values[(95 * n - 1) // 100]


def proposals(directory: Path) -> tuple[pl.DataFrame, set[str]]:
    """Keep weak proposals separate from published or withheld identities."""

    def read(name: str) -> pl.DataFrame:
        fields = {
            "pia_icao": pl.String,
            "predicted_icao": pl.String,
            "in_catalogue": pl.Boolean,
            "reason": pl.String,
        }
        frame = pl.read_csv(
            directory / name, columns=list(fields), schema_overrides=fields
        )
        if frame["pia_icao"].n_unique() != len(frame) or frame["pia_icao"].null_count():
            raise ValueError("Expected one decision per alias")
        return frame

    diagnostics = read("diagnostics.csv")
    identities = read("identities.csv")
    lookups = read("uncontested.csv")
    if (
        lookups.join(identities, on=[*PAIR, "in_catalogue"], how="anti").height
        or identities.join(
            diagnostics, on=["pia_icao", "in_catalogue"], how="anti"
        ).height
    ):
        raise ValueError("Inconsistent lookup and decision files")
    withheld = identities.join(lookups, on="pia_icao", how="anti")
    weak = diagnostics.filter(C("reason") == "weak_evidence").join(
        identities, on="pia_icao", how="anti"
    )
    records = pl.concat(
        [
            frame.select(*PAIR, "in_catalogue", "reason", selection=pl.lit(name))
            for name, frame in (
                ("lookup", lookups),
                ("withheld", withheld),
                ("weak", weak),
            )
        ]
    )
    if records.filter(
        C("predicted_icao").is_null() | (C("predicted_icao") == C("pia_icao"))
    ).height:
        raise ValueError("Expected a distinct proposed ordinary address")
    excluded = set(diagnostics["pia_icao"]) | set(identities["predicted_icao"])
    return records, excluded


def review(
    pairs: pl.DataFrame,
    roster: pl.DataFrame,
    measures: pl.DataFrame,
    excluded: set[str],
) -> pl.DataFrame:
    """Return independent speed and status checks. Null means untested."""
    groups = panel(roster, measures, excluded)
    data = pairs.join(
        roster.select(predicted_icao="icao", model="model"),
        on="predicted_icao",
        how="left",
        validate="m:1",
    )
    for prefix, name in (("alias_", "pia_icao"), ("ordinary_", "predicted_icao")):
        values = measures.select(
            C("icao").alias(name), pl.exclude("icao").name.prefix(prefix)
        )
        data = data.join(values, on=name, how="left", validate="m:1")
    bounds = pl.DataFrame(
        [
            benchmark(groups.get(model, []), subject, target)
            for subject, target, model in data.select(*PAIR, "model").iter_rows()
        ],
        schema={"peers": pl.UInt32, "model_p95_kt": pl.Float64},
        orient="row",
    )
    speed = C("alias_typical_kt")
    threshold = C("model_p95_kt")
    return (
        data.hstack(bounds)
        .with_columns(
            speed_flag=pl.when(C("alias_speed_days") >= DAYS).then(
                (speed >= threshold + MIN_EXCESS_KT) & (speed >= threshold * MIN_RATIO)
            ),
            status_flag=C("alias_constant_nic_baro") != C("ordinary_constant_nic_baro"),
        )
        .sort("selection", "pia_icao")
    )


def audit(study: Path, register: Path) -> pl.DataFrame:
    records, excluded = proposals(study / "final")
    roster = registrations(read_register(register))
    files = sorted((study / "measurements/daily").glob("????-??-??.parquet"))
    if not files:
        raise ValueError("No local daily measurements. Run scan_signatures.py first.")
    measured = profiles(pl.scan_parquet(files))
    return review(records, roster, measured, excluded)


def summary(data: pl.DataFrame) -> pl.DataFrame:
    return (
        data.group_by("selection", "in_catalogue")
        .agg(
            total=pl.len(),
            speed_tested=C("speed_flag").count(),
            speed_flags=C("speed_flag").sum(),
            status_tested=C("status_flag").count(),
            status_flags=C("status_flag").sum(),
            any_flag=(C("speed_flag") | C("status_flag")).sum(),
            neither_tested=(
                C("speed_flag").is_null() & C("status_flag").is_null()
            ).sum(),
        )
        .sort("selection", "in_catalogue")
    )


def changes(days: pl.LazyFrame, addresses: pl.DataFrame) -> pl.DataFrame:
    """Compare the first and last five usable dates of each history.

    A change in equipment reports can accompany an installation or a
    recording change on the same aircraft. Keep these warnings distinct
    from the comparison between two different addresses.
    """
    selected = days.filter(C("icao").is_in(addresses["icao"].implode()))
    valid = (
        selected.filter(
            C("p95_gs").is_between(75, 700),
            C("p95_alt").is_between(500, 60_000),
        )
        .select(
            "icao",
            "day",
            "p95_gs",
            "p95_alt",
            "nic_baro",
            modes=pl.when(C("n_nav_altitude_mcp_ft") >= 0.1).then(
                pl.when(C("n_nav_modes").is_between(0.1, 1))
                .then(1)
                .when(C("n_nav_modes") == 0)
                .then(0)
            ),
        )
        .collect(engine="streaming")
        .sort("icao", "day")
    )
    if valid["day"].null_count() or valid.select("icao", "day").is_duplicated().any():
        raise ValueError("Expected one daily record per address and date")

    counts = valid.group_by("icao").agg(
        days=pl.len(), first=C("day").min(), last=C("day").max()
    )
    data = addresses.join(counts, on="icao", how="left", validate="m:1").with_columns(
        days=C("days").fill_null(0)
    )
    usable = counts.filter(
        C("days") >= 2 * DAYS, (C("last") - C("first")).dt.total_days() >= 30
    )
    trials = valid.filter(C("icao").is_in(usable["icao"].implode()))

    def state(field: str) -> pl.Expr:
        """Require four of five dates to agree, including incomplete dates."""
        return (
            pl.when((C(field) == 1).sum() >= 4)
            .then(1)
            .when((C(field) == 0).sum() >= 4)
            .then(0)
        )

    for window, rows in [
        ("early_", trials.group_by("icao").head(DAYS)),
        ("late_", trials.group_by("icao").tail(DAYS)),
    ]:
        bounds = (
            rows.group_by("icao")
            .agg(
                start=C("day").min(),
                end=C("day").max(),
                speed_kt=C("p95_gs").median().cast(pl.Float64),
                altitude_ft=C("p95_alt").median().cast(pl.Float64),
                modes=state("modes"),
                nic_baro=state("nic_baro"),
            )
            .select("icao", pl.exclude("icao").name.prefix(window))
        )
        data = data.join(bounds, on="icao", how="left", validate="m:1")
    a, b = C("early_speed_kt"), C("late_speed_kt")
    speed = ((b - a).abs() >= MIN_EXCESS_KT) & (
        pl.max_horizontal(a, b) >= MIN_RATIO * pl.min_horizontal(a, b)
    )
    altitude = (b - a).sign() * (C("late_altitude_ft") - C("early_altitude_ft"))
    return (
        data.with_columns(
            speed_change=speed,
            higher=altitude >= 5000,
            modes_change=C("early_modes") != C("late_modes"),
            status_change=C("early_nic_baro") != C("late_nic_baro"),
        )
        .with_columns(
            change_flag=pl.when(
                C("modes_change").is_not_null() | C("status_change").is_not_null()
            ).then(
                C("speed_change")
                & (
                    C("modes_change").fill_null(False)
                    | C("status_change").fill_null(False)
                )
            )
        )
        .sort("role", "icao")
    )


def history_review(study: Path, review: pl.DataFrame) -> pl.DataFrame:
    """Include aliases without a proposal and each lookup target once."""
    aliases = pl.read_csv(
        study / "final/diagnostics.csv",
        columns=["pia_icao", "in_catalogue"],
        schema_overrides={"pia_icao": pl.String, "in_catalogue": pl.Boolean},
    )
    lookups = review.filter(C("selection") == "lookup")
    data = pl.concat(
        [
            aliases.select(
                icao="pia_icao",
                role=pl.when(~C("in_catalogue"))
                .then(pl.lit("additional"))
                .when(C("pia_icao").is_in(lookups["pia_icao"].implode()))
                .then(pl.lit("assigned"))
                .otherwise(pl.lit("unresolved")),
            ),
            lookups.select(icao="predicted_icao", role=pl.lit("target")).unique(),
        ]
    )
    files = sorted((study / "measurements/daily").glob("????-??-??.parquet"))
    return changes(pl.scan_parquet(files), data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--aircraft-register", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.study, args.aircraft_register)
    counts = summary(report)
    histories = history_review(args.study, report)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report.write_csv(args.output / "review.csv")
    counts.write_csv(args.output / "counts.csv")
    histories.write_csv(args.output / "changes.csv")
    print(counts)
