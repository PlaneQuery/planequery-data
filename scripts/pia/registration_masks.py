"""Measure registration discrepancies and prepare stress tests for masked_benchmark.

The population check compares ordinary flight callsigns to the transmitting
address. The stress tests deliberately select histories with conflicting
registrations or a known change of address on the same airframe. These
tests do not estimate precision on all PIA addresses.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.airframes import read_register, successive_registrations
from pia.local import prepared_parts
from pia.registration_days import registration_target
from scripts.pia.calendar_masks import CATEGORIES


def claims(flights: pl.LazyFrame) -> pl.DataFrame:
    """Summarize each registration on a batch of complete ordinary histories."""
    day = pl.col("takeoff_time").dt.date()
    data = (
        flights.select(
            "icao",
            pl.col("callsign").str.strip_chars().str.to_uppercase(),
            "takeoff_time",
        )
        .filter(pl.col("callsign").str.starts_with("N"))
        .group_by("icao", "callsign")
        .agg(day.min().alias("first"), day.max().alias("last"))
        .collect(engine="streaming")
    )
    targets = {
        call: registration_target(call, set()) for call in data["callsign"].unique()
    }
    return (
        data.with_columns(
            target=pl.col("callsign").replace_strict(targets, return_dtype=pl.String)
        )
        .drop_nulls("target")
        .group_by("icao", "target")
        .agg(pl.col("first").min(), pl.col("last").max())
    )


def population(records: pl.DataFrame) -> dict:
    """Count before excluding any aircraft reserved for another experiment."""
    repeated = pl.col("first") < pl.col("last")
    groups = records.with_columns(
        claims=pl.len().over("icao"),
        users=repeated.sum().over("target"),
    )
    single = groups.filter(pl.col("claims") == 1, repeated)
    unique = single.filter(pl.col("users") == 1)

    def counts(rows):
        return {
            "addresses": len(rows),
            "different_address": (rows["icao"] != rows["target"]).sum(),
        }

    return {
        "with_registration": records["icao"].n_unique(),
        "one_registration_repeated": counts(single),
        "no_other_repeated_user": counts(unique),
    }


def select_blocks(
    flights: pl.DataFrame, seed: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Choose a prefix or suffix with multiple registration callsigns.

    Use the first eligible side in random order, irrespective of which
    registration is correct. The smaller selection contains only conflicts
    where every registration was transmitted on at least two distinct days.
    The benchmark chooses which specific days to expose.
    """
    rng = random.Random(seed)
    rows, limited = [], []
    flights = flights.sort("icao", "takeoff_time", "landing_time", maintain_order=True)
    for (code,), group in flights.group_by("icao", maintain_order=True):
        total = len(group)
        if (
            not 4 <= total <= 1400
            or group["category"].mode().sort()[0] not in CATEGORIES
        ):
            continue
        length = total * 2 // 3
        options = [("prefix", 0), ("suffix", total - length)]
        rng.shuffle(options)
        for position, offset in options:
            dates = defaultdict(set)
            block = group.slice(offset, length).select(
                pl.col("takeoff_time").dt.date(), "callsign"
            )
            for day, call in block.drop_nulls().iter_rows():
                if target := registration_target(call, set()):
                    dates[target].add(day)
            if len(dates) < 2:
                continue
            days = len(set.union(*dates.values()))
            values = (code, offset, total, length, position)
            rows.append((*values, days))
            if all(len(stamps) >= 2 for stamps in dates.values()):
                limited.append((*values, min(3, days)))
            break

    def selection(values):
        return pl.DataFrame(
            values,
            schema={
                "icao": pl.String,
                "offset": pl.Int64,
                "total": pl.Int64,
                "length": pl.Int64,
                "position": pl.String,
                "broadcast_days": pl.Int64,
            },
            orient="row",
        )

    return selection(rows), selection(limited)


def transfer_blocks(
    flights: pl.LazyFrame, registrations: dict[str, str], excluded: set[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Mask the half of each history closest to a change in registration.

    Both ordinary addresses remain candidates. Use separate benchmarks
    for the two sides so that one of them keeps its entire history.
    """
    pairs = pl.DataFrame(
        [
            (new, old)
            for new, old in registrations.items()
            if new not in excluded and old not in excluded
        ],
        schema={"new": pl.String, "old": pl.String},
        orient="row",
    )
    codes = sorted(set(pairs["new"]) | set(pairs["old"]))
    histories = (
        flights.filter(pl.col("icao").is_in(codes))
        .group_by("icao")
        .agg(
            pl.len().cast(pl.Int64).alias("total"),
            pl.col("category").mode().sort().first(),
            pl.col("takeoff_time").min().dt.date().alias("first"),
            pl.col("landing_time").max().dt.date().alias("last"),
        )
        .filter(pl.col("total") >= 6)
        .collect(engine="streaming")
    )
    eligible = (
        pairs.join(histories, left_on="old", right_on="icao")
        .join(histories, left_on="new", right_on="icao", suffix="_new")
        .filter(
            pl.col("last") < pl.col("first_new"),
            pl.col("category") == pl.col("category_new"),
        )
    )

    def mask(side, count, position):
        length = count // 2
        offset = count - length if position == "suffix" else pl.lit(0, pl.Int64)
        return eligible.select(
            pl.col(side).alias("icao"),
            count.alias("total"),
            length.alias("length"),
            pl.lit(position).alias("position"),
            offset.alias("offset"),
        ).sort("icao")

    return mask("old", pl.col("total"), "suffix"), mask(
        "new", pl.col("total_new"), "prefix"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=991831)
    parser.add_argument(
        "--transfers",
        type=Path,
        metavar="REGISTER",
        help="Use a local dated aircraft register to test changes of address",
    )
    args = parser.parse_args()
    parts = prepared_parts(args.prepared)
    excluded = {
        i
        for path in args.exclude
        for i in pl.read_parquet(path, columns=["icao"])["icao"]
    }
    if args.transfers:
        registrations = successive_registrations(read_register(args.transfers))
        prior, following = transfer_blocks(
            pl.scan_parquet(parts, hive_partitioning=False), registrations, excluded
        )
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        prior.write_parquet(args.output / "prior.parquet")
        following.write_parquet(args.output / "next.parquet")
        report = {"registered_pairs": len(registrations), "eligible_pairs": len(prior)}
        summary = json.dumps(report, indent=2)
        (args.output / "selection.json").write_text(summary + "\n")
        print(summary)
        return
    records = pl.concat(
        [claims(pl.scan_parquet(part, hive_partitioning=False)) for part in parts]
    )
    multiple = records.filter(pl.len().over("icao") > 1)
    eligible = sorted(set(multiple["icao"]) - excluded)
    flights = (
        pl.scan_parquet(parts, hive_partitioning=False)
        .filter(pl.col("icao").is_in(eligible))
        .select("icao", "callsign", "takeoff_time", "landing_time", "category")
        .collect(engine="streaming")
    )
    full, limited = select_blocks(flights, args.seed)
    report = {
        "population": population(records),
        "seed": args.seed,
        "conflicting": len(full),
        "competing": len(limited),
    }
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    full.write_parquet(args.output / "conflicting.parquet")
    limited.write_parquet(args.output / "competing.parquet")
    summary = json.dumps(report, indent=2)
    (args.output / "selection.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
