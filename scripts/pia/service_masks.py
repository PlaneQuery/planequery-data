"""Build short masks around observed service numbers for masked_benchmark."""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.local import prepared_parts
from scripts.pia.calendar_masks import CATEGORIES, FIELDS
from scripts.pia.evaluate_local import service_callsign


def usage(flights: pl.DataFrame) -> pl.DataFrame:
    """Summarize a batch that contains complete aircraft timelines."""
    counts = flights.group_by("icao").agg(
        pl.len().alias("total"), pl.col("category").mode().sort().first()
    )
    return (
        flights.filter(pl.col("callsign") != "")
        .group_by("icao", "callsign")
        .agg(
            pl.len().alias("legs"),
            pl.col("takeoff_time").dt.date().n_unique().alias("days"),
        )
        .join(counts, on="icao")
    )


def select(usage_rows, group, excluded):
    """Count all users, including aircraft ineligible as masked examples."""
    rows = (
        usage_rows.with_columns(users=pl.len().over("callsign"))
        .filter(~pl.col("icao").is_in(sorted(excluded)))
        .with_columns(most=pl.col("users").max().over("icao"))
    )
    typical = pl.col("total").is_between(2, 1400) & pl.col("category").is_in(
        CATEGORIES
    ).fill_null(False)
    users = pl.col("users")
    if group == "extended":
        # Stress the rule outside the category and activity limits. Include
        # pairs and stable service IDs used by larger numbers of aircraft.
        stable = (pl.col("days").max().over("icao") >= 2) & (
            4 * pl.col("legs").max().over("icao")
            >= 3 * pl.col("legs").sum().over("icao")
        )
        return rows.filter(
            ~typical,
            pl.col("total") >= 2,
            (pl.col("most") == 2) | ((pl.col("most") >= 3) & stable),
            users >= 2,
        )
    if group == "common":
        return rows.filter(typical, users >= 3)
    if group in ("unique", "pair"):
        target = 1 if group == "unique" else 2
        return rows.filter(typical, pl.col("most") == target, users == target)
    raise ValueError("Unknown service group")


def window(calls: list[str], eligible: set[str], rng: random.Random):
    """Prefer a split leaving a second occurrence on the other address."""
    counts = Counter(calls)
    indices = [k for k, call in enumerate(calls) if call in eligible]
    repeated = [k for k in indices if counts[calls[k]] > 1]
    length = rng.randint(1, min(9, len(calls) - 1))
    if repeated:
        target = calls[rng.choice(repeated)]
        first, last = calls.index(target), len(calls) - 1 - calls[::-1].index(target)
        if rng.getrandbits(1):
            start, end = first, min(first + length, last)
        else:
            start, end = max(last - length + 1, first + 1), last + 1
    else:
        k = rng.choice(indices)
        start = rng.randint(max(0, k - length + 1), min(k, len(calls) - length))
        end = start + length
    where = "prefix" if not start else "suffix" if end == len(calls) else "middle"
    return start, end - start, where, bool(repeated)


def blocks(parts, group, excluded, seed):
    def flights(paths):
        return pl.scan_parquet(paths, hive_partitioning=False).select(
            "icao", "category", "takeoff_time", "landing_time", service_callsign()
        )

    counts = pl.concat([usage(flights(path).collect()) for path in parts])
    chosen = select(counts, group, excluded)
    if chosen.is_empty():
        raise ValueError("No eligible aircraft remain")
    eligible = set(chosen["callsign"])
    data = (
        flights(parts)
        .filter(pl.col("icao").is_in(chosen["icao"].unique().implode()))
        .sort("icao", "takeoff_time", "landing_time", maintain_order=True)
        .collect()
    )
    rng = random.Random(seed)
    rows = [
        (
            frame["icao"][0],
            len(frame),
            *window(frame["callsign"].to_list(), eligible, rng),
        )
        for frame in data.partition_by("icao", maintain_order=True)
    ]
    return pl.DataFrame(rows, schema=[*FIELDS, "repeated"], orient="row")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument(
        "--group", choices=("unique", "pair", "common", "extended"), required=True
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--exclude", nargs="+", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    excluded = {
        i
        for path in args.exclude
        for i in pl.read_parquet(path, columns=["icao"])["icao"]
    }
    result = blocks(prepared_parts(args.prepared), args.group, excluded, args.seed)
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    result.write_parquet(args.output)
    args.output.chmod(0o600)
    print(
        f"Selected {len(result)} aircraft, {result['repeated'].sum()} with repeated numbers"
    )
