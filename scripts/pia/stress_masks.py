"""Build disjoint tests for long breaks, one hidden flight and complete absence.

Choose the longest eligible break on each ordinary history first. Of the
remaining aircraft, hide one flight per history. Keep histories with only
one recorded flight separate for validate_absence.py. No solver predictions
or registration labels are needed to place a cut.
"""

import argparse
import sys
from hashlib import sha256
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.local import prepared_parts
from scripts.pia.pattern_masks import TIMES, activity

_SCHEMA = {
    "icao": pl.String,
    "n": pl.Int64,
    "groups": pl.List(pl.String),
    "pattern": pl.List(pl.UInt8),
}


def breaks(flights: pl.DataFrame) -> pl.DataFrame:
    """Require two weeks off and at least ten flights on either side."""
    ordered = flights.sort(TIMES)
    pause = pl.col("takeoff_time") - pl.col("landing_time").shift().over("icao")
    return (
        ordered.with_columns(
            n=pl.len().over("icao"),
            k=pl.col("takeoff_time").cum_count().over("icao") - 1,
            pause=pause.dt.total_seconds(),
        )
        .filter(
            pl.col("pause") >= 14 * 86400,
            pl.col("k") >= 10,
            pl.col("n") - pl.col("k") >= 10,
        )
        .sort("icao", "pause", "k", descending=[False, True, False])
        .unique("icao", keep="first", maintain_order=True)
        .select("icao", "n", "k")
    )


def _single(code: str, n: int, seed: int) -> list[int]:
    # Assign the first, last or an interior leg with similar frequency.
    bits = sha256(f"{seed}-one:{code}".encode()).digest()
    if n == 2 or bits[0] % 3 < 2:
        k = (n - 1) * (bits[1] & 1)
    else:
        k = 1 + int.from_bytes(bits[2:6], "little") % (n - 2)
    return [0] * k + [1] + [0] * (n - k - 1)


def selections(
    parts: list[Path], excluded: set[str], seed: int
) -> dict[str, pl.DataFrame]:
    eligible = activity(parts).filter(
        pl.col("cat").is_in(["A1", "A2", "A3", "A7"]),
        ~pl.col("icao").is_in(sorted(excluded)),
    )
    if eligible.is_empty() or eligible["icao"].n_unique() != len(eligible):
        raise ValueError("Expected distinct eligible aircraft and complete histories")
    longer = eligible.filter(pl.col("len") >= 20)["icao"]
    gaps = []
    for part in parts:
        flights = (
            pl.scan_parquet(part, hive_partitioning=False)
            .select(TIMES)
            .filter(pl.col("icao").is_in(longer.implode()))
            .collect(engine="streaming")
        )
        for code, n, k in breaks(flights).iter_rows():
            bits = sha256(f"{seed} gap:{code}".encode()).digest()
            first = bits[0] & 1
            pattern = [first] * k + [1 - first] * (n - k)
            gaps.append((bits, code, n, ["ordinary", "single"], pattern))

    taken = {code for _, code, *_ in gaps}
    remaining = eligible.filter(~pl.col("icao").is_in(sorted(taken)))
    result = {"absent": remaining.filter(pl.col("len") == 1).select("icao")}
    for label, subset in (
        ("short", remaining.filter(pl.col("len").is_between(2, 19))),
        ("active", remaining.filter(pl.col("len") >= 20)),
    ):
        rows = [
            (i, n, ["ordinary", "single"], _single(i, n, seed))
            for i, n in subset.select("icao", "len").iter_rows()
        ]
        result[label] = pl.DataFrame(rows, orient="row", schema=_SCHEMA)

    # Separate high-activity aircraft to limit the number of masked
    # flights in memory. Keep the entire ordinary background in each test.
    schedules = pl.DataFrame(
        [row[1:] for row in sorted(gaps)], orient="row", schema=_SCHEMA
    )
    for start, batches, choose in (
        (0, 2, pl.col("n") < 1000),
        (2, 5, pl.col("n") >= 1000),
    ):
        group = schedules.filter(choose)
        for j in range(batches):
            result[f"gap{start + j}"] = group[j::batches]
    return {tag: rows for tag, rows in result.items() if len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--exclude", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    excluded = {
        code
        for file in args.exclude
        for code in pl.read_parquet(file, columns=["icao"])["icao"]
    }
    groups = selections(prepared_parts(args.prepared), excluded, args.seed)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for tag, group in groups.items():
        group.write_parquet(args.output / f"{tag}.parquet")
        print(f"{tag} contains {len(group)} aircraft")


if __name__ == "__main__":
    main()
