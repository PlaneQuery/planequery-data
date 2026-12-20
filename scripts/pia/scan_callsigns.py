"""Collect PIA callsign observations from local canonical ADS-B files only."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data_engineering.adsb.partitions import query_icao_buckets
from pia.local import CATALOGUE


def collect_file(path: Path, aliases: set[str]) -> pl.DataFrame:
    d = date(*(int(part.split("=")[1]) for part in path.parts[-5:-2]))
    source = pl.scan_parquet(path, hive_partitioning=False)
    if "time" in source.collect_schema():
        # Some traces repeat points from the end of the preceding day.
        # They cannot establish a new day of use or affect a date cutoff.
        source = source.filter(pl.col("time").dt.date() == d)
    return (
        source.select(pl.col("icao").alias("pia_icao"), "callsign")
        .drop_nulls()
        .filter(pl.col("pia_icao").is_in(sorted(aliases)))
        .group_by("pia_icao", "callsign")
        .len(name="observations")
        .with_columns(pl.lit(d).alias("day"))
        .collect()
    )


def scan(root: Path, output: Path, aliases: set[str]):
    days = []
    errors = []
    buckets = query_icao_buckets(sorted(aliases))
    if not buckets:
        raise ValueError("Supply at least one valid PIA address")
    for bucket in buckets:
        for path in sorted(
            root.glob(f"year=*/month=*/day=*/icao_bucket={bucket}/data.parquet")
        ):
            try:
                days.append(collect_file(path, aliases))
            except (OSError, pl.exceptions.PolarsError) as exc:
                errors.append(f"{path}: {exc}")
    if not days:
        raise ValueError(
            f"No readable local files for the selected addresses under {root}"
        )
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    result = pl.concat(days).sort("day", "pia_icao", "callsign")
    result.write_parquet(output / "callsigns.parquet")
    summary = {
        "root": str(root),
        "files_read": len(days),
        "unreadable": errors,
        "addresses": result["pia_icao"].n_unique(),
    }
    (output / "callsigns.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-root",
        type=Path,
        required=True,
        help="Local version directory containing year=*/month=*/day=* partitions",
    )
    parser.add_argument(
        "--prepared",
        type=Path,
        help="Also include PIA addresses from the prepared flights",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    aliases = set(pl.read_csv(CATALOGUE)["icao"])
    if args.prepared:
        aliases.update(
            pl.read_parquet(args.prepared / "pia.parquet", columns=["icao"])["icao"]
        )
    scan(args.canonical_root, args.output, aliases)
