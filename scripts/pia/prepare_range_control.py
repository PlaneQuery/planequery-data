"""Prepare a test on aircraft outside the US address range used in fitting.

Retain all ordinary A and C histories as competitors. Only a subset of
C histories are eligible to mask. The test uses the same dates and
canonical sources as an existing study and never loads its predictions.
"""

import argparse
import json
import sys
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from data_engineering.adsb.partitions import icao_bucket
from pia.local import prepared_parts, stage_flights
from pia.signatures import aggregate
from scripts.pia.scan_signatures import collect_day

SEED = 147121


def _airports(parts: list[Path]) -> list[str]:
    """At least two active ordinary A addresses of one category are based here."""
    residents = []
    for part in parts:
        residents.append(
            pl.scan_parquet(part, hive_partitioning=False)
            .group_by("icao")
            .agg(
                pl.len(),
                pl.col("category", "takeoff_airport_ident").mode().sort().first(),
            )
            .filter(pl.col("len") >= 10)
            .collect()
        )
    return sorted(
        set(
            pl.concat(residents)
            .group_by("category", "takeoff_airport_ident")
            .len()
            .filter(pl.col("len") >= 2)["takeoff_airport_ident"]
            .drop_nulls()
        )
    )


def selections(ordinary: list[Path], extra: list[Path]) -> dict[str, pl.DataFrame]:
    """Split both LADD strata before masking. Limit the size of each solve."""
    airports = _airports(ordinary)
    visits = pl.col("takeoff_airport_ident").is_in(airports) | pl.col(
        "landing_airport_ident"
    ).is_in(airports)
    subjects = []
    for part in extra:
        subjects.append(
            pl.scan_parquet(part, hive_partitioning=False)
            .group_by("icao")
            .agg(
                pl.len(),
                pl.col("ladd").any(),
                pl.col("category").mode().sort().first(),
                (pl.col("landing_time").max() - pl.col("takeoff_time").min())
                .dt.total_days()
                .alias("days"),
                visits.sum().alias("visits"),
            )
            .filter(
                pl.col("category").is_in(["A1", "A2", "A3", "A7"]),
                pl.col("len").is_between(20, 1400),
                pl.col("days") >= 120,
                pl.col("visits") >= 10,
            )
            .collect()
        )
    group = pl.concat(subjects)
    ordered = sorted(
        group.filter(~pl.col("ladd"))["icao"],
        key=lambda i: sha256(f"{SEED}:{i}".encode()).digest(),
    )
    result = {"ladd": group.filter("ladd").select("icao").sort("icao")}
    for k in range(4):
        result[f"regular{k}"] = pl.DataFrame(
            {"icao": sorted(ordered[k::4])}, schema={"icao": pl.String}
        )
    return result


def add_range(prepared: Path, target: Path) -> list[Path]:
    """Link the existing partitions, then save the new range in eight parts."""
    original = prepared_parts(prepared)
    info = json.loads((prepared / "manifest.json").read_text())
    if "added_prefix" in info or {f"part=c{k}" for k in range(8)}.intersection(
        part.stem for part in original
    ):
        raise ValueError("Use the original US study as the source")
    paths = [Path(f) for f in info["input_files"]]
    if len(set(paths)) != info["days"] or len(paths) != info["days"]:
        raise ValueError("Expected one original flight file per day")
    pia = prepared / "pia.parquet"
    excluded = pl.read_parquet(pia, columns=["icao"])["icao"].unique()
    parts = target / "parts"
    parts.mkdir(mode=0o700, parents=True)
    for path in original:
        (parts / path.name).symlink_to(path.resolve())
    (target / pia.name).symlink_to(pia.resolve())
    # C addresses concentrate in a few leading digits. Use the last digit
    # to keep all flights for each address together in a manageable part.
    bucket = pl.col("icao").str.slice(-1).str.to_integer(base=16) % 8
    new = []
    with TemporaryDirectory(dir=target) as tmp:
        fragments = stage_flights(
            paths,
            Path(tmp),
            include=pl.col("icao").str.starts_with("c")
            & ~pl.col("icao").is_in(excluded.implode()),
            partition=bucket,
        )
        for key, sources in fragments.items():
            rows = pl.read_parquet(sources, hive_partitioning=False)
            if rows["pia"].any():
                raise ValueError("Unexpected PIA in the additional range")
            path = parts / f"part=c{key}.parquet"
            rows.write_parquet(path, compression="lz4")
            new.append(path)
    if not new:
        raise ValueError("Found no ordinary C addresses in the local flights")
    info["partitions"] = sorted(f.name for f in original + new)
    info["added_prefix"] = "c"
    (target / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    return new


def measurements(reference: Path, extra: list[Path], destination: Path):
    """Measure C against its own traffic, then combine the two sets of features."""
    meta = json.loads((reference / "signatures.json").read_text())
    source = Path(meta["root"])
    dates = [date.fromisoformat(day) for day in meta["days"]]
    bucket = icao_bucket("c00000")
    ids = (
        pl.scan_parquet(extra, hive_partitioning=False)
        .select(pl.col("icao").unique().sort())
        .collect()["icao"]
        .to_list()
    )
    daily = destination / "daily"
    daily.mkdir(mode=0o700, parents=True)
    datasets = {"offsets": "altitudes.parquet", "lower": "lower_altitudes.parquet"}
    for directory in datasets:
        (destination / directory).mkdir(mode=0o700)
    paths = []
    missing = []
    for day in dates:
        file = (
            source
            / f"year={day:%Y}/month={day:%m}/day={day:%d}/icao_bucket={bucket}/data.parquet"
        )
        name = f"{day}.parquet"
        combined = pl.read_parquet(reference / "daily" / name)
        if file.is_file():
            new = collect_day(
                file,
                day,
                batch_size=350_000,
                prefix="c",
                addresses=ids,
                offsets=destination / "offsets" / name,
                lower_offsets=destination / "lower" / name,
            )
            combined = combined.vstack(new)
            print(day, len(new), file=sys.stderr, flush=True)
        else:
            missing.append(str(day))
        combined.write_parquet(daily / name, row_group_size=2048)
        paths.append(daily / name)
    if len(missing) == len(dates):
        raise ValueError("No local C measurements for the selected dates")
    for directory, filename in datasets.items():
        pl.concat(
            [
                pl.scan_parquet(reference / filename),
                pl.scan_parquet(destination / directory / "*.parquet").sort(
                    "icao", "day"
                ),
            ]
        ).sink_parquet(destination / filename)
    profiles = pl.read_parquet(reference / "signatures.parquet").vstack(
        aggregate(paths, prefixes=("c",))
    )
    profiles.write_parquet(destination / "signatures.parquet")
    meta.update(
        prefixes=["a", "c"],
        missing_c=missing,
        aircraft=len(profiles),
        observations=profiles["days"].sum(),
    )
    (destination / "signatures.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = args.study / "flight" / "prepared"
    args.output.mkdir(mode=0o700, parents=True)
    extra = add_range(original, args.output / "flight" / "prepared")
    sources = args.output / "selections"
    sources.mkdir(mode=0o700)
    for k, (name, rows) in enumerate(
        selections(prepared_parts(original), extra).items()
    ):
        rows.write_parquet(sources / f"{name}.parquet")
        print(name, len(rows), SEED + k, flush=True)
    measurements(args.study / "measurements", extra, args.output / "measurements")


if __name__ == "__main__":
    main()
