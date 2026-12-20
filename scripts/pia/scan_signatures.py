"""Prepare optional aircraft measurements from existing local canonical files."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from data_engineering.adsb.partitions import icao_bucket
from pia.local import CATALOGUE, prepared_parts
from pia.signatures import _NAV, _QUALITY, aggregate, daily, day_counts
from scripts.pia.altitudes import EXTRA_COLUMNS, cruise_reports, daily_offsets


def _complete_groups(
    path: Path, batch_size: int, *, altitude: bool = False, prefix: str = "a"
):
    """Carry the final aircraft across Arrow batch and row group boundaries."""
    columns = [
        "icao",
        "time",
        "baro_altitude_ft",
        "ground_speed_kt",
        "baro_rate_fpm",
        "geom_rate_fpm",
        "nav_modes",
        *_NAV,
        *_QUALITY,
    ]
    if altitude:
        columns.extend(EXTRA_COLUMNS)
    tail = None
    with pq.ParquetFile(path) as data:
        for raw in data.iter_batches(batch_size=batch_size, columns=columns):
            part = pl.from_arrow(raw).filter(pl.col("icao").str.starts_with(prefix))
            if not len(part):
                continue
            if tail is not None:
                part = pl.concat([tail, part])
            if not part["icao"].is_sorted():
                raise ValueError(f"Expected sorted canonical ICAOs in {path}")
            end = part["icao"].search_sorted(part.item(-1, "icao"))
            tail = part.slice(end)
            if end:
                yield part.slice(0, end)
    if tail is not None:
        yield tail


def collect_day(
    path: Path,
    day: date,
    batch_size: int = 1_000_000,
    *,
    addresses: list[str] | None = None,
    offsets: Path | None = None,
    lower_offsets: Path | None = None,
    prefix: str = "a",
):
    frames, reports = [], []
    altitude = offsets is not None or lower_offsets is not None
    for frame in _complete_groups(path, batch_size, altitude=altitude, prefix=prefix):
        frames.append(daily(day_counts(frame), day))
        if altitude:
            reports.append(cruise_reports(frame))
    if not frames:
        raise ValueError(f"No transponder reports for prefix {prefix!r} in {path}")
    for destination, lower in ((offsets, False), (lower_offsets, True)):
        if destination is None:
            continue
        if not addresses:
            raise ValueError("Supply altitude targets")
        rows = daily_offsets(pl.concat(reports), addresses, day, lower=lower)
        tmp = destination.with_suffix(".tmp")
        rows.write_parquet(tmp)
        tmp.replace(destination)
    return pl.concat(frames).sort("icao")


def prepared_targets(prepared: Path) -> pl.DataFrame:
    """Include the complete catalogue and all competing ordinary addresses."""
    files = [prepared / "pia.parquet", *prepared_parts(prepared)]
    observed = (
        pl.scan_parquet(files, hive_partitioning=False)
        .select("icao")
        .unique()
        .collect(engine="streaming")
    )
    catalogue = pl.read_csv(CATALOGUE, columns=["icao"])
    return pl.concat([observed, catalogue]).drop_nulls().unique().sort("icao")


def scan(
    canonical_root: Path,
    output: Path,
    *,
    resume: bool,
    as_of: date | None,
    altitude_targets: Path | None = None,
    prepared: Path | None = None,
    lower_altitudes: bool = False,
):
    if altitude_targets and prepared:
        raise ValueError("Choose prepared flights or explicit altitude targets")
    if lower_altitudes and not (altitude_targets or prepared):
        raise ValueError("Lower-altitude comparisons require altitude targets")
    metadata = output / "signatures.json"
    if resume and metadata.exists():
        previous = Path(json.loads(metadata.read_text())["root"])
        if canonical_root.resolve() != previous.resolve():
            raise ValueError("Cannot reuse daily measurements from another source")
    days = output / "daily"
    days.mkdir(parents=True, mode=0o700, exist_ok=True)
    bucket = icao_bucket("a00000")
    inputs = {}
    for path in sorted(
        canonical_root.glob(f"year=*/month=*/day=*/icao_bucket={bucket}/data.parquet")
    ):
        day = date(*(int(part.split("=")[1]) for part in path.parts[-5:-2]))
        if as_of is None or day <= as_of:
            if day in inputs:
                raise ValueError(f"Duplicate canonical partition for {day}")
            inputs[day] = path
    if not inputs:
        raise ValueError(f"No local US canonical partitions under {canonical_root}")
    addresses = None
    if altitude_targets or prepared:
        (output / "offsets").mkdir(exist_ok=True, mode=0o700)
        targets = (
            prepared_targets(prepared)
            if prepared
            else pl.read_parquet(altitude_targets, columns=["icao"])
            .drop_nulls()
            .unique()
            .sort("icao")
        )
        if targets.is_empty():
            raise ValueError("Choose at least one altitude target")
        index = output / "altitude_targets.parquet"
        if index.exists() and not targets.equals(pl.read_parquet(index)):
            raise ValueError("Use a new output directory for other altitude targets")
        if not index.exists():
            targets.write_parquet(index)
        addresses = targets["icao"].to_list()
    if lower_altitudes:
        (output / "lower").mkdir(exist_ok=True, mode=0o700)
    outputs, offsets, lower_paths = [], [], []
    for day, source in inputs.items():
        dest = days / f"{day}.parquet"
        offset = None
        if addresses:
            offset = output / "offsets" / dest.name
            offsets.append(offset)
        lower = output / "lower" / dest.name if lower_altitudes else None
        if lower:
            lower_paths.append(lower)
        if not resume or any(p and not p.exists() for p in (dest, offset, lower)):
            rows = collect_day(
                source,
                day,
                addresses=addresses,
                offsets=offset
                if not resume or not offset or not offset.exists()
                else None,
                lower_offsets=lower,
            )
            tmp = dest.with_suffix(".tmp")
            rows.write_parquet(tmp, row_group_size=2048)
            tmp.replace(dest)
            print(day, len(rows), file=sys.stderr, flush=True)
        outputs.append(dest)
    if offsets:
        pl.scan_parquet(offsets).sort("icao", "day").sink_parquet(
            output / "altitudes.parquet"
        )
    if lower_paths:
        pl.scan_parquet(lower_paths).sort("icao", "day").sink_parquet(
            output / "lower_altitudes.parquet"
        )
    result = aggregate(outputs)
    dest = output / "signatures.parquet"
    tmp = dest.with_suffix(".tmp")
    result.write_parquet(tmp)
    tmp.replace(dest)
    info = {
        "root": str(canonical_root),
        "days": [str(d) for d in inputs],
        "aircraft": len(result),
        "observations": result["days"].sum(),
    }
    metadata.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({"days": len(inputs), "aircraft": len(result)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--as-of", type=date.fromisoformat)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument(
        "--prepared",
        type=Path,
        help="Estimate altitude offsets for the catalogue and all prepared flight addresses",
    )
    targets.add_argument(
        "--altitude-targets",
        type=Path,
        help="Also estimate daily altitude offsets for these ICAOs (Parquet with icao)",
    )
    parser.add_argument(
        "--lower-altitudes",
        action="store_true",
        help="Also save separate lower-altitude measurements for paired changes",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse daily files for the same input root.",
    )
    scan(**vars(parser.parse_args()))
