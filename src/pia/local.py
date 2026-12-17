"""Read existing local flight files. Missing days stay missing."""

import json
import os
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from aircraft.registration import n_number_to_icao

RESOURCES = Path(__file__).resolve().parents[2] / "resources" / "pia"
CATALOGUE = RESOURCES / "all_pias_observed_2024-01-01_2026-08-26.csv"

COLUMNS = [
    "icao",
    "takeoff_time",
    "landing_time",
    "takeoff_airport_ident",
    "landing_airport_ident",
    "first_lat",
    "first_lon",
    "last_lat",
    "last_lon",
    "last_message_time",
    "callsign",
    "category",
    "ladd",
    "pia",
]


def default_flight_root() -> Path:
    return (
        Path(os.environ.get("OUTPUT_DIR", "output")).resolve()
        / "data/flights/source=algorithm-nn/adsb_source=adsblol"
    )


def ground_control() -> pl.DataFrame:
    """Read the original evaluation labels without refreshing any registry."""
    return (
        pl.read_csv(RESOURCES / "groundcontrol_mappings.csv")
        .select(
            pl.col("PIA ICAO").str.strip_chars().str.to_lowercase().alias("pia_icao"),
            pl.col("Tail Number")
            .map_elements(n_number_to_icao, return_dtype=pl.String)
            .alias("real_icao"),
            pl.col("Date").str.strptime(pl.Date, strict=False).alias("day"),
        )
        .drop_nulls(["pia_icao", "real_icao"])
    )


def flight_paths(root: Path, start: date | None, end: date | None) -> dict[date, Path]:
    """Take at most one file per UTC day, preferring the highest local version."""
    files = {}
    versions = sorted(
        (
            p
            for p in root.glob("version=*")
            if p.name.removeprefix("version=").isdigit()
        ),
        key=lambda p: int(p.name.split("=")[1]),
    )
    for version in versions or [root]:
        if start is not None and end is not None:
            requested = (
                start + timedelta(days=i) for i in range((end - start).days + 1)
            )
            paths = (
                version
                / f"year={d.year}/month={d.month:02d}/day={d.day:02d}/data.parquet"
                for d in requested
            )
        else:
            paths = version.glob("year=*/month=*/day=*/data.parquet")
        for path in paths:
            day = date(*(int(part.split("=")[1]) for part in path.parts[-4:-1]))
            if (
                (start is None or start <= day)
                and (end is None or day <= end)
                and path.is_file()
            ):
                files[day] = path.resolve()
    if not files:
        raise ValueError(f"No local flight caches under {root}")
    return dict(sorted(files.items()))


def prepare(files: dict[date, Path], destination: Path, catalogue: set[str]):
    """Partition by observed ICAO, retaining every leg of each US aircraft."""
    catalogue = {i.strip().lower() for i in catalogue}
    destination.mkdir(parents=True, exist_ok=False, mode=0o700)
    first, last = min(files), max(files)
    # Stream once off the source disk. Only one address partition needs
    # to fit in RAM, even for a multi-year input.
    observations = (
        pl.scan_parquet(list(files.values()), hive_partitioning=False)
        .select(COLUMNS)
        .with_columns(pl.col("icao").str.strip_chars().str.to_lowercase())
    )
    observations = observations.filter(
        pl.col("icao").str.contains("^[a-f0-9]{6}$")
        & (pl.col("pia") | pl.col("icao").str.starts_with("a"))
    )
    parts = destination / "parts"
    parts.mkdir()
    pia = []
    with TemporaryDirectory(dir=destination) as staging:
        observations.with_columns(
            pl.col("icao").str.slice(1, 1).alias("part")
        ).sink_parquet(
            pl.PartitionBy(staging, key="part", include_key=False),
            mkdir=True,
            compression="lz4",
        )
        # Flags can change across dates. Keep each complete history together,
        # including non-LADD aircraft which can be genuine competitors.
        for part in sorted(Path(staging).glob("part=*")):
            frame = pl.read_parquet(part / "*.parquet", hive_partitioning=False)
            aliases = catalogue | set(frame.filter(pl.col("pia"))["icao"])
            frame = frame.with_columns(
                pl.col("icao").is_in(sorted(aliases)).alias("pia")
            )
            pia.append(frame.filter("pia"))
            frame.filter(~pl.col("pia")).write_parquet(
                parts / f"{part.name}.parquet", compression="lz4"
            )
    if not pia:
        raise ValueError("No aircraft in selected caches")
    pl.concat(pia).write_parquet(destination / "pia.parquet")
    manifest = {
        "first": str(first),
        "last": str(last),
        "days": len(files),
        "partitions": sorted(f.name for f in parts.glob("part=*.parquet")),
        "missing_days": [
            str(first + timedelta(days=i))
            for i in range((last - first).days + 1)
            if first + timedelta(days=i) not in files
        ],
        "versions": dict(
            Counter(path.resolve().parents[3].name for path in files.values())
        ),
        "input_files": [str(path) for path in files.values()],
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def prepared_parts(prepared: Path) -> list[Path]:
    """Reject incomplete partitions before relying on the absence of a flight."""
    parts = prepared / "parts"
    if not (prepared / "manifest.json").is_file():
        raise ValueError(f"Missing manifest for prepared flight input at {prepared}")
    metadata = json.loads((prepared / "manifest.json").read_text())
    files = sorted(parts.glob("part=*.parquet"))
    if not files or (
        "partitions" in metadata and metadata["partitions"] != [f.name for f in files]
    ):
        raise ValueError("Incomplete prepared flight partitions")
    return files


def batches(prepared: Path):
    for part in prepared_parts(prepared):
        yield pl.read_parquet(part, hive_partitioning=False)
