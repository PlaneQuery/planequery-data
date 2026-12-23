"""Read existing local flight files. Missing days stay missing."""

import json
import os
from collections import Counter, defaultdict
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
BOUNDARY_HEIGHTS = ("first_baro_altitude_ft", "last_baro_altitude_ft")
FILES_PER_BATCH = 24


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


def stage_flights(
    files: list[Path],
    staging: Path,
    *,
    include: pl.Expr,
    partition: pl.Expr,
) -> dict[str, list[Path]]:
    """Bound the number of inputs opened by each partitioned Parquet write.

    A single lazy scan may buffer much of the source data before the sink
    writes its first row. Keep all fragments for an address together so
    flags can still be resolved across the entire observation window.
    """
    # Older partitions can lack altitude at the first and last reports.
    # Permit those omissions without silently filling required flight fields.
    sources = defaultdict(list)
    for path in files:
        schema = pl.read_parquet_schema(path)
        sources[tuple(k for k in BOUNDARY_HEIGHTS if k in schema)].append(path)
    heights = [k for k in BOUNDARY_HEIGHTS if any(k in fields for fields in sources)]
    fragments = defaultdict(list)
    index = 0
    for fields, paths in sources.items():
        optional = [
            (pl.col(k) if k in fields else pl.lit(None)).cast(pl.Int32).alias(k)
            for k in heights
        ]
        for start in range(0, len(paths), FILES_PER_BATCH):
            folder = staging / str(index)
            index += 1
            batch = paths[start : start + FILES_PER_BATCH]
            (
                pl.scan_parquet(batch, hive_partitioning=False)
                .select(*COLUMNS, *optional)
                .with_columns(pl.col("icao").str.strip_chars().str.to_lowercase())
                .filter(pl.col("icao").str.contains("^[a-f0-9]{6}$"), include)
                .with_columns(part=partition)
                .sink_parquet(
                    pl.PartitionBy(folder, key="part", include_key=False),
                    mkdir=True,
                    compression="lz4",
                )
            )
            for file in sorted(folder.glob("part=*/*.parquet")):
                fragments[file.parent.name.removeprefix("part=")].append(file)
    return dict(sorted(fragments.items()))


def prepare(files: dict[date, Path], destination: Path, catalogue: set[str]):
    """Partition by observed ICAO, retaining every leg of each US aircraft."""
    catalogue = {i.strip().lower() for i in catalogue}
    destination.mkdir(parents=True, exist_ok=False, mode=0o700)
    first, last = min(files), max(files)
    parts = destination / "parts"
    parts.mkdir()
    pia = []
    departures = set()
    with TemporaryDirectory(dir=destination) as staging:
        fragments = stage_flights(
            list(files.values()),
            Path(staging),
            include=pl.col("pia") | pl.col("icao").str.starts_with("a"),
            partition=pl.col("icao").str.slice(1, 1),
        )
        # Flags can change across dates. Keep each complete history together,
        # including non-LADD aircraft which can be genuine competitors.
        for part, paths in fragments.items():
            frame = pl.read_parquet(paths, hive_partitioning=False)
            departures.update(frame["takeoff_time"].dt.date().unique())
            aliases = catalogue | set(frame.filter(pl.col("pia"))["icao"])
            frame = frame.with_columns(
                pl.col("icao").is_in(sorted(aliases)).alias("pia")
            )
            pia.append(frame.filter("pia"))
            frame.filter(~pl.col("pia")).write_parquet(
                parts / f"part={part}.parquet", compression="lz4"
            )
    if not pia:
        raise ValueError("No aircraft in selected caches")
    pl.concat(pia).write_parquet(destination / "pia.parquet")
    manifest = {
        "first": str(first),
        "last": str(last),
        "days": len(files),
        "file_dates_without_departures": sorted(map(str, files.keys() - departures)),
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


def flight_window(rows, as_of: date | None, since: date | None = None):
    """Retain complete flights, with both UTC endpoints inside the window."""
    if as_of:
        rows = rows.filter(pl.col("landing_time").dt.date() <= as_of)
    if since:
        rows = rows.filter(pl.col("takeoff_time").dt.date() >= since)
    return rows


def _manifest(prepared: Path) -> dict:
    if not (prepared / "manifest.json").is_file():
        raise ValueError(f"Missing manifest for prepared flight input at {prepared}")
    return json.loads((prepared / "manifest.json").read_text())


def missing_flight_days(prepared: Path) -> set[date]:
    """Use complete-cache gaps, before applying any masks or time windows.

    Older manifests record missing files only. An observed departure can
    still rule out a gap if its partition has a different date.
    """
    manifest = _manifest(prepared)
    return {
        date.fromisoformat(value)
        for key in ("missing_days", "file_dates_without_departures")
        for value in manifest.get(key, ())
    }


def prepared_parts(prepared: Path) -> list[Path]:
    """Reject incomplete partitions before relying on the absence of a flight."""
    parts = prepared / "parts"
    metadata = _manifest(prepared)
    files = sorted(parts.glob("part=*.parquet"))
    if not files or (
        "partitions" in metadata and metadata["partitions"] != [f.name for f in files]
    ):
        raise ValueError("Incomplete prepared flight partitions")
    return files


def batches(prepared: Path, *, batch_rows: int = 1_000_000):
    """Limit the size of joins while keeping complete aircraft histories.

    Disk partitions can contain millions of flights. Group the addresses
    by cumulative flight count in the same order as the solver's per-file
    sort. A single busy aircraft may exceed the target batch size.
    """
    if batch_rows < 1:
        raise ValueError("Expected a positive flight count per batch")
    for part in prepared_parts(prepared):
        frame = pl.read_parquet(part, hive_partitioning=False)
        if len(frame) <= batch_rows:
            yield frame
            continue
        counts = frame.group_by("icao").len().sort("icao")
        group = (pl.col("len").cast(pl.UInt64).cum_sum() - 1) // batch_rows
        for _, addresses in counts.group_by(group, maintain_order=True):
            yield frame.filter(pl.col("icao").is_in(addresses["icao"].implode()))
