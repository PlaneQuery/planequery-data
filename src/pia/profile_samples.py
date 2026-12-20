"""Day-scoped local equipment samples for the resolver and masked evaluations."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from pia import equipment
from pia.equipment import Profile, combine_profiles, daily_profile
from pia.local import flight_window, prepared_parts
from pia.solver import IdentitySolver

FIELDS = {
    "nic_baro": pl.Int64,
    "sda": pl.Int64,
    "nac_v": pl.Int64,
    "nav_modes": pl.Boolean,
    "nav_qnh": pl.Boolean,
    "max_speed": pl.Float64,
    "max_height": pl.Float64,
}
_SCHEMA = {"physical": pl.String, "day": pl.Date, **FIELDS}


def _metadata(root: Path) -> dict[str, str]:
    return {
        "pia_trace_root": str(root.resolve()),
        "pia_equipment": sha256(Path(equipment.__file__).read_bytes()).hexdigest(),
    }


def _read(path: Path, root: Path) -> pl.DataFrame:
    meta = pl.read_parquet_metadata(path)
    if any(meta.get(k) != v for k, v in _metadata(root).items()):
        raise ValueError("Profile cache belongs to another source or equipment version")
    rows = pl.read_parquet(path, hive_partitioning=False)
    if rows.schema != _SCHEMA or rows.n_unique(["physical", "day"]) != len(rows):
        raise ValueError("Expected one daily profile per physical ICAO and date")
    return rows


def _write(rows: pl.DataFrame, path: Path, root: Path) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        data = Path(tmp) / "samples.parquet"
        rows.write_parquet(data, metadata=_metadata(root))
        data.chmod(0o600)
        data.replace(path)


def trace_dates(root: Path, cache: Path | None = None) -> set[date]:
    """Find trace days, skipping known directory checks on an immutable tree.

    A positive equipment sample proves its day had a traces directory. Still
    enumerate the months, check uncached days and retry any previous misses.
    """
    known = set()
    if cache is not None and cache.exists():
        known = set(_read(cache, root)["day"].unique())
    dates = set()
    for path in root.glob("year=*/month=*/day=*"):
        try:
            day = date(*(int(x.split("=")[1]) for x in path.parts[-3:]))
        except ValueError:
            # Ignore incomplete or temporary partitions.
            continue
        if day in known or (path / "traces").is_dir():
            dates.add(day)
    if not dates:
        raise ValueError(f"No local readsb trace directories under {root}")
    return dates


def sample_profiles(
    requests: pl.DataFrame, root: Path, cache: Path | None = None
) -> dict[str, Profile]:
    """Combine the requested days only, retaining the original tie order.

    The optional cache assumes an immutable local trace tree. Cache positive
    day samples, never aggregate profiles or missing files. A masked alias
    can access only the physical aircraft-days allocated to it by the caller.
    """
    if requests.is_empty():
        return {}
    if "physical" not in requests:
        requests = requests.with_columns(physical=pl.col("icao"))
    keys = requests.select("physical", "day").unique(maintain_order=True)
    previous = (
        _read(cache, root)
        if cache is not None and cache.exists()
        else pl.DataFrame(schema=_SCHEMA)
    )
    available = previous.join(keys, on=["physical", "day"], how="semi")
    found = {(i, d): Profile(*fields) for i, d, *fields in available.iter_rows()}
    missing = [(i, d) for i, d in keys.iter_rows() if (i, d) not in found]
    paths = (
        root
        / f"year={d:%Y}/month={d:%m}/day={d:%d}/traces/{i[-2:]}/trace_full_{i}.json"
        for i, d in missing
    )
    fresh = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (i, d), row in zip(missing, pool.map(daily_profile, paths), strict=True):
            if row is not None:
                found[i, d] = row
                if cache is not None:
                    fresh.append({"physical": i, "day": d, **asdict(row)})
    if fresh and cache is not None:
        _write(previous.vstack(pl.DataFrame(fresh, schema=_SCHEMA)), cache, root)

    days = defaultdict(list)
    for i, j, d in requests.select("icao", "physical", "day").iter_rows():
        if (j, d) in found:
            days[i].append(found[j, d])
    return {
        i: summary for i, rows in days.items() if (summary := combine_profiles(rows))
    }


def profile_requests(
    prepared: Path,
    ids: set[str],
    dates: set[date],
    as_of: date | None = None,
    *,
    since: date | None = None,
):
    """Sample up to six days per address, with a stable tie break on UTC date."""
    files = [prepared / "pia.parquet", *prepared_parts(prepared)]
    flights = pl.scan_parquet(files, hive_partitioning=False)
    flights = flight_window(flights, as_of, since)
    return (
        flights.filter(pl.col("icao").is_in(sorted(ids)))
        .with_columns(pl.col("takeoff_time").dt.date().alias("day"))
        .filter(pl.col("day").is_in(sorted(dates)))
        .group_by("icao", "day")
        .agg((pl.col("landing_time") - pl.col("takeoff_time")).sum().alias("duration"))
        .sort(["icao", "duration", "day"], descending=[False, True, False])
        .group_by("icao", maintain_order=True)
        .head(6)
        .select("day", "icao")
        .sort("day", "icao")
        .collect()
    )


def profile_ids(solver: IdentitySolver) -> set[str]:
    # A profile by itself cannot raise a candidate below four points to
    # the score needed to affect the default decision or runner-up margin.
    return solver.profile_candidates()


def collect_profiles(
    solver: IdentitySolver,
    prepared: Path,
    root: Path,
    as_of: date | None = None,
    cache: Path | None = None,
    *,
    since: date | None = None,
    omit_histories: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Profile]:
    """Score only plausible competitors. Missing trace days stay missing."""
    dates = trace_dates(root, cache)
    if as_of:
        dates = {d for d in dates if d <= as_of}
    requests = profile_requests(
        prepared, profile_ids(solver) - omit_histories, dates, as_of, since=since
    )
    return sample_profiles(requests, root, cache)


def read_profiles(path: Path):
    return {
        i: Profile(*fields)
        for i, *fields in pl.read_parquet(path.resolve())
        .select("icao", *Profile.__annotations__)
        .iter_rows()
    }


def write_profiles(profiles: dict[str, Profile], path: Path):
    """Write the same schema even if the selected window predates all traces."""
    pl.DataFrame(
        [{"icao": i, **asdict(v)} for i, v in sorted(profiles.items())],
        schema={"icao": pl.String, **FIELDS},
    ).write_parquet(path)
