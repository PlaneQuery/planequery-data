"""Day-balanced transponder and performance measurements from local ADS-B.

The address is only a join key. Masked examples discard days that could
have supplied observations to both sides of a split.
"""

import json
from datetime import date
from pathlib import Path

import polars as pl

_QUALITY = ("nac_p", "nac_v", "gva", "sda", "nic", "nic_baro")
_NAV = (
    "nav_heading_deg",
    "nav_qnh_hpa",
    "nav_altitude_fms_ft",
    "nav_altitude_mcp_ft",
    "roll_deg",
)
_REPORTS = tuple(f"n_{name}" for name in _NAV) + ("n_nav_modes",)
_RATES = ("n_brate", "n_grate", "level")
_PERFORMANCE = (
    "p95_alt",
    "p95_gs",
    "peak_baro_altitude_ft",
    "peak_ground_speed_kt",
    "climb90",
    "climb98",
    "desc10",
    "desc02",
)
_MEANS = _QUALITY + _RATES + _REPORTS + ("q_nac_v", "full100")
_SPREAD = ("nac_v", "nac_p", "n_grate", "n_nav_modes")
_TAILS = ("p95_alt", "p95_gs")
STATUS = (
    *_MEANS,
    *(f"{name}_high" for name in _REPORTS),
    *(f"{name}_std" for name in _SPREAD),
)
PERFORMANCE = (
    *_PERFORMANCE,
    *(f"{name}_high" for name in _PERFORMANCE),
    *(f"{name}_low" for name in _TAILS),
)
FIELDS = ("days", *STATUS, *PERFORMANCE)


def day_counts(points: pl.DataFrame) -> pl.DataFrame:
    """Reduce one UTC partition with all observations for each address."""
    altitude = pl.col("baro_altitude_ft")
    speed = pl.col("ground_speed_kt")
    rate = pl.coalesce("baro_rate_fpm", "geom_rate_fpm")
    return points.group_by("icao", maintain_order=True).agg(
        pl.len(),
        pl.col("time").min().alias("start"),
        pl.col("time").max().alias("end"),
        (speed > 80).sum().alias("n_air"),
        altitude.count().alias("n_baro"),
        (altitude % 100 == 0).sum().alias("baro100"),
        pl.col("baro_rate_fpm").count().alias("n_brate"),
        pl.col("geom_rate_fpm").count().alias("n_grate"),
        (rate == 0).sum().alias("level"),
        *[pl.col(n).count().alias(f"n_{n}") for n in _NAV],
        (pl.col("nav_modes").list.len() > 0).sum().alias("n_nav_modes"),
        pl.col(*_QUALITY).mean().cast(pl.Float32),
        pl.col("nac_v").drop_nulls().quantile(0.5).alias("q_nac_v"),
        altitude.quantile(0.95).alias("p95_alt"),
        speed.quantile(0.95).alias("p95_gs"),
        speed.max().alias("peak_ground_speed_kt"),
        altitude.max().alias("peak_baro_altitude_ft"),
        rate.quantile(0.90).alias("climb90"),
        rate.quantile(0.98).alias("climb98"),
        rate.quantile(0.10).alias("desc10"),
        rate.quantile(0.02).alias("desc02"),
    )


def daily(counts: pl.DataFrame, day: date) -> pl.DataFrame:
    """Skip very short and mostly stationary traces."""
    return (
        counts.filter(
            pl.col("start").dt.date() == day,
            # A midnight report can also occur in the next partition.
            pl.col("end").dt.date() == day,
            pl.col("len") >= 70,
            pl.col("n_air") > 0.35 * pl.col("len"),
        )
        .select(
            "icao",
            pl.lit(day).alias("day"),
            pl.col(*_QUALITY, "q_nac_v"),
            pl.col(*_RATES) / pl.col("len"),
            (pl.col(*_REPORTS) / pl.col("n_air")).clip(0, 1),
            (pl.col("baro100") > 0.97 * pl.col("n_baro")).alias("full100"),
            pl.col(*_PERFORMANCE),
        )
        .with_columns(pl.exclude("icao", "day").cast(pl.Float32))
        .with_columns(pl.col("desc10", "desc02").abs())
    )


def summarize(days: pl.DataFrame) -> pl.DataFrame:
    """An aircraft reporting for longer on one day still gets one vote."""
    return days.group_by("icao").agg(
        pl.len().alias("days"),
        pl.col(*_MEANS).mean(),
        pl.col(*_REPORTS).quantile(0.85).name.suffix("_high"),
        pl.col(*_SPREAD).std().name.suffix("_std"),
        pl.col(*_PERFORMANCE).median(),
        pl.col(*_PERFORMANCE).quantile(0.9).name.suffix("_high"),
        pl.col(*_TAILS).quantile(0.1).name.suffix("_low"),
    )


def split_days(days: pl.DataFrame, masked: pl.DataFrame, labels: pl.DataFrame):
    """Allocate original daily reports using only the split's observed flights.

    The common source must be removed from the pool of complete profiles,
    even if one side ends up with no usable reports.
    """
    assignments = (
        masked.select(
            "icao",
            pl.date_ranges(
                pl.col("takeoff_time").dt.date(),
                pl.col("landing_time").dt.date(),
            ).alias("day"),
        )
        .explode("day", empty_as_null=False)
        .unique()
        .join(
            labels.select("pia_icao", "real"),
            left_on="icao",
            right_on="pia_icao",
            how="left",
            validate="m:1",
        )
        .with_columns(pl.coalesce("real", "icao").alias("real"))
        .filter(pl.len().over("real", "day") == 1)
    )
    return assignments.join(
        days.rename({"icao": "real"}), on=["real", "day"], validate="1:1"
    ).drop("real")


def aggregate(paths: list[Path], *, prefixes: tuple[str, ...] = ("a",)) -> pl.DataFrame:
    """Keep peak memory bounded by processing a slice of each sorted day."""
    days = pl.scan_parquet(paths, hive_partitioning=False)
    frames = []
    for tag in (
        f"{prefix}{n:x}" for prefix in dict.fromkeys(prefixes) for n in range(16)
    ):
        subset = days.filter(
            pl.col("icao").is_between(pl.lit(f"{tag}0000"), pl.lit(f"{tag}ffff"))
        ).collect(engine="streaming")
        if not subset.is_empty():
            frames.append(summarize(subset))
    if not frames:
        raise ValueError("No usable daily measurements")
    return pl.concat(frames).sort("icao")


def _partitions(
    root: Path, as_of: date | None, since: date | None = None
) -> list[Path]:
    metadata = json.loads((root / "signatures.json").read_text())
    days = [date.fromisoformat(d) for d in metadata["days"]]
    if as_of:
        days = [d for d in days if d <= as_of]
    if since:
        days = [d for d in days if d >= since]
    if not days:
        raise ValueError("Prepare measurements for the requested date range")
    return [root / "daily" / f"{d}.parquet" for d in days]


def measurement_days(
    root: Path,
    addresses: set[str],
    *,
    as_of: date | None = None,
    since: date | None = None,
    masked: pl.DataFrame | None = None,
    labels: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Look up the measured days of shortlisted aircraft.

    Include both halves of a masked split when removing shared days,
    even for a lookup that asks for only one of the two addresses.
    """
    if (masked is None) != (labels is None):
        raise ValueError("Supply both the masked flights and the labels")
    ids = set(addresses)
    if labels is not None:
        aliases = dict(labels.select("pia_icao", "real").iter_rows())
        ids = {aliases.get(i, i) for i in addresses}
    data = (
        pl.scan_parquet(_partitions(root, as_of, since), hive_partitioning=False)
        .filter(pl.col("icao").is_in(sorted(ids)))
        .collect(engine="streaming")
    )
    if labels is None:
        return data
    hidden = pl.col("icao").is_in(labels["real"].implode())
    visible = data.filter(~hidden)
    replacements = split_days(data.filter(hidden), masked, labels)
    return pl.concat([visible, replacements.select(visible.columns)]).filter(
        pl.col("icao").is_in(sorted(addresses))
    )


def read_signatures(
    root: Path,
    *,
    as_of: date | None = None,
    since: date | None = None,
    masked: pl.DataFrame | None = None,
    labels: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Replace the entire profile of each masked aircraft, including missing days."""
    paths = _partitions(root, as_of, since)
    # Always re-aggregate bounded runs from their eligible daily inputs.
    if as_of or since:
        meta = json.loads((root / "signatures.json").read_text())
        all_profiles = aggregate(paths, prefixes=tuple(meta.get("prefixes", ["a"])))
    else:
        all_profiles = pl.read_parquet(root / "signatures.parquet")
    if masked is None and labels is None:
        return all_profiles
    if masked is None or labels is None:
        raise ValueError("Supply both the masked flights and the labels")
    ids = set(labels["real"])
    replacements = summarize(
        measurement_days(
            root,
            ids | set(labels["pia_icao"]),
            as_of=as_of,
            since=since,
            masked=masked,
            labels=labels,
        )
    )
    return pl.concat(
        [all_profiles.filter(~pl.col("icao").is_in(sorted(ids))), replacements]
    )
