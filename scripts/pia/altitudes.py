"""Estimate a daily cruise altitude offset from nearby ADS-B traffic.

The difference between geometric and pressure altitude depends heavily on
the weather. Fit a local plane in time, position and altitude to reports
from other aircraft, and take a daily median of the residuals. This is a
comparison feature only. It is unsuitable for navigation or calibration.
"""

from datetime import date

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

EXTRA_COLUMNS = ("lat", "lon", "geom_altitude_ft")


def cruise_reports(points: pl.DataFrame) -> pl.DataFrame:
    """Thin sorted reports before selecting level flight."""
    slot = pl.col("time").dt.epoch("ms") // 90_000
    first = (slot != slot.shift()) | (pl.col("icao") != pl.col("icao").shift())
    return points.filter(
        first.fill_null(True), pl.col("baro_altitude_ft") >= 13_000
    ).select(
        "icao",
        pl.col("time").dt.epoch("s").alias("t"),
        pl.col("lat", "lon").cast(pl.Float32),
        pl.col("baro_altitude_ft").alias("alt"),
        pl.col("geom_altitude_ft").alias("geom"),
        pl.coalesce("baro_rate_fpm", "geom_rate_fpm").alias("rate"),
    )


def _space(reports: pl.DataFrame) -> np.ndarray:
    lat, lon = (np.radians(reports[c].to_numpy().astype(float)) for c in ("lat", "lon"))
    seconds = reports["t"].to_numpy()
    # One distance unit is 115 minutes, 110 km or 2,900 feet. Cartesian
    # coordinates give the same scale across the antimeridian and at high latitudes.
    return np.column_stack(
        (
            (seconds - seconds.min()) / 6900,
            np.cos(lat) * np.sin(lon) * (6371 / 110),
            np.cos(lat) * np.cos(lon) * (6371 / 110),
            np.sin(lat) * (6371 / 110),
            reports["alt"].to_numpy() / 2900,
        )
    ).astype(np.float32)


def _neighbors(codes, origin, distance, index):
    """Keep the closest report per other aircraft in each sorted query."""
    ids = codes[index]
    order = ids.argsort(axis=1, kind="stable")
    sorted_codes = np.take_along_axis(ids, order, axis=1)
    first = np.ones_like(ids, dtype=bool)
    first[:, 1:] = sorted_codes[:, 1:] != sorted_codes[:, :-1]
    selected = np.empty_like(first)
    np.put_along_axis(selected, order, first, axis=1)
    return selected & (ids != codes[origin, None]) & (distance <= 3.4)


def _offsets(tree, coords, difference, codes, queries):
    """Downweight distant neighbors and outliers in two robust refits."""
    distance, index = tree.query(coords[queries], k=min(len(codes), 48), eps=0.16)
    selected = _neighbors(codes, queries, distance, index)
    usable = np.flatnonzero(selected.sum(axis=1) >= 9)
    result = np.full(len(queries), np.nan, dtype=np.float32)
    if not len(usable):
        return result
    x, y = queries[usable], index[usable]
    values = difference[y]
    basis = np.ones((*y.shape, 6))
    basis[:, :, 1:] = coords[y] - coords[x, None]
    prior = selected[usable] / (0.32 + distance[usable] ** 2)
    weights = prior
    for step in range(3):
        products = basis.swapaxes(1, 2) * weights[:, None, :]
        cov = products @ basis
        mass = weights.sum(axis=1) + 0.01
        # Penalize slopes, leaving the intercept at the query point free.
        cov[:, range(1, 6), range(1, 6)] += mass[:, None] * [
            0.018,
            0.018,
            0.018,
            0.018,
            0.006,
        ]
        fit = np.linalg.solve(cov, products @ values[:, :, None])
        residual = np.abs(values - (basis @ fit)[:, :, 0])
        if step < 2:
            weights = prior / np.maximum(1.0, residual / 60)
    noise = (weights * np.minimum(180, residual)).sum(axis=1) / mass
    bias = difference[x] - fit[:, 0, 0]
    keep = (noise < 95) & (np.abs(bias) < 300)
    result[usable[keep]] = bias[keep]
    return result


def daily_offsets(
    reports: pl.DataFrame, addresses: list[str], day: date, *, lower: bool = False
) -> pl.DataFrame:
    """Estimate one offset per address-day within a single altitude band.

    Keep the lower band separate. A short descent through it contributes
    little information, so require six observations and a median altitude
    of at least 18,000 feet. The reference traffic is the same for both.
    """
    slot = pl.col("t") // 300
    first = (slot != slot.shift()) | (pl.col("icao") != pl.col("icao").shift())
    level = reports.filter(
        (pl.col("t") // 86_400).cast(pl.Date) == day,
        (pl.col("geom") - pl.col("alt")).abs() < 3500,
        pl.col("rate").abs() <= 150,
        pl.col("alt").is_between(13_000, 51_000),
        pl.col("lat").is_finite(),
        pl.col("lon").is_finite(),
    ).filter(first.fill_null(True))
    band = (
        level["alt"].is_between(15_000, 27_000, closed="left")
        if lower
        else level["alt"] >= 27_000
    )
    pick = np.flatnonzero((level["icao"].is_in(addresses) & band).to_numpy())
    if len(level) < 10 or not len(pick):
        return pl.DataFrame(
            schema={"icao": pl.String, "day": pl.Date, "offset_ft": pl.Float32}
        )
    coords = _space(level)
    codes = level["icao"].rle_id().to_numpy()
    diff = (level["geom"] - level["alt"]).to_numpy().astype(float)
    tree = cKDTree(coords, leafsize=24)
    offsets = np.concatenate(
        [
            _offsets(tree, coords, diff, codes, pick[start : start + 4096])
            for start in range(0, len(pick), 4096)
        ]
    )
    summary = (
        level[pick]
        .with_columns(pl.Series("offset_ft", offsets))
        .filter(pl.col("offset_ft").is_finite())
        .group_by("icao", maintain_order=True)
        .agg(pl.len(), pl.col("offset_ft", "alt").median())
    )
    if lower:
        summary = summary.filter(pl.col("len") >= 6, pl.col("alt") >= 18_000)
    else:
        summary = summary.filter(pl.col("len") >= 4)
    return summary.select("icao", pl.lit(day).alias("day"), "offset_ft")
