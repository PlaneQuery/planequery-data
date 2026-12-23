"""Detect possible speed-unit errors in local multilateration reports.

Compare reported speeds with timed positions on a straight section of
flight. A source name, date or change in aircraft behavior alone cannot
establish a unit error. These checks are for retrospective analysis.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import date
from statistics import median
from typing import NamedTuple

EPOCH = date(1970, 1, 1)
DAY = 86_400_000
MAX_GAP = 45_000
WINDOW = 120_000
MPS_TO_KNOTS = 3600 / 1852


class Sample(NamedTuple):
    time: int
    lat: float
    lon: float
    speed: float


class Interval(NamedTuple):
    points: list[Sample]
    knots: float
    ratio: float

    @property
    def as_reported(self) -> bool:
        return 0.9 <= self.ratio <= 1.1

    @property
    def converted(self) -> bool:
        return 0.9 * MPS_TO_KNOTS <= self.ratio <= 1.1 * MPS_TO_KNOTS


def _finite(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _point(row, t: int, source: str) -> Sample | None:
    lat, lon, alt, v = row[1:5]
    if (
        row[9] != source
        or not all(_finite(x) for x in (lat, lon, alt, v))
        or not (
            -90 <= lat <= 90
            and -180 <= lon <= 180
            and 3_000 <= alt <= 60_000
            and 40 <= v <= 850
        )
    ):
        return None
    return Sample(t, lat, lon, v)


def stretches(
    trace: dict, day: date, *, source: str = "mlat"
) -> Iterator[list[Sample]]:
    """Keep a single source on one date. A bad or ambiguous time breaks a run."""
    index = (day - EPOCH).days
    points: dict[int, Sample | None] = {}
    origin = trace["timestamp"]
    for row in trace["trace"]:
        if not isinstance(row, list) or len(row) < 10 or not _finite(row[0]):
            raise ValueError("Malformed trace row")
        t = round((origin + row[0]) * 1000)
        if t // DAY != index:
            continue
        points[t] = None if t in points else _point(row, t, source)
    batch = []
    for time in sorted(points):
        point = points[time]
        if batch and (point is None or time - batch[-1].time > MAX_GAP):
            yield batch
            batch = []
        if point is not None:
            batch.append(point)
    if batch:
        yield batch


def _miles(a: Sample, b: Sample) -> float:
    """Nautical miles along the shorter great-circle arc."""
    dy = math.radians(b.lat - a.lat)
    dx = math.radians(b.lon - a.lon)
    h = (
        math.sin(dy / 2) ** 2
        + math.cos(math.radians(a.lat))
        * math.cos(math.radians(b.lat))
        * math.sin(dx / 2) ** 2
    )
    return 12_742 * math.asin(math.sqrt(min(1.0, h))) / 1.852


def _measure(points: list[Sample]) -> Interval | None:
    if len(points) < 5:
        return None
    a, b = points[0], points[-1]
    elapsed = b.time - a.time
    middle = min(points[1:-1], key=lambda p: abs(2 * p.time - a.time - b.time))
    before, after = middle.time - a.time, b.time - middle.time
    if min(before, after) < elapsed / 4:
        return None
    length = _miles(a, b)
    left, right = _miles(a, middle), _miles(middle, b)
    if left + right > 1.02 * length:
        return None
    knots = 3_600_000 * length / elapsed
    if not 150 <= knots <= 700:
        return None
    if 3_600_000 * abs(left / before - right / after) > 0.1 * knots:
        return None
    return Interval(points, knots, knots / median(p.speed for p in points))


def intervals(batch: list[Sample]) -> list[Interval]:
    """Choose disjoint, approximately straight windows in one continuous stretch."""
    result = []
    start = 0
    for j, point in enumerate(batch):
        if point.time - batch[start].time >= WINDOW:
            checked = _measure(batch[start : j + 1])
            if checked:
                result.append(checked)
            start = j + 1
    return result


def supports_conversion(windows: list[Interval]) -> bool:
    """A mixture of supported units is too ambiguous to change the stretch."""
    n = sum(w.converted for w in windows)
    return (
        n >= 3
        and n * 10 >= len(windows) * 9
        and not any(w.as_reported for w in windows)
    )


def corrections(trace: dict, day: date) -> dict[int, float]:
    """Propose replacements by UTC millisecond. Preserve all original observations.

    Restrict any change to supported individual speeds in qualifying MLAT
    windows. Both values must exceed 80 knots so the fraction of airborne
    observations used in day_counts is unchanged.
    """
    result = {}
    for batch in stretches(trace, day):
        checks = intervals(batch)
        if not supports_conversion(checks):
            continue
        for check in checks:
            if not check.converted:
                continue
            for point in check.points:
                value = point.speed * MPS_TO_KNOTS
                if (
                    point.speed > 80
                    and value <= 700
                    and abs(value - check.knots) <= 0.15 * check.knots
                ):
                    result[point.time] = value
    return result
