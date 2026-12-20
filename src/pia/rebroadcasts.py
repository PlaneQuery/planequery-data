"""Find probable single-bit errors in sparse ADS-R observations.

An apparent address can occur on just one rebroadcast while a complete
moving track is visible under another address. This explains observations
without establishing that a PIA was assigned to the other aircraft.
"""

import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from math import atan2, cos, degrees, hypot, isfinite, radians
from typing import NamedTuple

import polars as pl

ADDRESS_FIELDS = [
    "icao",
    "time",
    "lat",
    "lon",
    "baro_altitude_ft",
    "ground_speed_kt",
    "track_deg",
]


def neighbors(icao: str) -> Iterator[str]:
    """Addresses in the US block that differ by exactly one bit."""
    if re.fullmatch("[aA][0-9a-fA-F]{5}", icao):
        address = int(icao, 16)
        for bit in range(20):
            yield f"{address ^ (1 << bit):06x}"


class Report(NamedTuple):
    time: int
    lat: float
    lon: float
    altitude: float | None
    speed: float | None
    track: float | None

    def valid(self):
        return (
            self.time is not None
            and isfinite(self.time)
            and self.lat is not None
            and self.lon is not None
            and -90 <= self.lat <= 90
            and -180 <= self.lon <= 180
            and all(
                x is None or isfinite(x)
                for x in (self.altitude, self.speed, self.track)
            )
        )


def displacement(a: Report, b: Report) -> tuple[float, float]:
    """East and north components of a short displacement in metres."""
    dx = (b.lon - a.lon + 180) % 360 - 180
    return 111_200 * dx * cos(radians(a.lat)), 111_200 * (b.lat - a.lat)


def _agrees(p: Report, a: Report, b: Report) -> bool:
    """Check a position strictly between two independent observations."""
    duration = (b.time - a.time) / 1000
    if not 0 < duration <= 30:
        return False
    east, north = displacement(a, b)
    speed = hypot(east, north) / duration * 3.6 / 1.852
    if not 35 <= speed <= 690:
        return False
    x, y = displacement(a, p)
    ratio = (p.time - a.time) / (b.time - a.time)
    error = hypot(x - ratio * east, y - ratio * north)
    if p.altitude is not None and a.altitude is not None and b.altitude is not None:
        height = a.altitude + ratio * (b.altitude - a.altitude)
        return error <= 225 and abs(height - p.altitude) <= 125
    # Without a height comparison require a much closer position and
    # independent agreement on speed and direction.
    heading = degrees(atan2(east, north))
    return (
        p.speed is not None
        and p.track is not None
        and error <= 60
        and abs(p.speed - speed) <= 6
        and abs((p.track - heading + 180) % 360 - 180) <= 15
    )


def _unique(points: Iterable[Report]) -> list[Report]:
    values = {p for p in points if p.valid()}
    counts = Counter(p.time for p in values)
    return sorted(p for p in values if counts[p.time] == 1)


def matches(reports: Iterable[Report], track: Iterable[Report]) -> set[int]:
    """Return supported UTC timestamps for one day. Ignore conflicting ties."""
    points = _unique(track)
    if len(points) < 10:
        return set()
    times = [r.time for r in points]
    supported = set()
    for r in _unique(reports):
        left = bisect_left(times, r.time) - 1
        right = bisect_right(times, r.time)
        if (
            left >= 0
            and right < len(points)
            and _agrees(r, points[left], points[right])
        ):
            supported.add(r.time)
    return supported


def tracks(frame: pl.DataFrame) -> dict[str, list[Report]]:
    by_address = defaultdict(list)
    for code, t, *fields in (
        frame.select(ADDRESS_FIELDS)
        .with_columns(pl.col("time").dt.epoch("ms"))
        .iter_rows()
    ):
        by_address[code].append(Report(t, *fields))
    return by_address


class RebroadcastAudit:
    """Explain sparse reports separately from whole-address assignments.

    Add each UTC date once, with *all* observations for the addresses
    of interest, and all available ordinary one-bit neighbours. Even one
    hit on a second aircraft prevents attributing a single source.
    """

    def __init__(self):
        self.total = Counter()
        self.relayed = Counter()
        self.sources = defaultdict(set)
        self.hits = defaultdict(set)

    def add(self, reports: pl.DataFrame, ordinary: pl.DataFrame):
        self.total.update(reports["icao"])
        selected = reports.filter(pl.col("type") == "adsr_icao")
        self.relayed.update(selected["icao"])
        by_code = tracks(selected)
        keys = {n for i in by_code for n in neighbors(i)}
        if not keys:
            return
        candidates = tracks(ordinary.filter(pl.col("icao").is_in(sorted(keys))))
        for i, points in by_code.items():
            for j in neighbors(i):
                if j in candidates and (times := matches(points, candidates[j])):
                    self.sources[i].add(j)
                    self.hits[i].update(times)

    def results(self) -> pl.DataFrame:
        rows = []
        for code, sources in self.sources.items():
            source = next(iter(sources)) if len(sources) == 1 else None
            hits = self.hits[code]
            total = self.total[code]
            if not source:
                reason = "multiple_sources"
            elif self.relayed[code] != total:
                reason = "mixed_sources"
            elif len(hits) * 2 < total:
                reason = "partial"
            else:
                reason = "probable_rebroadcast_error"
            days = len({t // 86_400_000 for t in hits})
            rows.append((code, source, reason, total, len(hits), days))
        return pl.DataFrame(
            rows,
            schema={
                "pia_icao": pl.String,
                "source_icao": pl.String,
                "reason": pl.String,
                "reports": pl.UInt32,
                "aligned_reports": pl.UInt32,
                "aligned_days": pl.UInt32,
            },
            orient="row",
        ).sort("pia_icao")
