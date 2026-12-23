"""Collect evidence for pairs of complete address histories.

Only the relatively small PIA side needs to remain in memory. A batch on
the other side must contain *all* flights of each ICAO it includes.
"""

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby, pairwise
from math import cos, hypot, inf, isfinite, log, pi, radians, sin
from operator import itemgetter
from statistics import median
from typing import NamedTuple

import polars as pl

from aircraft.registration import is_valid_n_number

_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
_MAX_SWITCH_KMH = 1500
_SEARCH_DAYS = 90
MAX_ROUTE_USERS = 10
_BURST_HOURS = 21 * 24
_ADDRESS = re.compile(r"[0-9a-fA-F]{6}")
_FLIGHT_NUMBER = re.compile(r"([A-Z]{2,4})[0-9]")


def canonical_icao(value: str) -> str:
    """Treat hex addresses case-insensitively while preserving simulator IDs."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing icao in flight history")
    code = value.strip()
    return code.lower() if _ADDRESS.fullmatch(code) else value


def canonical_flights(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize once per address before grouping flights or checking overlaps."""
    if not df.height:
        return df
    changes = {
        code: normalized
        for code in df["icao"].unique()
        if (normalized := canonical_icao(code)) != code
    }
    if not changes:
        return df
    return df.with_columns(pl.col("icao").replace(changes))


class Leg(NamedTuple):
    icao: str
    start: int
    end: int
    origin: str | None
    destination: str | None
    first_lat: float | None
    first_lon: float | None
    last_lat: float | None
    last_lon: float | None
    callsign: str
    category: str
    ladd: bool


def _airport(df: pl.DataFrame, prefix: str) -> pl.Expr:
    ident, airport_id = f"{prefix}_airport_ident", f"{prefix}_airport_id"
    # Older caches have identifiers but no numeric IDs. Use the same
    # representation across cache versions.
    value = pl.lit(None, pl.String)
    if ident in df:
        value = (
            pl.col(ident)
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .replace("", None)
        )
    if airport_id in df:
        value = value.fill_null(pl.lit("#") + pl.col(airport_id).cast(pl.String))
    return value


def prepare_history(df: pl.DataFrame) -> pl.DataFrame:
    """Use UTC milliseconds and remove contained copies from daily caches."""
    if not df.width:
        df = pl.DataFrame(
            schema={
                "icao": pl.String,
                "takeoff_time": pl.Datetime("ms"),
                "landing_time": pl.Datetime("ms"),
            }
        )

    def text(column):
        return (
            pl.col(column)
            .cast(pl.String)
            .fill_null("")
            .str.strip_chars()
            .str.to_uppercase()
            if column in df
            else pl.lit("")
        )

    for column in ("icao", "takeoff_time", "landing_time"):
        if df[column].null_count():
            raise ValueError(f"Missing {column} in flight history")
    legs = df.select(
        "icao",
        pl.col("takeoff_time").dt.epoch("ms").alias("start"),
        pl.col("landing_time").dt.epoch("ms").alias("end"),
        _airport(df, "takeoff").alias("origin"),
        _airport(df, "landing").alias("destination"),
        *(
            pl.col(k) if k in df else pl.lit(None, pl.Float64).alias(k)
            for k in ("first_lat", "first_lon", "last_lat", "last_lon")
        ),
        text("callsign").alias("callsign"),
        text("category").alias("category"),
        pl.col("ladd").fill_null(False)
        if "ladd" in df
        else pl.lit(False).alias("ladd"),
        *(["last_message_time"] if "last_message_time" in df else []),
    ).sort(["icao", "start"])
    # Drop only a shorter suffix with an identical observed endpoint. Missing
    # coordinates and genuine overlaps are never grounds to discard a flight.
    same = pl.all_horizontal(
        pl.col(k).eq_missing(pl.col(k).shift())
        for k in (
            "icao",
            "end",
            "callsign",
            "last_lat",
            "last_lon",
            "category",
            "ladd",
            "last_message_time",
        )
        if k in legs
    )
    contained = (
        same
        & pl.col("last_lat").is_finite()
        & pl.col("last_lon").is_finite()
        & (pl.col("start") > pl.col("start").shift())
        & (pl.col("start") < pl.col("end"))
    )
    return legs.filter(~contained.fill_null(False)).select(Leg._fields)


def specific_callsign(s: str) -> bool:
    return (
        4 <= len(s) <= 8
        and s[0].isalpha()
        and s.isalnum()
        # After isalnum(), a non-letter in an ASCII ID is a digit.
        and (not s.isalpha() if s.isascii() else any(c.isdigit() for c in s))
        and not is_valid_n_number(s)
        and not s.startswith(("TEST", "VFR", "IFR", "UNKNOWN"))
    )


def _designator(callsign: str) -> str | None:
    match = _FLIGHT_NUMBER.match(callsign)
    return match[1] if match else None


class History:
    def __init__(self, flights: list[Leg], callsigns: Iterable[str] = ()):
        self.flights = flights
        self.icao = flights[0].icao
        self.starts = [f.start for f in flights]
        self.valid = all(f.start <= f.end for f in flights) and all(
            a.end <= b.start and a.start < b.start for a, b in pairwise(flights)
        )
        self.callsigns = {f.callsign for f in flights if f.callsign} | set(callsigns)
        categories = Counter(
            f.category for f in flights if f.category not in ("", "A0")
        )
        self.category = max(categories, key=categories.get, default=None)

    # An invalid or overlapping timeline may never need a full profile.
    @cached_property
    def specific(self) -> set[str]:
        return set(filter(specific_callsign, self.callsigns))

    @cached_property
    def ladd(self) -> bool:
        return any(f.ladd for f in self.flights)

    @cached_property
    def airports(self) -> Counter:
        return Counter(
            ap for f in self.flights for ap in (f.origin, f.destination) if ap
        )

    @cached_property
    def base(self) -> str | None:
        return max(self.airports, key=self.airports.get, default=None)

    @cached_property
    def mixed_categories(self) -> bool:
        """Two emitter categories recur on different UTC dates.

        A default category, a duplicate packet, or an isolated bad day
        cannot establish that an address is used by different aircraft.
        """
        days = defaultdict(set)
        for f in self.flights:
            if f.category and f.category != "A0":
                days[f.category].add(f.start // _DAY_MS)
        return sum(len(d) >= 2 for d in days.values()) > 1

    @cached_property
    def stale_timing(self) -> bool:
        """Do repeated day-long, near-stationary records dominate the timeline?

        Such extensions can produce a convincing but spurious alternation
        between two unrelated addresses. Preserve their occupied intervals
        for conflict checks. Missing coordinates cannot establish this.
        """
        if len(self.flights) < 3:
            return False
        suspect = sum(
            f.end - f.start >= 20 * _HOUR_MS and _distance(f, f) < 250
            for f in self.flights
        )
        return suspect >= 3 and 2 * suspect > len(self.flights)

    @cached_property
    def routes(self) -> Counter:
        """Airport pairs, counting return flights on the same route."""
        return Counter(
            (f.origin, f.destination)
            if f.origin < f.destination
            else (f.destination, f.origin)
            for f in self.flights
            if f.origin and f.destination and f.origin != f.destination
        )

    @cached_property
    def callsign_days(self) -> dict[str, set[int]]:
        result = defaultdict(set)
        for flight in self.flights:
            if flight.callsign in self.specific:
                result[flight.callsign].add(flight.start // _DAY_MS)
        return result

    @cached_property
    def changing_designators(self) -> frozenset[str]:
        """Prefixes used for a changing series of flight numbers.

        Count both variety and changes on consecutive legs. A daily service
        may repeat the same numbers over a long history. A short observation
        or a single recurring callsign cannot establish a series.
        """
        if len(self.specific) < 4:
            return frozenset()
        counts = Counter(_designator(call) for call in self.specific)
        candidates = {key for key, n in counts.items() if key and n >= 4}
        if not candidates:
            return frozenset()
        changes = Counter(
            key
            for a, b in pairwise(self.flights)
            if a.callsign != b.callsign
            and (key := _designator(a.callsign)) in candidates
            and key == _designator(b.callsign)
        )
        legs = len(self.flights)
        return frozenset(
            key
            for key in candidates
            if 2 * counts[key] >= legs or 2 * changes[key] >= legs - 1
        )

    @property
    def span_hours(self) -> float:
        return (self.flights[-1].end - self.flights[0].start) / _HOUR_MS

    @property
    def sustained(self) -> bool:
        return self.span_hours >= _BURST_HOURS

    @property
    def cadence_hours(self) -> float:
        # A handful of observations in a short burst tells us little about
        # normal spacing. Give these sparse histories at least three weeks.
        return max(_BURST_HOURS, self.span_hours) / max(1, len(self.flights) - 1)

    @cached_property
    def _speed_statistics(self) -> tuple[tuple[float, float] | None, int]:
        speeds = []
        for leg in self.flights:
            if leg.end <= leg.start:
                continue
            km = _distance(leg, leg)
            if km > 150 and isfinite(km):
                speed = km * _HOUR_MS / (leg.end - leg.start)
                if speed < 1150:
                    speeds.append(speed)
        return ((median(speeds), max(speeds)), len(speeds)) if speeds else (None, 0)

    @property
    def speeds(self) -> tuple[float, float] | None:
        """Typical and peak ground speed proxies on longer legs, in km/h."""
        return self._speed_statistics[0]

    @cached_property
    def switch_speed_limit(self) -> float:
        """Conservative travel screen between tracks, in km/h.

        A leg's straight-line average understates cruise speed. Allow for
        detours, climbs and wind, and keep the general limit on sparse data.
        A comparison always uses the higher limit of the two histories.
        """
        speeds, count = self._speed_statistics
        if speeds is None or count < 2:
            return _MAX_SWITCH_KMH
        return min(_MAX_SWITCH_KMH, max(500, 2.5 * speeds[1]))


def _day_boundary_overlap(previous: Leg, current: Leg) -> bool:
    """Recognize a day-long cache extension or two compatible midnight fragments."""
    if (
        previous.start // _DAY_MS >= current.start // _DAY_MS
        or previous.category != current.category
    ):
        return False
    if previous.end - previous.start >= 20 * _HOUR_MS:
        return True
    if not previous.callsign or previous.callsign != current.callsign:
        return False
    # The second record has already started when the first one ends. For
    # short fragments, require both positions and allow up to 1,200 km/h
    # between these observations plus 5 km for endpoint uncertainty.
    hours = (previous.end - current.start) / _HOUR_MS
    return _distance(previous, current) <= 5 + 1200 * hours


def _daily_history(rows: list[Leg], callsigns: Iterable[str]) -> History:
    """Coalesce overlapping day-spanning cache records of the *same* ICAO.

    The daily extractor can extend yesterday's record into today's first
    flight. Preserve the union of the occupied times, both outside endpoints
    and all callsigns. Never bridge a gap or repair a cross-address overlap.
    """
    history = History(rows, callsigns)
    if history.valid:
        return history
    merged = []
    for leg in rows:
        if leg.end < leg.start:
            return history
        if merged and merged[-1] == leg:
            continue
        if merged and merged[-1].end > leg.start:
            prior = merged[-1]
            if not _day_boundary_overlap(prior, leg):
                return history
            last = prior if prior.end >= leg.end else leg
            merged[-1] = prior._replace(
                end=last.end,
                destination=last.destination,
                last_lat=last.last_lat,
                last_lon=last.last_lon,
                ladd=prior.ladd or leg.ladd,
            )
        else:
            merged.append(leg)
    return History(merged, history.callsigns)


def histories(legs: pl.DataFrame, callsigns: Mapping[str, set[str]] | None = None):
    for icao, rows in groupby(legs.iter_rows(), key=itemgetter(0)):
        yield _daily_history(
            list(map(Leg._make, rows)), (callsigns or {}).get(icao, ())
        )


def _endpoints(df: pl.DataFrame) -> pl.DataFrame:
    """Annotate each leg with the available time on either side."""
    same = pl.col("icao")
    # The final comparison uses the dominant category of a complete history.
    # A single inconsistent observation at an address change must not hide
    # an otherwise compatible competitor from the search.
    varying = df.filter(
        (same == same.shift()) & (pl.col("category") != pl.col("category").shift())
    )["icao"].unique()
    return df.select(
        "icao",
        "start",
        "end",
        "origin",
        "destination",
        pl.when(same.is_in(varying.implode()))
        .then(pl.lit(""))
        .otherwise(pl.col("category"))
        .alias("category"),
        pl.when(same == same.shift()).then(pl.col("end").shift()).alias("prev"),
        pl.when(same == same.shift(-1)).then(pl.col("start").shift(-1)).alias("next"),
    )


def _queries(legs: pl.DataFrame, before: bool) -> pl.DataFrame:
    """Index by airport and day, then check exact time bounds after joining."""
    t, limit, airport, other = (
        ("start", "prev", "origin", "end")
        if before
        else ("end", "next", "destination", "start")
    )
    time = pl.col(t)
    horizon = _SEARCH_DAYS * _DAY_MS
    lo = pl.max_horizontal(pl.col(limit), time - horizon) if before else time
    hi = time if before else pl.min_horizontal(pl.col(limit), time + horizon)
    return (
        legs.select(
            pl.col("icao").alias("pia"),
            pl.col(airport).alias("airport"),
            pl.col("category").alias("cat"),
            pl.col(other).alias("other"),
            pl.col(limit).is_null().alias("terminal"),
            lo.alias("lo"),
            hi.alias("hi"),
            pl.int_ranges(lo // _DAY_MS, hi // _DAY_MS + 1).alias("day"),
        )
        .drop_nulls("airport")
        .explode("day", empty_as_null=False)
    )


def _switches(legs: pl.DataFrame, queries: pl.DataFrame, before: bool) -> pl.DataFrame:
    t, limit, airport = (
        ("end", "next", "destination") if before else ("start", "prev", "origin")
    )
    possible = (
        (pl.col(limit) >= pl.col("other"))
        if before
        else (pl.col(limit) <= pl.col("other"))
    )
    return (
        legs.select(
            "icao",
            "category",
            t,
            limit,
            pl.col(airport).alias("airport"),
            (pl.col(t) // _DAY_MS).alias("day"),
        )
        .join(queries, on=["airport", "day"])
        .filter(
            (pl.col("icao") != pl.col("pia"))
            & pl.col(t).is_between("lo", "hi")
            & possible.fill_null(True)
            & (
                (pl.col("category") == pl.col("cat"))
                | pl.col("category").is_in(["", "A0"])
                | pl.col("cat").is_in(["", "A0"])
            )
        )
        .select(
            "icao",
            "pia",
            (pl.col("terminal") | pl.col(limit).is_null()).alias("terminal"),
        )
    )


@dataclass(frozen=True, slots=True)
class Evidence:
    pia: str
    real: str
    pia_flights: int
    real_flights: int
    switches: int
    matches: int
    breaks: int
    shared_callsigns: int
    shared_airports: int
    footprint: float
    same_base: bool
    ladd: bool
    longest_hours: float
    shortest_hours: float
    nearby: int
    close: int
    fast: int
    recency: float
    shared_routes: int = 0
    route_footprint: float = 0
    away_switch_airports: int = 0
    relative_gap: float = 0
    speed_difference: float = 0
    recent_callsign: bool = False
    persistent_callsign: str | None = None
    stale_timing: bool = False
    implausible_switch: bool = False
    unconfirmed_stop: bool = False
    scheduled_handoff: bool = False
    matched_callsigns: tuple[str, ...] = ()

    @property
    def repaired_gap(self) -> bool:
        """Does one block fill an actual airport gap in the other timeline?"""
        return self.switches == self.matches == 2 and self.breaks > 0


def distance_km(lat1, lon1, lat2, lon2) -> float:
    """Approximate separation of two observed points, wrapping at ±180°."""
    if (
        lat1 is None
        or lon1 is None
        or lat2 is None
        or lon2 is None
        or not (isfinite(lat1) and isfinite(lon1) and isfinite(lat2) and isfinite(lon2))
    ):
        return inf
    longitude = (lon1 - lon2 + 180) % 360 - 180
    return 111 * hypot(lat1 - lat2, longitude * cos(radians((lat1 + lat2) / 2)))


def _distance(a: Leg, b: Leg) -> float:
    """Approximate km from the end of a to the start of b."""
    return distance_km(a.last_lat, a.last_lon, b.first_lat, b.first_lon)


def _implausible_switch(a: Leg, b: Leg, hours: float, limit_kmh: float) -> bool:
    """Screen extracted flight boundaries for implausible positioning.

    Endpoints can be well away from an airport. Compare the observed
    positions on the globe, allowing 10 km of error in addition to travel
    at the higher speed limit. Missing data cannot establish a jump.
    """
    angle = (10 + limit_kmh * hours) / 6371
    if angle >= pi:
        return False
    lat, lon, x, y = a.last_lat, a.last_lon, b.first_lat, b.first_lon
    if (
        lat is None
        or lon is None
        or x is None
        or y is None
        or not (-90 <= lat <= 90 and -90 <= x <= 90)
        or not (-180 <= lon <= 180 and -180 <= y <= 180)
    ):
        return False
    haversine = sin(radians(x - lat) / 2) ** 2 + (
        cos(radians(lat)) * cos(radians(x)) * sin(radians(y - lon) / 2) ** 2
    )
    return haversine > sin(angle / 2) ** 2


def _recent_callsign(alias: History, anchor: History, common: set[str]) -> bool:
    """Make sure it was the common callsign that was used close in time."""
    for call in common:
        days = sorted(anchor.callsign_days[call])
        for d in alias.callsign_days[call]:
            i = bisect_left(days, d - 14)
            if i < len(days) and days[i] <= d + 14:
                return True
    return False


def _one_flight_service(
    alias: History,
    anchor: History,
    switches: list[tuple[Leg, Leg]],
) -> bool:
    """Check for a single leg under an address differing by one bit.

    A scheduled service number can be shared across an entire fleet.
    Require an observed gap in that aircraft's schedule, both endpoints
    near the expected locations, and repeated service on this exact route.
    A one-bit difference alone supplies no points.
    """
    f = alias.flights[0]
    if (
        len(switches) != 2
        or not f.origin
        or not f.destination
        or f.origin == f.destination
        or not _ADDRESS.fullmatch(alias.icao)
        or not _ADDRESS.fullmatch(anchor.icao)
        or (int(alias.icao, 16) ^ int(anchor.icao, 16)).bit_count() != 1
    ):
        return False
    close = False
    for left, right in switches:
        gap = right.start - left.end
        distance = _distance(left, right)
        if gap > _DAY_MS or distance > 30:
            return False
        if left.destination == right.origin and gap <= 2 * _HOUR_MS and distance <= 2:
            close = True
    return (
        close
        and _recent_callsign(alias, anchor, {f.callsign})
        and sum(
            leg.callsign == f.callsign
            and leg.origin == f.origin
            and leg.destination == f.destination
            for leg in anchor.flights
        )
        >= 3
    )


def histories_overlap(a: History, b: History) -> bool:
    """Check intervals without requiring evidence for an identity match."""
    flights = sorted(a.flights + b.flights, key=lambda f: f.start)
    return any(x.end > y.start or x.start == y.start for x, y in pairwise(flights))


def disconnected_histories(a: History, b: History) -> bool:
    """Check for repeated airport mismatches across two interleaved histories.

    Give the match the benefit of the doubt if the aircraft share at
    least two airports. Unknown endpoints cannot establish a mismatch.
    """
    if len(a.airports.keys() & b.airports.keys()) >= 2:
        return False
    mismatches = 0
    flights = sorted(a.flights + b.flights, key=lambda f: f.start)
    for x, y in pairwise(flights):
        if x.icao == y.icao or not x.destination or not y.origin:
            continue
        if x.destination == y.origin:
            return False
        mismatches += 1
    return mismatches >= 4


def compatible_histories(a: History, b: History) -> bool:
    """Check whether independently identified histories can coexist.

    A long gap between fleet flight numbers weakens inference without
    creating a physical conflict. Require compatible categories and times.
    """
    if not a.valid or not b.valid:
        return False
    if a.category and b.category and a.category != b.category:
        return False
    return not histories_overlap(a, b)


def compare(
    alias: History, anchor: History, *, corroborated_switch: bool = False
) -> Evidence | None:
    """Score only consecutive switches in the combined timeline.

    Inserting a block of one history can explain a previously unexplained
    airport change in the other. Count that repair once, even if both ends
    of the inserted block match. Every unmatched boundary remains visible.
    """
    if not (alias.valid and anchor.valid):
        return None
    if alias.category and anchor.category and alias.category != anchor.category:
        return None
    a, b = alias.flights, anchor.flights
    switches = []
    repairs = 0
    previous = -1
    for k, f in enumerate(a):
        i = bisect_left(anchor.starts, f.start)
        if i == previous:
            continue
        if previous >= 0:
            switches.append((a[k - 1], b[previous]))
            repairs += bool(
                a[k - 1].destination and f.origin and a[k - 1].destination != f.origin
            )
        if i > 0:
            switches.append((b[i - 1], f))
            if i < len(b):
                repairs += bool(
                    b[i - 1].destination
                    and b[i].origin
                    and b[i - 1].destination != b[i].origin
                )
        previous = i
    if previous < len(b):
        switches.append((a[-1], b[previous]))
    if any(x.end > y.start or x.start >= y.start for x, y in switches):
        return None
    gaps = [(y.start - x.end) / _HOUR_MS for x, y in switches]
    matches = [
        (gap, _distance(x, y))
        for gap, (x, y) in zip(gaps, switches)
        if (x.destination and x.destination == y.origin)
    ]
    shared = alias.airports.keys() & anchor.airports.keys()
    common = alias.specific & anchor.specific
    scheduled_handoff = False
    if common and len(a) == 1 and anchor.changing_designators:
        # A single flight cannot demonstrate a changing series itself.
        # Unrelated calls observed outside this leg do not identify it.
        scheduled = {c for c in common if _designator(c) in anchor.changing_designators}
        common -= scheduled
        if a[0].callsign in scheduled and _one_flight_service(alias, anchor, switches):
            common.add(a[0].callsign)
            scheduled_handoff = True
    if alias.changing_designators:
        shared_series = alias.changing_designators & anchor.changing_designators
        if shared_series:
            # A flight number can move between aircraft in the same fleet.
            # A single change at a shared airport after a day or more is
            # insufficient, even if the airport and flight number agree.
            if len(switches) == 1 and gaps[0] >= 24 and not corroborated_switch:
                return None
            common = {c for c in common if _designator(c) not in shared_series}
    # Single-use coincidences and aircraft with rotating callsigns must
    # never supply a substitute for missing flight boundaries.
    persistent = None
    if len(common) == len(alias.specific) == len(anchor.specific) == 1:
        call = next(iter(common))
        if min(len(alias.callsign_days[call]), len(anchor.callsign_days[call])) >= 2:
            persistent = call
    shared_routes = alias.routes.keys() & anchor.routes.keys()
    route_footprint = sum(
        min(alias.routes[k] / len(a), anchor.routes[k] / len(b))
        for k in sorted(shared_routes)
    )
    away = {
        x.destination
        for x, y in switches
        if x.destination
        and x.destination == y.origin
        and x.destination not in (alias.base, anchor.base)
    }
    speed_difference = 0
    switch_limit = _MAX_SWITCH_KMH
    if alias.speeds and anchor.speeds:
        # One statistic alone can be misleading on sparse or truncated legs.
        speed_difference = min(
            abs(log(x / y)) for x, y in zip(alias.speeds, anchor.speeds)
        )
        switch_limit = max(alias.switch_speed_limit, anchor.switch_speed_limit)
    footprint = (
        sum(
            min(alias.airports[k] / len(a), anchor.airports[k] / len(b))
            for k in sorted(shared)
        )
        / 2
    )
    return Evidence(
        alias.icao,
        anchor.icao,
        len(a),
        len(b),
        len(switches),
        len(matches),
        repairs,
        len(common),
        len(shared),
        footprint,
        bool(alias.base and alias.base == anchor.base),
        anchor.ladd,
        max(gaps),
        min(gaps),
        sum(d < 1 for _, d in matches),
        sum(d < 0.2 for _, d in matches),
        sum(h < 5 for h, _ in matches),
        sum(1 / (1 + h / 96) for h, _ in matches),
        len(shared_routes),
        route_footprint,
        len(away),
        max(gaps) / max(0.5, alias.cadence_hours, anchor.cadence_hours),
        speed_difference,
        _recent_callsign(alias, anchor, common),
        persistent,
        alias.stale_timing or anchor.stale_timing,
        # A bad switch is negative evidence about this pair, even if
        # the two individual histories have reliable times. Keep it
        # in the ranking so the runner-up gains no artificial margin.
        any(
            _implausible_switch(x, y, hours, switch_limit)
            for (x, y), hours in zip(switches, gaps, strict=True)
        ),
        # A common airport can describe two aircraft passing in opposite
        # directions. A sole change over several kilometres at flying speed
        # is poor evidence of a stop. An in-flight change can still be
        # established separately from the trajectory or registration.
        len(switches) == len(matches) == 1
        and gaps[0] <= 5 / 60
        and isfinite(matches[0][1])
        and matches[0][1] > max(3, 180 * gaps[0]),
        scheduled_handoff,
        tuple(sorted(common)),
    )


def combined_history(ordinary: History, aliases: list[History]) -> History:
    """Keep the observed address on each leg for the direct switch check."""
    legs = ordinary.flights.copy()
    for alias in aliases:
        legs.extend(alias.flights)
    combined = History(sorted(legs, key=lambda f: f.start))
    combined.icao = ordinary.icao
    # Earlier flights with a fixed callsign cannot make a later series of
    # flight numbers into evidence of identity by diluting its frequency.
    combined.changing_designators = combined.changing_designators.union(
        ordinary.changing_designators, *(h.changing_designators for h in aliases)
    )
    # An established alias is evidence of eligibility even without a LADD flag.
    combined.ladd = True
    return combined


def adjacent_contacts(alias: History, combined: History) -> dict[str, set[str]]:
    """Return the airports where each alias is directly adjacent to a switch.

    An intervening ordinary flight can invalidate an apparent alias-to-alias
    transition. Check adjacency on the complete combined timeline.
    """
    result = defaultdict(set)
    legs = sorted(alias.flights + combined.flights, key=lambda f: f.start)
    for a, b in pairwise(legs):
        if (
            a.icao == b.icao
            or not a.destination
            or a.destination != b.origin
            or not 0 <= b.start - a.end <= _SEARCH_DAYS * _DAY_MS
        ):
            continue
        if a.icao == alias.icao:
            result[b.icao].add(a.destination)
        elif b.icao == alias.icao:
            result[a.icao].add(a.destination)
    result.pop(combined.icao, None)
    return dict(result)


def adjacent_aliases(alias: History, combined: History) -> set[str]:
    """Return aliases directly adjacent to a matching switch."""
    return set(adjacent_contacts(alias, combined))


class HistoryIndex:
    """Reuse PIA search windows across batches of ordinary aircraft."""

    def __init__(
        self, pia: pl.DataFrame, callsigns: Mapping[str, set[str]] | None = None
    ):
        legs = prepare_history(pia)
        self.aliases = {h.icao: h for h in histories(legs, callsigns)}
        self.legs = legs
        endpoints = _endpoints(legs)
        self.queries = [_queries(endpoints, before) for before in (True, False)]
        self.by_callsign = defaultdict(set)
        self.ordinary_by_callsign = defaultdict(set)
        self.route_users: Counter[tuple[str, str]] = Counter()
        self.base_users: Counter[tuple[str, str]] = Counter()
        for h in self.aliases.values():
            for s in h.specific:
                self.by_callsign[s].add(h.icao)
        # A broadcast with no reconstructed flight can still disprove
        # exclusivity. Only aliases with a timeline can be compared below.
        for icao, values in (callsigns or {}).items():
            if icao not in self.aliases:
                for call in values & self.by_callsign.keys():
                    self.by_callsign[call].add(icao)

    @cached_property
    def short_connections(self) -> dict[str, bool]:
        """Index short changes to another alias at the same airport.

        Include turns under five hours, or under one day for aliases that
        also share a route. Allow another day if the aircraft positions
        agree within a kilometre. A true value marks a quick turn and a
        shared route.
        A connection can weaken a proposed match to an ordinary aircraft,
        but never supplies a match on its own.
        """
        active = [h for h in self.aliases.values() if h.valid and not h.stale_timing]
        departures = defaultdict(list)
        for h in active:
            for k, f in enumerate(h.flights):
                if f.origin:
                    departures[f.origin].append((f.start, h.icao, k))
        for events in departures.values():
            events.sort()
        found = {}
        checked = set()
        for h in active:
            i = h.icao
            for k, f in enumerate(h.flights):
                events = departures.get(f.destination)
                if not events:
                    continue
                # An intervening leg on either address breaks this switch.
                end = f.end + 2 * _DAY_MS
                if k + 1 < len(h.starts):
                    end = min(end, h.starts[k + 1])
                lo = bisect_left(events, (f.end,))
                hi = bisect_left(events, (end,), lo)
                for start, j, pos in events[lo:hi]:
                    if i == j or (i, j) in checked:
                        continue
                    other = self.aliases[j]
                    if pos and other.starts[pos - 1] >= f.start:
                        continue
                    if (
                        start - f.end >= _DAY_MS
                        and _distance(f, other.flights[pos]) >= 1
                    ):
                        continue
                    checked.update(((i, j), (j, i)))
                    e = compare(h, other)
                    if not e or e.implausible_switch:
                        continue
                    # A longer stop needs a shared route and plausible
                    # flight speeds. A small plane and a jet can share a
                    # hangar and visit the same nearby airports.
                    if not e.fast and (not e.shared_routes or e.speed_difference > 0.2):
                        continue
                    shared_fast = bool(e.fast and e.shared_routes)
                    for code in (i, j):
                        found[code] = shared_fast or found.get(code, False)
        return found

    @cached_property
    def rapid_alternatives(self) -> frozenset[str]:
        """Return only quick changes supported by a shared route."""
        return frozenset(i for i, strong in self.short_connections.items() if strong)

    def pairs(self, legs: pl.DataFrame) -> dict[str, set[str]]:
        # A candidate search omits most aircraft at the same base. Measure
        # congestion on complete histories, including overlapping flights.
        # Use the most frequent departure airport and count each active
        # aircraft once. Resolve ties consistently across batches.
        bases = (
            legs.group_by("icao")
            .agg(
                pl.len(),
                pl.col("origin", "category").mode().min(),
            )
            .filter(pl.col("len") >= 10)
            .group_by("origin", "category")
            .len()
        )
        for origin, category, count in bases.iter_rows():
            if origin and category:
                self.base_users[origin, category] += count
        endpoints = _endpoints(legs)
        switches = pl.concat(
            [
                _switches(endpoints, q, before)
                for q, before in zip(self.queries, (True, False))
            ]
        )
        # Keep an endpoint switch or a repeated interior pattern. Same-call
        # evidence can also nominate pairs across missing days and airports.
        candidates = (
            switches.group_by("icao", "pia")
            .agg(pl.col("terminal").any(), pl.len())
            .filter(pl.col("terminal") | (pl.col("len") >= 2))
        )
        pairs = self._compatible_pairs(legs, candidates)
        shared = (
            legs.select("icao", "callsign")
            .filter(pl.col("callsign").is_in(list(self.by_callsign)))
            .unique()
        )
        for i, s in shared.iter_rows():
            self.ordinary_by_callsign[s].add(i)
            pairs[i].update((self.by_callsign[s] & self.aliases.keys()) - {i})
        if self._shared_routes.height:
            # Each ordinary ICAO occurs in just one batch. A busy route
            # can be recognized even if all its other users were rejected
            # by the timing screen above.
            candidates = legs.join(
                self._shared_routes, on=["origin", "destination"], how="semi"
            )
            counts = self._routes(candidates).group_by("a", "b").len()
            for a, b, n in counts.iter_rows():
                self.route_users[a, b] += n
        return pairs

    @cached_property
    def _shared_routes(self) -> pl.DataFrame:
        """Count ordinary users even when the flight ID changes on renewal."""
        counts = Counter(
            r for h in self.aliases.values() if h.specific for r in h.routes
        )
        routes = [r for r, n in counts.items() if n >= 2]
        return pl.DataFrame(
            routes + [(b, a) for a, b in routes],
            schema={"origin": pl.String, "destination": pl.String},
            orient="row",
        )

    @staticmethod
    def _routes(legs: pl.DataFrame) -> pl.DataFrame:
        """A return trip and its outbound leg count as one route."""
        return (
            legs.filter(pl.col("origin") != pl.col("destination"))
            .select(
                "icao",
                pl.min_horizontal("origin", "destination").alias("a"),
                pl.max_horizontal("origin", "destination").alias("b"),
            )
            .unique()
        )

    @cached_property
    def _alias_routes(self) -> pl.DataFrame:
        return self._routes(self.legs).rename({"icao": "pia"})

    def route_pairs(
        self, legs: pl.DataFrame, *, users: Counter | None = None
    ) -> dict[str, set[str]]:
        """Nominate histories with at least three distinct shared routes.

        These pairs are for separate scoring with a model trained on the
        wider search. A route match alone never establishes a change.
        """
        shared = self._routes(legs).join(self._alias_routes, on=["a", "b"])
        if users is not None:
            # Count all ordinary users, including aircraft eliminated by
            # time conflicts and users shared with multiple aliases.
            counts = shared.group_by("a", "b").agg(pl.col("icao").n_unique())
            for a, b, count in counts.iter_rows():
                users[a, b] += count
        pairs = shared.group_by("icao", "pia").len().filter(pl.col("len") >= 3)
        return self._compatible_pairs(legs, pairs)

    @cached_property
    def _flight_windows(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Screen busy schedules first, then check every remaining interval.

        Expanding thousands of flights across every possible aircraft at
        a busy airport can consume several gigabytes. Use up to 32 evenly
        spaced flights to reject obvious conflicts before the full join.
        Both parts retain the time order needed by the as-of search.
        """
        windows = self.legs.select(pl.col("icao").alias("pia"), "start", "end").sort(
            "end"
        )
        step = (pl.len().over("pia") + 31) // 32
        index = pl.col("pia").cum_count().over("pia") - 1
        first = windows.select((index % step) == 0).to_series()
        return windows.filter(first), windows.filter(~first)

    def comparison_rows(
        self,
        rows: pl.DataFrame,
        pairs: Mapping[str, set[str]],
        routes: Mapping[str, set[str]],
        *,
        retain: set[str],
        overlap_calls: set[str],
    ) -> pl.DataFrame:
        """Skip entire ordinary histories only when no comparison can succeed.

        Counts for *all* base, route and callsign users have already been
        recorded. Registrations, relays and possible overlap witnesses need
        the original histories even when compare() cannot score the pair.
        """
        shared = set()
        keep = set(retain)
        for call, users in self.ordinary_by_callsign.items():
            if call in overlap_calls:
                keep.update(users)
            else:
                shared.update(users)

        timing = []
        for i, categories in (
            rows.group_by("icao").agg(pl.col("category").unique()).iter_rows()
        ):
            if i in keep:
                continue
            # Coalescing never joins differing categories. The dominant
            # category may change, but cannot be absent from the raw set.
            known = set(categories) - {"", "A0"}
            possible = [
                j
                for j in pairs.get(i, set()) | routes.get(i, set())
                if not known
                or not self.aliases[j].category
                or self.aliases[j].category in known
            ]
            if i in shared:
                # Only call nominations can bypass the interval screen.
                timing.extend((i, j) for j in possible)
            elif possible:
                keep.add(i)
        if timing:
            checks = pl.DataFrame(timing, schema=["icao", "pia"], orient="row")
            keep.update(self._compatible_pairs(rows, checks))
        return rows.filter(pl.col("icao").is_in(list(keep)))

    def _compatible_pairs(
        self, legs: pl.DataFrame, candidates: pl.DataFrame
    ) -> dict[str, set[str]]:
        # Discard competing schedules before converting millions of rows to
        # Python objects. A single ordinary flight starting strictly before
        # a PIA landing and ending after its takeoff rules out the pair.
        # The exact merge in compare() also checks directly nominated pairs.
        candidates = candidates.select("icao", "pia")
        ordinary = legs.select(
            "icao",
            pl.col("start").alias("departure"),
            pl.col("end").alias("arrival"),
        )
        for intervals in self._flight_windows:
            if candidates.is_empty() or intervals.is_empty():
                break
            # Expand in end-time order instead of sorting the larger join.
            windows = intervals.join(candidates, on="pia", maintain_order="left")
            conflicts = (
                windows.join_asof(
                    ordinary,
                    by="icao",
                    left_on="end",
                    right_on="departure",
                    strategy="backward",
                    allow_exact_matches=False,
                    # prepare_history sorts the right side by (icao, start).
                    check_sortedness=False,
                )
                .filter(pl.col("arrival") > pl.col("start"))
                .select("icao", "pia")
                .unique()
            )
            candidates = candidates.join(
                conflicts, on=["icao", "pia"], how="anti", maintain_order="left"
            )
        pairs = defaultdict(set)
        for i, j in candidates.iter_rows():
            pairs[i].add(j)
        return pairs
