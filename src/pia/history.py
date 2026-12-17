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
from math import cos, hypot, inf, isfinite, log, radians
from statistics import median
from typing import NamedTuple

import polars as pl

from aircraft.registration import is_valid_n_number

_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
_SEARCH_DAYS = 90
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
        and any(c.isdigit() for c in s)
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
        self.specific = set(filter(specific_callsign, self.callsigns))
        self.ladd = any(f.ladd for f in flights)
        self.airports = Counter(
            ap for f in flights for ap in (f.origin, f.destination) if ap
        )
        self.base = max(self.airports, key=self.airports.get, default=None)
        categories = Counter(
            f.category for f in flights if f.category not in ("", "A0")
        )
        self.category = max(categories, key=categories.get, default=None)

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
            tuple(sorted((f.origin, f.destination)))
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
    def speeds(self) -> tuple[float, float] | None:
        """Typical and peak ground speed proxies on longer legs, in km/h."""
        speeds = []
        for leg in self.flights:
            if leg.end <= leg.start:
                continue
            km = _distance(leg, leg)
            if km > 150 and isfinite(km):
                speed = km * _HOUR_MS / (leg.end - leg.start)
                if speed < 1150:
                    speeds.append(speed)
        return (median(speeds), max(speeds)) if speeds else None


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
    for icao, rows in groupby(legs.iter_rows(), key=lambda row: row[0]):
        yield _daily_history(
            [Leg(*row) for row in rows], (callsigns or {}).get(icao, ())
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


def _distance(a: Leg, b: Leg) -> float:
    """Approximate km from the end of a to the start of b."""
    if any(
        v is None or not isfinite(v)
        for v in (a.last_lat, a.last_lon, b.first_lat, b.first_lon)
    ):
        return inf
    longitude = (a.last_lon - b.first_lon + 180) % 360 - 180
    return 111 * hypot(
        a.last_lat - b.first_lat,
        longitude * cos(radians((a.last_lat + b.first_lat) / 2)),
    )


def _recent_callsign(alias: History, anchor: History, common: set[str]) -> bool:
    """Make sure it was the common callsign that was used close in time."""
    for call in common:
        days = sorted(anchor.callsign_days[call])
        for d in alias.callsign_days[call]:
            i = bisect_left(days, d - 14)
            if i < len(days) and days[i] <= d + 14:
                return True
    return False


def histories_overlap(a: History, b: History) -> bool:
    """Check intervals without requiring evidence for an identity match."""
    flights = sorted(a.flights + b.flights, key=lambda f: f.start)
    return any(x.end > y.start or x.start == y.start for x, y in pairwise(flights))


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
    if alias.speeds and anchor.speeds:
        # One statistic alone can be misleading on sparse or truncated legs.
        speed_difference = min(
            abs(log(x / y)) for x, y in zip(alias.speeds, anchor.speeds)
        )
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


def adjacent_aliases(alias: History, combined: History) -> set[str]:
    """Return aliases directly adjacent to a matching switch.

    An intervening ordinary flight can invalidate an apparent alias-to-alias
    transition. Check adjacency on the complete combined timeline.
    """
    result = set()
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
            result.add(b.icao)
        elif b.icao == alias.icao:
            result.add(a.icao)
    result.discard(combined.icao)
    return result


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
        for h in self.aliases.values():
            for s in h.specific:
                self.by_callsign[s].add(h.icao)
        # A broadcast with no reconstructed flight can still disprove
        # exclusivity. Only aliases with a timeline can be compared below.
        for icao, values in (callsigns or {}).items():
            if icao not in self.aliases:
                for call in values & self.by_callsign.keys():
                    self.by_callsign[call].add(icao)

    def pairs(self, legs: pl.DataFrame) -> dict[str, set[str]]:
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
        # Discard competing schedules before converting millions of rows to
        # Python objects. A single ordinary flight starting strictly before
        # a PIA landing and ending after its takeoff rules out the pair.
        # The exact merge in compare() also checks directly nominated pairs.
        candidates = candidates.select("icao", "pia")
        if candidates.height:
            windows = candidates.join(
                self.legs.select(pl.col("icao").alias("pia"), "start", "end"), on="pia"
            ).sort("end")
            conflicts = (
                windows.join_asof(
                    legs.select(
                        "icao",
                        pl.col("start").alias("departure"),
                        pl.col("end").alias("arrival"),
                    ),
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
            candidates = candidates.join(conflicts, on=["icao", "pia"], how="anti")
        pairs = defaultdict(set)
        for i, j in candidates.iter_rows():
            pairs[i].add(j)
        shared = (
            legs.select("icao", "callsign")
            .filter(pl.col("callsign").is_in(list(self.by_callsign)))
            .unique()
        )
        for i, s in shared.iter_rows():
            self.ordinary_by_callsign[s].add(i)
            pairs[i].update((self.by_callsign[s] & self.aliases.keys()) - {i})
        return pairs
