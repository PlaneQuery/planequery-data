"""Check an apparent change of address against independent surveillance tracks.

The registration in a flight identification can differ from both the
broadcast flight number and the address in a stale equipment record.
Search only on stable callsigns with a compatible ordinary flight history.
Use positions to check the flight identification, never the address alone.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from math import cos, hypot, isfinite, radians
from statistics import median
from typing import NamedTuple

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.airframes import registered_codes
from pia.amendments import Amendment, amendment_queries
from pia.filed_routes import Routes, Update, _filings, _utc, _visit
from pia.history import (
    History,
    HistoryIndex,
    _distance,
    compare,
    histories,
    prepare_history,
)
from pia.history_model import observed_change


class Query(NamedTuple):
    alias: str
    broadcast: str
    registration: str
    # With a complete, precise match we can verify the actual filed flight
    # even after an amendment to one of its airports.
    departures: frozenset[tuple[str, datetime]]
    through: date
    # When two consecutive digits appear transposed, retain the actual
    # flight identification separately from the proposed registration.
    reported: str = ""
    # A plan can list the alias itself in the registration field but
    # retain the previous ordinary address in its equipment description.
    filed_as: str = ""
    require_second_flight: bool = False


def self_calls(flights: pl.DataFrame) -> dict[date, set[bytes]]:
    """Include a PIA's own N-number in the search only on relevant days."""
    names = defaultdict(set)
    for code, call, start, end in (
        flights.select("icao", "callsign", "takeoff_time", "landing_time")
        .drop_nulls()
        .iter_rows()
    ):
        if n_number_to_icao(call) == code:
            for day in {_utc(start).date(), _utc(end).date()}:
                for delta in (-1, 0, 1):
                    names[day + timedelta(days=delta)].add(
                        call.strip().upper().encode()
                    )
    return names


def _prior_registration(a: History, b: History, named: list) -> str | None:
    """Require self-identification on both sides of a single, nearby change."""
    if (
        a.category != b.category
        or b.changing_designators
        or min(len(a.flights), len(b.flights)) < 5
        or b.flights[-1].end > a.starts[0]
        or _distance(b.flights[-1], a.flights[0]) > 2
    ):
        return None
    e = compare(a, b)
    if (
        not e
        or e.stale_timing
        or not e.matches
        or e.longest_hours > 7 * 24
        or not e.shared_routes
        or any(
            n_number_to_icao(call) not in {None, h.icao}
            for h in (a, b)
            for call in h.callsigns
        )
    ):
        return None
    prior = [f for f in b.flights if n_number_to_icao(f.callsign) == b.icao]
    if (
        len(prior) * 2 < len(b.flights)
        or len({f.start // 86_400_000 for f in prior}) < 3
        or len({f.start // 86_400_000 for f in named}) < 5
    ):
        return None
    return prior[-1].callsign


def _utc_ms(t: int) -> datetime:
    return datetime.fromtimestamp(t / 1000, UTC).replace(tzinfo=None)


def equipment_queries(
    routes: Routes,
    ordinary: pl.LazyFrame,
    rows: Iterable[tuple[date, Update]],
    already_matched: set[str],
    *,
    register: pl.DataFrame | None = None,
) -> list[Query | Amendment]:
    """Check for an earlier code filed alongside an alias's own N-number.

    A stale equipment field can refer to a different aircraft. Require
    a single change on a common route network, or a registered but
    unobserved address with a second independent flight. Verify the
    actual tracks separately before using either registration.
    """
    aliases = {h.icao: h for h in histories(prepare_history(routes.flights))}
    stable = routes._persistent_calls(already_matched) if register is not None else {}
    rows = list(rows)
    queries: list[Query | Amendment] = (
        amendment_queries(
            aliases, routes, ordinary, rows, already_matched, register, stable
        )
        if register is not None
        else []
    )
    reports = defaultdict(list)
    addresses = defaultdict(set)
    for day, row in rows:
        i = stable.get(row.callsign) or n_number_to_icao(row.callsign)
        if i not in aliases or i in already_matched:
            continue
        if row.address and row.address != i:
            addresses[i].add(row.address)
        if row.registration and n_number_to_icao(row.registration) != i:
            addresses[i].add(None)
        reports[i, row.gufi].append((day, row))
    candidates = {
        i: next(iter(codes))
        for i, codes in addresses.items()
        if len(codes) == 1 and None not in codes and not (codes & routes.excluded)
    }
    if not candidates:
        return queries
    flights = ordinary.filter(
        pl.col("icao").is_in(sorted(set(candidates.values())))
    ).collect(engine="streaming")
    anchors = {h.icao: h for h in histories(prepare_history(flights))}
    unseen = set(candidates.values()) - anchors.keys()
    registered = (
        registered_codes(register, unseen) if unseen and register is not None else {}
    )
    for (i, gufi), updates in reports.items():
        a, b = aliases[i], anchors.get(candidates.get(i))
        if (
            not gufi
            or i not in candidates
            or not a.category
            or not a.valid
            or a.stale_timing
        ):
            continue
        filing = next(_filings(updates), None)
        if (
            not filing
            or filing.address != candidates[i]
            or n_number_to_icao(filing.registration) != i
            or not filing.paired_dates
            or a.changing_designators
        ):
            continue

        named = [f for f in a.flights if f.callsign == filing.call]
        legs = [
            (_utc_ms(f.start), _utc_ms(f.end), f.origin, f.destination) for f in named
        ]
        visit = _visit(filing, legs)
        if not visit or not any(
            abs((day - visit.start.date()).days) <= 1 for day in filing.paired_dates
        ):
            continue
        if b is None:
            if filing.call not in stable or filing.address not in registered:
                continue
            tail, observed = registered[filing.address]
            if (
                not observed
                or observed > visit.start.date()
                or not visit.precise
                or visit.origin not in filing.origins
                or visit.destination not in filing.destinations
                or sum(start.date() == visit.start.date() for start, *_ in legs) < 2
            ):
                continue
        else:
            if filing.registration != filing.call or not visit.exact_route:
                continue
            tail = _prior_registration(a, b, named)
            if not tail:
                continue
        queries.append(
            Query(
                i,
                filing.call,
                tail,
                frozenset({(gufi, visit.start)}),
                max(filing.day, _utc_ms(a.flights[-1].end).date()),
                filed_as=filing.registration,
                require_second_flight=b is None,
            )
        )
    return queries


def _precise(routes: Routes, reports, kept):
    """Index amendments agreeing on both runway times and both airports."""
    legs = defaultdict(list)
    for (call, origin, destination), flights in routes.legs.items():
        if call in kept:
            legs[call].extend((s, e, origin, destination) for _, s, e in flights)
    claims = defaultdict(set)
    grouped = defaultdict(list)
    for day, row in reports:
        grouped[row.gufi].append((day, row))
        if row.callsign in kept and row.registration:
            claims[row.callsign].add(n_number_to_icao(row.registration))
    precise = defaultdict(set)
    for gufi, updates in grouped.items():
        filing = next(_filings(updates), None)
        if not gufi or not filing:
            continue
        call = filing.call
        code = n_number_to_icao(filing.registration)
        if (
            call not in kept
            or not code
            or code in routes.excluded
            or claims[call] != {code}
            or filing.address not in {None, "", code, kept[call]}
            or not filing.departure
            or not filing.arrival
        ):
            continue
        v = _visit(filing, legs[call])
        if (
            v
            and v.precise
            and v.origin in filing.origins
            and v.destination in filing.destinations
        ):
            precise[kept[call], code].add((gufi, filing.departure))
    return precise


def _common_routes(flights, ordinary):
    """Only count routes shared with an alias, once per airport pair."""
    routes = HistoryIndex._routes(prepare_history(flights)).rename({"icao": "alias"})
    endpoints = ["takeoff_airport_ident", "landing_airport_ident"]
    pairs = (
        ordinary.select("icao", pl.col(endpoints).str.strip_chars().str.to_uppercase())
        .select(
            "icao",
            pl.min_horizontal(*endpoints).alias("a"),
            pl.max_horizontal(*endpoints).alias("b"),
        )
        .join(routes.lazy(), on=["a", "b"])
        .unique()
        .group_by("alias", "icao")
        .len()
        .filter(pl.col("len") >= 2)
        .collect(engine="streaming")
    )
    return {(i, j): n for i, j, n in pairs.iter_rows()}


def _intervening(a: History, b: History, others: Iterable[History]) -> bool:
    """Require a second history connecting a distant change of address."""
    for h in others:
        if (
            h.starts[0] < b.flights[-1].end
            or h.flights[-1].end > a.starts[0]
            or not h.category
            or h.changing_designators
            or len(a.airports.keys() & b.airports.keys() & h.airports.keys()) < 10
            or not (a.routes.keys() & b.routes.keys() & h.routes.keys())
        ):
            continue
        before, after = compare(h, b), compare(a, h)
        if (
            before
            and not before.stale_timing
            and observed_change(h, b, before) in {"home_change", "regional_change"}
            and after
            and not after.stale_timing
            and after.longest_hours <= 90 * 24
            and after.shared_routes >= 4
            and after.speed_difference <= 0.05
            and _distance(h.flights[-1], a.flights[0]) <= 150
        ):
            return True
    return False


def _transposed(registration: str, present: set[str]):
    """Consider a single adjacent digit swap, never a second known address."""
    if len(registration) != 6:
        return
    for k in range(1, len(registration) - 1):
        digits = registration[k : k + 2]
        if digits[0] == digits[1] or not digits.isdigit():
            continue
        call = registration[:k] + digits[::-1] + registration[k + 2 :]
        if (code := n_number_to_icao(call)) and code not in present:
            yield call


def queries(
    routes: Routes,
    ordinary: pl.LazyFrame,
    rows: Iterable[tuple[date, Update]],
    already_matched: set[str],
) -> list[Query]:
    """Nominate aircraft without making any decisions from the nomination."""
    kept = routes._persistent_calls(already_matched)
    if not kept:
        return []
    calls = {i: call for call, i in kept.items()}
    flights = routes.flights.filter(pl.col("icao").is_in(sorted(calls)))
    aliases = {h.icao: h for h in histories(prepare_history(flights))}
    reports = [(d, row) for d, row in rows if row.callsign in kept]
    precise = _precise(routes, reports, kept)
    common = _common_routes(flights, ordinary)
    pairs = common.keys() | precise.keys()
    if not pairs:
        return []
    # Check the single transition before materializing all flights for
    # aircraft operating the same busy routes.
    spans = (
        ordinary.group_by("icao")
        .agg(
            pl.col("takeoff_time").min().dt.epoch("ms"),
            pl.col("landing_time").max().dt.epoch("ms"),
            pl.len(),
        )
        .collect(engine="streaming")
    )
    bounds = {j: (start, end, n) for j, start, end, n in spans.drop_nulls().iter_rows()}
    present = set(spans["icao"]) | routes.excluded

    def plausible(i, j):
        if j not in bounds:
            return False
        start, end, n = bounds[j]
        a = aliases[i]
        gap = max(a.starts[0] - end, start - a.flights[-1].end)
        if gap < 0:
            return False
        return (
            gap <= 14 * 86_400_000 and ((i, j) in precise or common.get((i, j), 0) >= 6)
        ) or (
            n >= 40
            and len(a.flights) >= 40
            and end <= a.starts[0]
            and common.get((i, j), 0) >= 2
        )

    pairs = {(i, j) for i, j in pairs if plausible(i, j)}
    if not pairs:
        return []
    candidates = sorted({j for _, j in pairs})
    selected = ordinary.filter(pl.col("icao").is_in(candidates)).collect(
        engine="streaming"
    )
    aircraft = {h.icao: h for h in histories(prepare_history(selected))}
    all_aliases = list(histories(prepare_history(routes.flights)))
    result = []
    for i, j in sorted(pairs):
        a, b = aliases[i], aircraft.get(j)
        if not b or j in routes.excluded or not a.category or a.category != b.category:
            continue
        # The transition must also make sense without the filing.
        e = compare(a, b)
        if (
            not e
            or e.stale_timing
            or e.switches != 1
            or min(e.pia_flights, e.real_flights) < 20
            or not a.speeds
            or not b.speeds
            or e.speed_difference > 0.1
            or e.footprint < 0.35
            or e.shared_airports < 3
            or e.shared_routes < 1
        ):
            continue
        first, second = sorted((a, b), key=lambda h: h.starts[0])
        departures = frozenset(precise.get((i, j), ()))
        registrations = {c for c in b.callsigns if n_number_to_icao(c) == j}
        if len(registrations) != 1:
            continue
        day = datetime.fromtimestamp(second.flights[-1].end / 1000, UTC).date()
        latest = max((d for d, u in reports if u.callsign == calls[i]), default=day)
        registration = registrations.pop()
        if (
            e.longest_hours <= 14 * 24
            and _distance(first.flights[-1], second.flights[0]) <= 50
            and (departures or (e.same_base and e.shared_routes >= 6))
        ):
            result.append(
                Query(i, calls[i], registration, departures, max(day, latest))
            )
        elif (
            first is b
            and min(e.pia_flights, e.real_flights) >= 40
            and not a.changing_designators
            and not b.changing_designators
            and e.speed_difference <= 0.05
            and e.shared_routes >= 2
            and e.shared_airports >= 10
            and len(
                {f.start // 86_400_000 for f in b.flights if f.callsign == registration}
            )
            >= 5
            and not any(
                u.registration and u.registration != registration
                for _, u in reports
                if u.callsign == calls[i]
            )
            and _intervening(a, b, all_aliases)
        ):
            result.extend(
                Query(
                    i, calls[i], registration, frozenset(), max(day, latest), observed
                )
                for observed in _transposed(registration, present)
            )
    return result


class Position(NamedTuple):
    time: int  # UTC milliseconds
    lat: float
    lon: float
    altitude: float

    def valid(self):
        return (
            -90 <= self.lat <= 90
            and -180 <= self.lon <= 180
            and isfinite(self.time)
            and 500 <= self.altitude <= 60_000
        )


def matches_track(
    trace: list[Position], reports: Iterable[Position], *, sustained: bool = False
) -> bool:
    """Compare a filed flight at the actual times of surveillance reports.

    Reject inconsistent timestamps and avoid extrapolating over gaps in
    receiver coverage. Use time-separated observations so a burst of
    updates from one stop or crossing cannot establish an identity.
    """
    # A receiver can emit conflicting positions at one timestamp. Omit
    # both samples rather than let an arbitrary tie decide a match.
    samples = set(trace)
    counts = Counter(p.time for p in samples)
    points = sorted(p for p in samples if counts[p.time] == 1)
    times = [p.time for p in points]
    if len(points) < 10:
        return False
    distances = []
    matches = []
    previous = None
    for p in sorted(set(reports)):
        if not p.valid():
            continue
        if previous is not None and p.time - previous < 30_000:
            continue
        k = bisect_left(times, p.time)
        if not 0 < k < len(points):
            continue
        a, b = points[k - 1 : k + 1]
        if not a.valid() or not b.valid() or b.time - a.time > 40_000:
            continue
        previous = p.time
        ratio = (p.time - a.time) / (b.time - a.time)
        height = a.altitude + ratio * (b.altitude - a.altitude)
        lat = a.lat + ratio * (b.lat - a.lat)
        lon = a.lon + ratio * ((b.lon - a.lon + 180) % 360 - 180)
        dx = ((p.lon - lon + 180) % 360 - 180) * cos(radians(lat))
        distance = 111.2 * hypot(p.lat - lat, dx)
        distances.append(distance)
        if distance <= 0.75 and abs(height - p.altitude) <= 600:
            matches.append(p)
    if sustained:
        return (
            len(matches) >= 20
            and len(matches) == len(distances)
            and median(distances) <= 0.10
            and max(distances) <= 0.25
            and matches[-1].time - matches[0].time >= 1_200_000
        )
    return (
        len(matches) >= 8
        and len(matches) >= 0.9 * len(distances)
        and median(distances) <= 0.25
        and matches[-1].time - matches[0].time >= 600_000
    )
