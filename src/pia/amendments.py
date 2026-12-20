"""Check a change from a registration to a service number on a single flight.

A GUFI (globally unique flight identifier) can outlast a change of aircraft.
Nominate only a registered aircraft which had used its own registration
consistently and which stopped flying before the first alias flight. The
raw updates and independent positions still have to confirm this flight.
"""

from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from typing import NamedTuple

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.airframes import registered_codes
from pia.filed_routes import Routes, Update, _actual, _Filing, _filings
from pia.history import (
    _DAY_MS,
    History,
    _distance,
    distance_km,
    histories,
    histories_overlap,
    prepare_history,
)


class RevisedDeparture(NamedTuple):
    origin: str
    destination: str
    previous: datetime


class Amendment(NamedTuple):
    alias: str
    broadcast: str
    registration: str
    through: date
    gufi: str
    start: datetime
    end: datetime
    departure: datetime | None
    address: str
    filed_as: str
    # An actual runway arrival, corroborated by a separate use of the
    # alias's own registration. Never infer this from a scheduled time.
    confirmed_arrival: bool
    revised: RevisedDeparture | None = None


class _Observation(NamedTuple):
    gufi: str
    start: datetime
    end: datetime
    filing: _Filing
    at_origin: bool
    at_destination: bool
    revised: RevisedDeparture | None = None


def _revised_departure(group, legs):
    """A departure update can repeat the runway time of an earlier trip.

    Only investigate when each time identifies a different observed leg
    of the same alias on the same day. The earlier leg must have left a
    different field. Require both actual times in reports for the later
    route, then check their order and the surveillance track separately.
    """
    days = {d for d, _ in group}
    calls = {r.callsign for _, r in group}
    if (
        len(days) != 1
        or len(calls) != 1
        or any(r.registration or r.address or r.arrival for _, r in group)
    ):
        return None
    day, call = days.pop(), calls.pop()
    updates = [(r, _actual({r.departure})) for _, r in group if r.departure]
    times = {stamp for _, stamp in updates}
    if len(times) != 2 or None in times:
        return None
    previous, departure = sorted(times)
    seen = [
        [leg for leg in legs[call] if abs(leg[1] - t) <= timedelta(minutes=2)]
        for t in (previous, departure)
    ]
    if any(len(matches) != 1 for matches in seen):
        return None
    (earlier,), (later,) = seen
    alias, start, end, origin, destination = later
    if (
        earlier[0] != alias
        or earlier[3] == origin
        or earlier[2] > start
        or not earlier[1].date() == start.date() == end.date() == day
        or {r.origin for _, r in group if r.origin} != {origin}
        or {t for r, t in updates if r.destination == destination} != times
    ):
        return None
    filing = _Filing(
        day, call, None, None, {origin}, {destination}, departure, None, frozenset()
    )
    return alias, _Observation(
        group[0][1].gufi,
        start,
        end,
        filing,
        True,
        True,
        RevisedDeparture(origin, destination, previous),
    )


def _opportunities(routes: Routes, rows: list[tuple[date, Update]], aliases):
    # Include already matched flights in the ambiguity check.
    legs = defaultdict(list)
    groups = defaultdict(list)
    for (call, origin, dest), flights in routes.legs.items():
        for i, start, end in flights:
            legs[call].append((i, start, end, origin, dest))
    for day, row in rows:
        if row.gufi and row.callsign in legs:
            groups[row.gufi].append((day, row))
    selected = defaultdict(list)
    limit = timedelta(minutes=10)
    for gufi, group in groups.items():
        f = next(_filings(group), None)
        if f is None:
            revised = _revised_departure(group, legs)
            if revised and revised[0] in aliases:
                selected[revised[0]].append(revised[1])
            continue
        if (
            len(f.origins) != 1
            or len(f.destinations) != 1
            or f.address in routes.excluded
        ):
            continue
        matches = [
            (i, start, end, origin in f.origins, dest in f.destinations)
            for i, start, end, origin, dest in legs[f.call]
            if (
                f.departure
                and origin in f.origins
                and abs(start - f.departure) <= limit
            )
            or (f.arrival and dest in f.destinations and abs(end - f.arrival) <= limit)
        ]
        if len(matches) != 1:
            continue
        i, start, end, departed, arrived = matches[0]
        if i in aliases and start.date() == end.date() == f.day:
            selected[i].append(_Observation(gufi, start, end, f, departed, arrived))
    return selected


def _prior_candidates(ordinary, aliases, selected):
    """Locate the last ordinary endpoints before loading complete histories."""
    possible = defaultdict(set)
    blockers = set()
    pending = set()
    for i, observations in selected.items():
        for obs in observations:
            f = obs.filing
            if f.address:
                if f.registration == f.call and f.paired_dates:
                    possible[i].add(f.address)
                continue
            if len(aliases[i].flights) < 10:
                continue
            pending.add(i)
            if j := n_number_to_icao(f.registration):
                blockers.add(j)
    if not pending:
        return possible, blockers
    # Aggregate the times first. Asking for coordinates at the maximum
    # within each group can require retaining the entire flight archive.
    dates = {
        aliases[i].starts[0] // _DAY_MS - offset
        for i in pending
        for offset in range(15)
    }
    last = (
        ordinary.group_by("icao")
        .agg(pl.col("landing_time").max(), pl.len())
        .filter(
            pl.col("len") >= 4,
            (pl.col("landing_time").dt.epoch("ms") // _DAY_MS).is_in(sorted(dates)),
        )
        .collect(engine="streaming")
    )
    summary = (
        ordinary.join(last.lazy(), on=["icao", "landing_time"], how="semi")
        .select(
            "icao",
            pl.col("landing_time").dt.epoch("ms").alias("end"),
            "last_lat",
            "last_lon",
        )
        .collect(engine="streaming")
    )
    for i in pending:
        first = aliases[i].flights[0]
        if first.first_lat is None or first.first_lon is None:
            continue
        nearby = summary.filter(
            pl.col("end").is_between(first.start - 14 * _DAY_MS, first.start),
            (pl.col("last_lat") - first.first_lat).abs() <= 2.5,
        )
        for j, _, lat, lon in nearby.iter_rows():
            if distance_km(lat, lon, first.first_lat, first.first_lon) <= 250:
                possible[i].add(j)
    return possible, blockers


def _compatible(
    a: History, b: History, f: _Filing, blockers: dict[str, History]
) -> bool:
    last, first = b.flights[-1], a.flights[0]
    gap = first.start - last.end
    distance = _distance(last, first)
    if f.address:
        return bool(
            f.address == b.icao
            and f.registration == f.call
            and f.paired_dates
            and 0 <= gap <= 365 * _DAY_MS
            and last.destination
            and last.destination == first.origin
            and distance <= 10
        )
    common = len(a.airports.keys() & b.airports.keys())
    if (
        len(a.flights) < 10
        or not 0 <= gap <= 14 * _DAY_MS
        or distance > 250
        or common < 2
    ):
        return False
    if not f.registration:
        return True
    # A stale registration field is especially risky. Require simultaneous
    # ordinary flights under the rival code and a close, separate handoff.
    rival = blockers.get(n_number_to_icao(f.registration))
    return (
        rival is not None
        and rival.valid
        and not rival.stale_timing
        and histories_overlap(a, rival)
        and distance <= 10
        and common >= 5
        and not a.routes.keys().isdisjoint(b.routes)
    )


def amendment_queries(
    histories_by_alias: dict[str, History],
    routes: Routes,
    ordinary: pl.LazyFrame,
    rows: list[tuple[date, Update]],
    already_matched: set[str],
    register: pl.DataFrame,
    stable: dict[str, str],
) -> list[Amendment]:
    """Propose possible earlier names, without accepting an identity."""
    aliases = {
        a.icao: a
        for a in histories_by_alias.values()
        if a.icao not in already_matched
        and a.valid
        and a.category
        and not a.mixed_categories
        and not a.stale_timing
        and len(a.specific) == len(a.callsigns) == 1
        and not n_number_to_icao(next(iter(a.callsigns)))
    }
    selected = _opportunities(routes, rows, aliases)
    if not selected or not {"last_lat", "last_lon"} <= set(ordinary.collect_schema()):
        return []
    candidates, blockers = _prior_candidates(ordinary, aliases, selected)
    wanted = {j for group in candidates.values() for j in group} - routes.excluded
    if not wanted:
        return []
    registration = registered_codes(register, wanted)
    issued = {}
    if "certificate_issue_date" in register:
        issued = dict(
            register.filter(pl.col("icao").is_in(sorted(registration)))
            .group_by("icao")
            .agg(pl.col("certificate_issue_date").max())
            .iter_rows()
        )
    data = ordinary.filter(
        pl.col("icao").is_in(sorted(registration.keys() | (blockers - routes.excluded)))
    ).collect(engine="streaming")
    prior = {h.icao: h for h in histories(prepare_history(data))}
    results = []
    for i, observations in selected.items():
        a = aliases[i]
        start_day = datetime.fromtimestamp(a.starts[0] / 1000, UTC).date()
        through = datetime.fromtimestamp(a.flights[-1].end / 1000, UTC).date()
        self_days = {
            f.day
            for _, start, _, f, departed, arrived, _ in observations
            if stable.get(f.call) == i
            and n_number_to_icao(f.registration) == i
            and departed
            and arrived
            and f.departure
            and abs(start - f.departure) <= timedelta(minutes=5)
        }
        for j in sorted(candidates[i] & registration.keys() & prior.keys()):
            tail, recorded = registration[j]
            b = prior[j]
            if (
                recorded > through
                or not b.valid
                or b.stale_timing
                or b.mixed_categories
                or a.category != b.category
                or len(b.flights) < 4
                or any(leg.callsign != tail for leg in b.flights)
                or len({t // _DAY_MS for t in b.starts}) < 3
            ):
                continue
            for gufi, start, end, f, _, at_destination, revised in observations:
                if revised:
                    # A register download may lag a change of address.
                    # Require the certificate before the ordinary flights
                    # and several shared routes for this stronger check.
                    if (
                        not issued.get(j)
                        or issued[j]
                        > datetime.fromtimestamp(b.starts[0] / 1000, UTC).date()
                        or len(b.flights) < 10
                        or len(a.routes.keys() & b.routes.keys()) < 3
                    ):
                        continue
                elif recorded > start_day:
                    continue
                if f.call[-3:] != tail[-3:] and _compatible(a, b, f, prior):
                    confirmed_arrival = bool(
                        self_days - {f.day}
                        and at_destination
                        and f.arrival
                        and abs(end - f.arrival) <= timedelta(minutes=1)
                        and f.departure
                        and start <= f.departure < end
                        and not f.registration
                        and not f.address
                        and a.speeds
                        and b.speeds
                        and all(
                            abs(x - y) <= 0.1 * max(x, y)
                            for x, y in zip(a.speeds, b.speeds, strict=True)
                        )
                    )
                    results.append(
                        Amendment(
                            i,
                            f.call,
                            tail,
                            through,
                            gufi,
                            start,
                            end,
                            f.departure,
                            f.address or "",
                            f.registration or "",
                            confirmed_arrival,
                            revised,
                        )
                    )
    return sorted(results)


def _confirmed_revision(q: Amendment, reports: set[tuple[datetime, Update]]) -> bool:
    """Verify the two names and a superseded time using the original logs."""
    route = q.revised
    if not route or not q.departure or q.filed_as or q.address:
        return False
    departures = defaultdict(set)
    names = defaultdict(set)
    destinations = defaultdict(set)
    for t, r in reports:
        if (
            r.registration
            or r.address
            or r.arrival
            or r.origin != route.origin
            or not r.callsign
        ):
            return False
        if r.destination:
            destinations[r.callsign].add(r.destination)
        if r.destination == route.destination:
            names[r.callsign].add(t)
        if r.departure:
            stamp = _actual({r.departure})
            if r.callsign != q.broadcast or stamp not in (route.previous, q.departure):
                return False
            departures[stamp].add(t)
    before, after = names[q.registration], names[q.broadcast]
    stale, actual = departures[route.previous], departures[q.departure]
    return bool(
        len(before) >= 2
        and after
        and destinations[q.registration] == destinations[q.broadcast]
        and max(t for t, r in reports if r.callsign == q.registration)
        < min(t for t, r in reports if r.callsign == q.broadcast)
        and route.previous < min(before) <= max(before) < min(after)
        and max(before) < q.departure
        and min(after) <= q.departure + timedelta(minutes=15)
        and len(stale) == 1
        and stale < actual
    )


def same_flight(query: Amendment, reports: set[tuple[datetime, Update]]) -> bool:
    """Require the two names on this GUFI, with no competing amendments."""
    q = query
    names = {q.registration, q.broadcast}
    if {r.callsign for _, r in reports if r.callsign} != names:
        return False
    if any(row.gufi != q.gufi for _, row in reports):
        return False
    if q.revised:
        return _confirmed_revision(q, reports)
    # Combine the two names only for this check. Never reinterpret an
    # ambiguous filing in the ordinary route or registration scans.
    f = next(
        _filings((t.date(), r._replace(callsign=q.broadcast)) for t, r in reports), None
    )
    if (
        not f
        or len(f.origins) != 1
        or len(f.destinations) != 1
        or f.departure != q.departure
        or (f.address or "") != q.address
        or (f.registration or "") != q.filed_as
    ):
        return False
    if (
        q.address
        and {
            r.callsign
            for _, r in reports
            if r.address == q.address and r.registration == q.filed_as
        }
        != names
    ):
        return False
    # Log timestamps can trail departure. Do not trust a different name
    # appearing only after the trip, or a retrospective correction.
    before = min(t for t, r in reports if r.callsign == q.registration)
    after = min(t for t, r in reports if r.callsign == q.broadcast)
    return before <= after and before <= (f.departure or q.start) + timedelta(
        minutes=15
    )
