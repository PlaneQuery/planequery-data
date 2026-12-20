"""Complete short trips inside an established series of address changes.

A closed trip does not improve continuity at the home airport, so the
sequence fit has little reason to select it. Require independent evidence
away from home. Never use one recovered trip to support the next one.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Mapping
from itertools import combinations, pairwise
from math import inf

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.altimetry import Altitudes
from pia.equipment import Profile, compatibility
from pia.history import (
    Evidence,
    History,
    HistoryIndex,
    Leg,
    _designator,
    _distance,
    combined_history,
    compare,
    distance_km,
    specific_callsign,
)
from pia.local import BOUNDARY_HEIGHTS

_HOUR = 3_600_000
_DAY = 24 * _HOUR
Heights = dict[tuple[str, int, int], tuple[int | None, int | None]]


def boundary_heights(pia: pl.DataFrame) -> Heights:
    """Use the same flight keys as the histories. Ignore ambiguous copies."""
    if not set(BOUNDARY_HEIGHTS) <= set(pia.columns):
        return {}
    records = pia.select(
        "icao",
        pl.col("takeoff_time", "landing_time").dt.epoch("ms"),
        *BOUNDARY_HEIGHTS,
    )
    result = {}
    for code, start, end, first, last in records.iter_rows():
        key = code, start, end
        if result.setdefault(key, (first, last)) != (first, last):
            result[key] = (None, None)
    return result


def local_circuits(a: History, b: History, e: Evidence) -> tuple[Leg, Leg, Leg] | None:
    """A local circuit between two others, followed by a separate trip.

    At training fields unrelated aircraft can share a runway, altitude and
    timing. Require four consecutive changes at the same base and verify both
    the outbound and inbound routes of a later trip far from the field.
    """
    home = a.base
    if (
        e.switches != 4
        or e.matches != 4
        or e.stale_timing
        or e.shared_routes < 2
        or not home
        or b.base != home
        or b.mixed_categories
        or not a.category
        or a.category != b.category
        or e.real_flights < 20
        or e.pia_flights < 5
        or a.span_hours > 30 * 24
        or len(a.specific) != 1
        or len({f.start // _DAY for f in a.flights}) < 4
        or any(f.callsign not in a.specific for f in a.flights)
    ):
        return None
    cut = bisect_left(b.starts, a.starts[0])
    if not 0 < cut < len(b.flights) - 1:
        return None
    before, after, resume = b.flights[cut - 1 : cut + 2]
    first, out, back = a.flights[0], a.flights[1], a.flights[-1]
    circuits = before, first, after
    if (
        before.start // _DAY != after.end // _DAY
        or any(f.origin != home or f.destination != home for f in circuits)
        or out.origin != home
        or back.destination != home
        or resume.origin != home
        or not out.destination
        or not back.origin
        or len({home, out.destination, back.origin}) < 3
        or not 0 <= out.start - after.end <= 7 * _DAY
        or not 0 <= resume.start - back.end <= 14 * _DAY
        or _distance(after, out) > 1
        or _distance(back, resume) > 1
    ):
        return None
    frequency = [
        b.routes[tuple(sorted((home, p)))] for p in (out.destination, back.origin)
    ]
    # A single distant endpoint also occurs in local training schedules.
    # Require independent travel days and check for gaps throughout the trip.
    away_days = {
        f.start // _DAY for f in a.flights[1:] if 500 <= _distance(f, first) < inf
    }
    if (
        min(frequency) < 1
        or max(frequency) < 5
        or len(away_days) < 2
        or any(_distance(f, g) > 25 for f, g in pairwise(a.flights[1:]))
        or any(n_number_to_icao(f.callsign) != b.icao for f in b.flights)
    ):
        return None
    gaps = [g.start - f.end for f, g in pairwise(circuits)]
    if min(gaps) > _HOUR / 2 or max(gaps) > 4 * _HOUR:
        return None
    if any(_distance(f, g) > 0.5 for f, g in pairwise(circuits)):
        return None
    for f, g in combinations(circuits, 2):
        if (
            distance_km(f.first_lat, f.first_lon, g.first_lat, g.first_lon) > 0.05
            or distance_km(f.last_lat, f.last_lon, g.last_lat, g.last_lon) > 0.1
        ):
            return None
    return circuits


def confirmed_circuits(
    index: HistoryIndex,
    candidates: list[tuple[Evidence, tuple[Leg, Leg, Leg]]],
    heights: Heights,
    occupied: set[str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes,
) -> dict[str, tuple[Evidence, None]]:
    """Check the departure measurements, exclusivity and all competing batches."""
    uses = Counter(i for e, _ in candidates for i in (e.pia, e.real))
    result = {}
    for e, circuits in candidates:
        i, j = e.pia, e.real
        a = index.aliases[i]
        call = next(iter(a.specific))
        readings = {
            heights.get((f.icao, f.start, f.end), (None, None))[0] for f in circuits
        }
        if (
            i in eligible
            and j not in occupied
            and forbidden.get(i) != j
            and uses[i] == uses[j] == 1
            and index.by_callsign.get(call) == {i}
            and not index.ordinary_by_callsign.get(call)
            and len(readings) == 1
            and None not in readings
            and j in profiles
            and compatibility(profiles.get(i), profiles[j]) >= 0
            and not altitudes.doubtful(a, j)
        ):
            result[i] = e, None
    return result


def _service(h: History) -> str | None:
    tags = {_designator(f.callsign) for f in h.flights if specific_callsign(f.callsign)}
    return next(iter(tags)) if len(tags) == 1 else None


def truncated_connection(a: Leg, b: Leg, heights: Heights) -> bool:
    """A snapped airport is unreliable if coverage stops well above it."""
    arrival = heights.get((a.icao, a.start, a.end), (None, None))[1]
    departure = heights.get((b.icao, b.start, b.end), (None, None))[0]
    return (
        all(v is not None and 10_000 <= v <= 55_000 for v in (arrival, departure))
        and b.start - a.end >= _HOUR
        and _distance(a, b) <= 100
    )


def _bracket(
    trip: History, anchor: History, timeline: History, service: list[History]
) -> tuple[History, History, Evidence] | None:
    """Locate a closed trip between established periods of the same service."""
    home = trip.base
    first, last = trip.flights[0], trip.flights[-1]
    split = bisect_left(timeline.starts, first.start)
    if not 0 < split < len(timeline.flights):
        return None
    arrival, departure = timeline.flights[split - 1 : split + 1]
    if (
        arrival.end > first.start
        or departure.start < last.end
        or arrival.destination != home
        or departure.origin != home
        or max(first.start - arrival.end, departure.start - last.end) > 21 * _DAY
        or max(_distance(arrival, first), _distance(last, departure)) > 5
    ):
        return None
    earlier, later = [], []
    for h in service:
        if h.flights[-1].end <= first.start:
            earlier.append(h)
        elif h.starts[0] >= last.end:
            later.append(h)
        else:
            return None
    if not earlier or not later:
        return None
    previous = max(earlier, key=lambda h: h.flights[-1].end)
    following = min(later, key=lambda h: h.starts[0])
    if (
        first.start - previous.flights[-1].end > 60 * _DAY
        or following.starts[0] - last.end > 60 * _DAY
        or (arrival.icao != previous.icao and departure.icao != following.icao)
        or any(
            h.flights[0].origin != home or h.flights[-1].destination != home
            for h in (previous, following)
        )
    ):
        return None
    e = compare(trip, anchor, corroborated_switch=True)
    if not e or e.matches != 2 or e.switches != 2 or not e.shared_routes:
        return None
    return previous, following, e


def bracketed_trips(
    anchors: Mapping[str, History],
    aliases: Mapping[str, History],
    established: Mapping[str, str],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes,
) -> dict[str, tuple[Evidence, str]]:
    """Require two independent aliases and a distinctive cruise measurement."""
    occupants = defaultdict(list)
    for i, j in accepted.items():
        if i in aliases:
            occupants[j].append(aliases[i])
    groups = defaultdict(list)
    for i, j in established.items():
        if j not in anchors or not anchors[j].ladd:
            continue
        for prefix in aliases[i].changing_designators:
            groups[j, prefix].append(aliases[i])

    options = defaultdict(list)
    for (real, prefix), service in groups.items():
        anchor = anchors[real]
        if (
            len(service) < 2
            or anchor.category not in {"A2", "A3"}
            or not anchor.base
            or anchor.stale_timing
        ):
            continue
        timeline = combined_history(anchor, occupants[real])
        if not timeline.valid:
            continue
        for i in eligible:
            trip = aliases[i]
            if (
                trip.category != anchor.category
                or trip.base != anchor.base
                or trip.flights[0].origin != anchor.base
                or trip.flights[-1].destination != anchor.base
                or not 24 <= trip.span_hours <= 30 * 24
                or trip.stale_timing
                or prefix not in trip.changing_designators
                or len(trip.specific) != len(trip.flights)
                or _service(trip) != prefix
            ):
                continue
            match = _bracket(trip, anchor, timeline, service)
            if not match:
                continue
            before, after, e = match
            options[i].append((before, after, e))

    results = {}
    for i, candidates in options.items():
        if len(candidates) != 1:
            continue
        before, after, e = candidates[0]
        if forbidden.get(i) == e.real or any(
            compatibility(profiles.get(i), profiles.get(j)) < 4
            for j in (before.icao, after.icao, e.real)
        ):
            continue
        trip, anchor = aliases[i], anchors[e.real]
        # Require an independently repeated route even on the longer trips.
        shared = trip.routes.keys() & anchor.routes.keys()
        rich = e.shared_routes >= 3 and e.shortest_hours <= 24
        if rich:
            if not shared & (before.routes.keys() | after.routes.keys()):
                continue
        elif not any(
            anchor.routes[r] >= 4 and before.routes[r] and after.routes[r]
            for r in shared
        ):
            continue
        if altitudes.confirms_trip(trip, e.real, before, after, rich=rich):
            results[i] = e, before.icao
    return results


def _jet_leg(f: Leg, minimum_km: int) -> bool:
    length = _distance(f, f)
    return (
        bool(f.origin and f.destination)
        and f.origin != f.destination
        and length >= minimum_km
        and f.end > f.start
        and 450 <= length * _HOUR / (f.end - f.start) <= 1100
    )


def _outbound(
    anchor: History,
    timeline: History,
    before: Leg,
    after: Leg,
    options: list[History],
) -> History | None:
    """A unique outbound trip can explain a missing departure from home.

    The ordinary address must make both connections, including a direct
    return from an airport seen only once in the entire accepted timeline.
    A gap at home or a recurring destination supplies much weaker evidence.
    """
    home, away = anchor.base, after.origin
    if (
        not home
        or not away
        or home == away
        or before.icao != anchor.icao
        or after.icao != anchor.icao
        or before.destination != home
        or after.destination != home
        or timeline.airports[away] != 1
        or not 0 < after.start - before.end <= 92 * _DAY
    ):
        return None
    # A competing address partially in the gap also makes it ambiguous.
    trips = [
        h
        for h in options
        if h.starts[0] < after.start and h.flights[-1].end > before.end
    ]
    if len(trips) != 1:
        return None
    trip = trips[0]
    first, last = trip.flights[0], trip.flights[-1]
    if (
        not 2 <= len(trip.flights) <= 4
        or trip.span_hours > 24
        or first.origin != home
        or last.destination != away
        or not 0 <= first.start - before.end <= 16 * _HOUR
        or not 0 <= after.start - last.end <= 90 * _DAY
        or _distance(before, first) > 3
        or _distance(last, after) > 1
        or not all(
            _jet_leg(f, 500) and specific_callsign(f.callsign) for f in trip.flights
        )
        or len({f.callsign for f in trip.flights}) != len(trip.flights)
        or not trip.speeds
        or not anchor.speeds
        or abs(trip.speeds[0] / anchor.speeds[0] - 1) > 0.05
    ):
        return None
    for a, b in pairwise(trip.flights):
        if (
            a.destination in (home, away)
            or a.destination != b.origin
            or _distance(a, b) > 10
        ):
            return None
    return trip


def _complete_trip(
    anchor: History,
    before: Leg,
    after: Leg,
    flights: list[Leg],
    heights: Heights,
    ratings: list[float],
    established: set[str],
) -> bool:
    hub = before.destination
    first, last = flights[0], flights[-1]
    if (
        first.origin != hub
        or last.destination != hub
        or max(_distance(before, first), _distance(last, after)) > 2
        or max(first.start - before.end, after.start - last.end) > 5 * _DAY
        or len({f.callsign for f in flights}) != len(flights)
        or min(ratings) < 0
    ):
        return False
    if not all(_jet_leg(f, 350) for f in flights):
        return False

    stops = set()
    truncated = 0
    for a, b in pairwise(flights):
        if a.destination == hub or not 0 <= b.start - a.end <= 2 * _DAY:
            return False
        if a.destination == b.origin and _distance(a, b) <= 10:
            if anchor.airports[a.destination] >= 4:
                stops.add(a.destination)
        elif not truncated and truncated_connection(a, b, heights):
            truncated += 1
        else:
            return False

    # A simple out-and-back can fit many schedules at a busy airport.
    # Require two different confirmed addresses and compatible equipment
    # on both legs. Longer trips can supply a repeated route and two
    # additional stops independently established on the ordinary address.
    if len(flights) == 2:
        return (
            before.icao != after.icao
            and {before.icao, after.icao} <= established
            and min(ratings) >= 4
            and all(_distance(f, f) >= 2000 for f in flights)
        )
    return (
        len(flights) >= 4
        and len(stops) >= 2
        and sum(_distance(f, f) >= 1200 for f in flights) >= 2
        and any(
            anchor.routes[tuple(sorted((f.origin, f.destination)))] >= 10
            for f in flights
        )
    )


def sequence_trips(
    anchors: Mapping[str, History],
    aliases: Mapping[str, History],
    accepted: Mapping[str, str],
    sequences: set[str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    heights: Heights,
    *,
    leaders: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Fill whole trips only, rejecting competing explanations."""
    counts = Counter(accepted[i] for i in sequences)
    if max(counts.values(), default=0) < 15:
        return {}
    peers = defaultdict(dict)
    for i, h in aliases.items():
        if (
            len(h.flights) <= 4
            and h.valid
            and not h.stale_timing
            and (tag := _service(h))
        ):
            peers[h.category, tag][i] = h
    proposals = []
    for real, n in counts.items():
        if n < 15 or real not in anchors:
            continue
        anchor = anchors[real]
        if (
            anchor.category not in {"A2", "A3"}
            or not anchor.speeds
            or anchor.speeds[0] < 700
            or not anchor.valid
            or anchor.stale_timing
        ):
            continue
        occupied = {i: h for i, h in aliases.items() if accepted.get(i) == real}
        timeline = combined_history(anchor, list(occupied.values()))
        if not timeline.valid:
            continue
        for (category, _), service in peers.items():
            known = service.keys() & occupied.keys()
            established = known & sequences
            if category != anchor.category or len(established) < 15:
                continue
            options = [h for i, h in service.items() if i not in occupied]
            outbound = (
                bool(leaders)
                and anchor.ladd
                and len(anchor.flights) >= 100
                and anchor.airports[anchor.base] >= 50
                and len(established) >= 20
                and sum(anchor.base in service[i].airports for i in established) >= 10
            )
            for a, b in pairwise(timeline.flights):
                hub = a.destination
                if outbound and hub != b.origin:
                    candidate = _outbound(anchor, timeline, a, b, options)
                    if (
                        candidate is not None
                        and (i := candidate.icao) in eligible
                        and i not in accepted
                        and leaders.get(i) == real
                        and compatibility(profiles.get(real), profiles.get(i)) >= 4
                    ):
                        proposals.append((real, {i}, (a.end, b.start)))
                    continue
                if (
                    not hub
                    or b.origin != hub
                    or anchor.airports[hub] < 50
                    or not 0 < b.start - a.end <= 14 * _DAY
                    or {a.icao, b.icao}.isdisjoint(known)
                ):
                    continue
                # Include competitors and blocked addresses. Do not pick a
                # convenient subset of legs to manufacture a connected trip.
                trip = [
                    h
                    for h in options
                    if a.end <= h.starts[0] and h.flights[-1].end <= b.start
                ]
                if not 2 <= len(trip) <= 6 or any(len(h.flights) != 1 for h in trip):
                    continue
                group = {h.icao for h in trip}
                if not group <= eligible or group & accepted.keys():
                    continue
                flights = sorted((h.flights[0] for h in trip), key=lambda f: f.start)
                ratings = [
                    compatibility(profiles.get(real), profiles.get(i)) for i in group
                ]
                if not _complete_trip(
                    anchor, a, b, flights, heights, ratings, established
                ):
                    continue
                # Check that this aircraft dominates the short aliases
                # using this service at this airport on both sides of the trip.
                nearby = {
                    i
                    for i, h in service.items()
                    if i not in group
                    and hub in h.airports
                    and h.flights[-1].end >= a.end - 180 * _DAY
                    and h.starts[0] <= b.start + 180 * _DAY
                }
                local = nearby & known
                if (
                    (nearby - known) & accepted.keys()
                    or len(local & established) < 15
                    or 4 * len(local) < 3 * len(nearby)
                    or sum(service[i].flights[-1].end <= a.end for i in local) < 4
                    or sum(service[i].starts[0] >= b.start for i in local) < 4
                ):
                    continue
                proposals.append((real, group, (a.end, b.start)))

    uses = Counter(i for _, group, _ in proposals for i in group)
    slots = Counter((r, gap) for r, _, gap in proposals)
    return {
        i: real
        for real, group, gap in proposals
        if slots[real, gap] == 1
        and all(uses[k] == 1 and forbidden.get(k) != real for k in group)
        for i in group
    }
