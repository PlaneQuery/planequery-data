"""Confirm repeated long routes and the trips between address changes."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator, Mapping
from itertools import pairwise

from pia.altimetry import Altitudes
from pia.equipment import Profile, compatibility
from pia.history import (
    MAX_ROUTE_USERS,
    Evidence,
    History,
    HistoryIndex,
    _designator,
    _distance,
    combined_history,
    compare,
    compatible_histories,
)
from pia.registered_series import series_key

_DAY = 86_400_000
_RECENT_DAYS = 540


def _route_days(h: History, route: tuple[str, str]) -> int:
    return len(
        {
            f.start // _DAY
            for f in h.flights
            if f.origin in route
            and f.destination in route
            and f.origin != f.destination
            and 2000 <= _distance(f, f) < 10_000
        }
    )


def _return_from_gap(h: History, root: History, route: tuple[str, str]):
    """Look for a sustained block ending at a precise stop away from home.

    A registration can move between aircraft. Keep the complete history
    for occupancy, but compare the routes and speeds of recent flights.
    """
    first, last = h.flights[0], h.flights[-1]
    radius = _RECENT_DAYS * _DAY
    left = bisect_left(root.starts, first.start - radius)
    right = bisect_left(root.starts, last.end + radius)
    k = bisect_left(root.starts, first.start)
    if not left < k < right:
        return
    landing, departure = root.flights[k - 1 : k + 1]
    if (
        landing.end > first.start
        or departure.origin != last.destination
        or not 0 <= departure.start - last.end <= 2 * _DAY
        or _distance(last, departure) > 0.5
    ):
        return
    recent = History(root.flights[left:right])
    if (
        recent.routes[route] < 5
        or not recent.speeds
        or recent.speeds[0] < 500
        or len(recent.flights) < 20
    ):
        return
    e = compare(h, recent)
    if (
        e
        and e.same_base
        and e.shared_routes >= 3
        and e.footprint >= 0.5
        and e.route_footprint >= 0.2
        and e.speed_difference <= 0.05
        and not e.stale_timing
    ):
        return e, landing.end


def repeated_routes(
    aliases: Mapping[str, History],
    ordinary: Mapping[str, History],
    direct: Mapping[str, str],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes,
) -> dict[str, tuple[Evidence, str]]:
    """Require a repeated long route under three independently observed codes.

    The earlier alias carries a direct registration. Its trips and the
    ordinary flights must account for the same route as the new block.
    Do not infer identity from the popularity of a city pair.
    """
    occupants = defaultdict(list)
    for i, real in accepted.items():
        if i in aliases:
            occupants[real].append(aliases[i])
    result = {}
    for i in eligible:
        h = aliases[i]
        last = h.flights[-1].destination
        key = series_key(h, profiles.get(i))
        if (
            not key
            or h.category not in {"A2", "A3"}
            or len(h.flights) < 20
            or h.span_hours < 30 * 24
            or not h.speeds
            or h.speeds[0] < 500
            or not last
            or h.base == last
        ):
            continue
        route = tuple(sorted((h.base, last)))
        if _route_days(h, route) < 5:
            continue
        candidates = {}
        for source, real in sorted(direct.items()):
            peer = aliases[source]
            if (
                real not in ordinary
                or peer.routes[route] < 2
                or peer.flights[-1].end > h.starts[0]
                or not any(_designator(c) == key[2] for c in peer.specific)
                or compatibility(profiles[i], profiles.get(source)) < 3
                or compatibility(profiles[i], profiles.get(real)) < 3
            ):
                continue
            gap = _return_from_gap(h, ordinary[real], route)
            if not gap or peer.starts[0] < gap[1]:
                continue
            timeline = combined_history(ordinary[real], occupants[real])
            if not compatible_histories(h, timeline):
                continue
            previous = timeline.flights[bisect_left(timeline.starts, h.starts[0]) - 1]
            if (
                previous.destination != h.flights[0].origin
                and h.starts[0] - previous.end < 60 * _DAY
            ):
                continue
            if altitudes.supports_return(h, real, _RECENT_DAYS):
                candidates[real] = gap[0], source
        if len(candidates) == 1 and forbidden.get(i) not in candidates:
            result[i] = next(iter(candidates.values()))
    return result


def _side_trips(
    h: History, route: tuple[str, str], index: HistoryIndex, *, prior: bool = False
) -> set[tuple[str, str, str]]:
    """Find trips from the recurring route via the same intermediate stop.

    The flight number can change. Require an actual return via the same
    airport, including a leg used by very few other aircraft. The earlier
    witness must have flown that leg in both directions.
    """
    trips = set()
    for k, first in enumerate(h.flights):
        start, stop = first.origin, first.destination
        if start not in route or not stop or stop in route:
            continue
        arrivals, departures = set(), set()
        for f in h.flights[k + 1 :]:
            if f.start - first.end > 14 * _DAY:
                break
            if f.destination == start:
                if f.origin == stop:
                    visits = arrivals & departures if prior else arrivals | departures
                    trips.update((start, stop, site) for site in visits)
                break
            if (
                stop not in (f.origin, f.destination)
                or not f.origin
                or not f.destination
                or f.origin in route
                or f.destination in route
                or f.origin == f.destination
                or not 500 <= _distance(f, f) < 10_000
                or index.route_users[tuple(sorted((f.origin, f.destination)))]
                > MAX_ROUTE_USERS
            ):
                continue
            if f.origin == stop:
                departures.add(f.destination)
            else:
                arrivals.add(f.origin)
    return trips


def _connects(left: History, right: History, route: tuple[str, str]) -> bool:
    a, b = left.flights[-1], right.flights[0]
    return (
        a.destination == b.origin
        and b.origin in route
        and 0 <= b.start - a.end <= 45 * _DAY
        and _distance(a, b) <= 1
    )


def route_series(
    index: HistoryIndex,
    ordinary: Mapping[str, History],
    returns: Mapping[str, str],
    routes: Mapping[str, tuple[Evidence, str]],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes,
) -> Iterator[dict[str, tuple[Evidence, str]]]:
    """Check the entire gap between a registration and a measured return.

    A separate, earlier alias must independently return to the ordinary
    address and establish an unusual side trip. The registered alias and
    the final return determine the interval before inspecting the middle.
    """
    aliases = index.aliases
    for end, (proof, source) in routes.items():
        first, last = aliases[source], aliases[end]
        real = proof.real
        if real == forbidden.get(end) or accepted.get(source) != real:
            continue
        start, finish = first.flights[-1].end, last.starts[0]
        key = series_key(last, profiles.get(end))
        if not key or not 0 < finish - start <= 365 * _DAY:
            continue
        route = tuple(sorted((last.base, last.flights[-1].destination)))
        middle = sorted(
            (
                h
                for h in aliases.values()
                if start <= h.starts[0] < finish
                and h.category == last.category
                and h.routes[route] >= 5
                and _route_days(h, route) >= 5
            ),
            key=lambda h: h.starts[0],
        )
        if not middle or not all(
            _connects(a, b, route) for a, b in pairwise([first, *middle, last])
        ):
            continue
        occupants = [
            aliases[i] for i, j in accepted.items() if i in aliases and j == real
        ]
        anchor = combined_history(ordinary[real], occupants)
        if not anchor.valid or any(start <= t < finish for t in anchor.starts):
            continue
        group = {end: (proof, source)}
        trips = set()
        for h in middle:
            i = h.icao
            family = series_key(h, profiles.get(i))
            if (
                i not in eligible
                or real == forbidden.get(i)
                or not family
                or family[1:] != key[1:]
                or len(h.flights) < 10
                or h.span_hours < 30 * 24
                or _route_days(h, route) * 5 < len(h.flights)
                or compatibility(profiles[i], profiles[end]) < 3
                or compatibility(profiles[i], profiles.get(real)) < 3
            ):
                break
            others = [u for u in middle if u is not h]
            timeline = combined_history(anchor, [*others, last])
            e = compare(h, timeline)
            if (
                not e
                or e.stale_timing
                or e.implausible_switch
                or e.matches != 2
                or e.switches != 2
                or e.footprint < 0.4
                or e.route_footprint < 0.2
                or e.speed_difference > 0.1
            ):
                break
            trips.update(_side_trips(h, route, index))
            group[i] = e, source
        else:
            for i, target in returns.items():
                if target != real or accepted.get(i) != real:
                    continue
                prior = aliases[i]
                family = series_key(prior, profiles.get(i))
                if (
                    family
                    and family[1:] == key[1:]
                    and prior.flights[-1].end <= first.starts[0]
                    and prior.routes[route] >= 2
                    and trips & _side_trips(prior, route, index, prior=True)
                    and altitudes.confirms_route_series(prior, middle, last)
                ):
                    yield group
                    break
