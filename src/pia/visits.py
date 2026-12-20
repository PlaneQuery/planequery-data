"""Recognize repeated trips on which only the ferry legs use a new address."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from itertools import combinations, pairwise
from math import isfinite
from typing import NamedTuple

from pia.equipment import Profile
from pia.excursions import Heights
from pia.history import (
    Evidence,
    History,
    HistoryIndex,
    Leg,
    _designator,
    _distance,
    combined_history,
    compare,
)

_DAY = 86_400_000


class Visit(NamedTuple):
    evidence: Evidence
    outbound: Leg
    inbound: Leg
    ordinary: History


def remote_visit(alias: History, ordinary: History, e: Evidence) -> Visit | None:
    """Check all four changes in a home, away, home itinerary.

    The ordinary address must make several flights during the visit. Both
    changes away from home must account for a long jump in the unmodified
    ordinary history. Endpoints can be snapped to different nearby airports.
    """
    if (
        e.switches != 4
        or e.matches < 2
        or e.breaks < 2
        or e.shared_airports < 3
        or e.stale_timing
        or e.longest_hours > 45 * 24
        or not 24 <= alias.span_hours <= 30 * 24
        or alias.category not in {"A1", "A2", "A3"}
        or alias.category != ordinary.category
        or not ordinary.base
        or len(alias.specific) != 1
    ):
        return None
    first, last = alias.flights[0], alias.flights[-1]
    left = bisect_left(ordinary.starts, first.start)
    right = bisect_left(ordinary.starts, last.start)
    if not left or right == len(ordinary.starts) or right - left < 2:
        return None
    before, start = ordinary.flights[left - 1 : left + 1]
    end, after = ordinary.flights[right - 1 : right + 1]
    split = bisect_left(alias.starts, start.start)
    outbound, inbound = alias.flights[split - 1 : split + 1]
    if (
        before.destination != ordinary.base
        or after.origin != ordinary.base
        or end.end - start.start < _DAY
        or max(start.start - outbound.end, inbound.start - end.end) > 14 * _DAY
        or min(_distance(before, start), _distance(end, after)) < 450
        or max(
            _distance(before, first),
            _distance(outbound, start),
            _distance(end, inbound),
            _distance(last, after),
            _distance(last, first),
        )
        > 15
    ):
        return None
    # A scheduled service can return to the same city many times. The
    # entire intervening block must stay in the destination region.
    for f in ordinary.flights[left:right]:
        if (
            _distance(outbound, f) > 200
            or _distance(f, inbound) > 200
            or min(_distance(before, f), _distance(f, after)) < 350
        ):
            return None
    return Visit(e, outbound, inbound, ordinary)


def _approaching(arrival: Leg, departure: Leg, heights: Heights) -> bool:
    """The unobserved part should continue a long flight towards the next stop."""
    key = arrival.icao, arrival.start, arrival.end
    altitude = heights.get(key, (None, None))[1]
    if altitude is None or not 15_000 <= altitude <= 55_000:
        return False
    origin = arrival._replace(last_lat=arrival.first_lat, last_lon=arrival.first_lon)
    direct = _distance(origin, departure)
    covered = _distance(arrival, arrival)
    remaining = _distance(arrival, departure)
    return (
        isfinite(direct)
        and remaining <= min(750, covered)
        and covered + remaining <= 1.1 * direct
    )


def _longer_visit(alias: History, ordinary: History, heights: Heights) -> Visit | None:
    """Find a distant stop embedded in a longer history.

    This can only corroborate a return to an already established destination.
    Check *every* change. A large gap on arrival needs observations ending
    at cruise altitude, including for trips other than the one in question.
    """
    e = compare(alias, ordinary)
    if (
        not e
        or e.stale_timing
        or not e.same_base
        or not e.ladd
        or e.switches < 4
        or e.matches < 2
        or e.shared_airports < 3
        or len(alias.specific) != 1
        or alias.category not in {"A1", "A2", "A3"}
        or alias.category != ordinary.category
    ):
        return None
    flights = ordinary.flights
    left = bisect_left(ordinary.starts, alias.starts[0])
    if not left or alias.flights[-1].end > ordinary.starts[-1]:
        return None
    for arrival, departure in pairwise(
        sorted(alias.flights + flights, key=lambda f: f.start)
    ):
        if (arrival.icao == alias.icao) == (departure.icao == alias.icao):
            continue
        if _distance(arrival, departure) <= 100:
            continue
        if arrival.icao != alias.icao or not _approaching(arrival, departure, heights):
            return None

    for k, (outbound, inbound) in enumerate(pairwise(alias.flights)):
        left = bisect_left(ordinary.starts, outbound.start)
        right = bisect_left(ordinary.starts, inbound.start)
        if right - left < 3:
            continue
        before, start = flights[left - 1 : left + 1]
        end, after = flights[right - 1 : right + 1]
        if (
            end.end - start.start < 2 * _DAY
            or max(start.start - outbound.end, inbound.start - end.end) > 30 * _DAY
            or max(_distance(outbound, start), _distance(end, inbound)) > 50
            or min(_distance(before, start), _distance(end, after)) < 1500
            or _distance(before, after) > 100
            or any(
                max(_distance(outbound, f), _distance(f, inbound)) > 150
                for f in flights[left:right]
            )
        ):
            continue
        # Find the legs departing home and returning towards home.
        lo = bisect_left(alias.starts, before.end)
        hi = bisect_left(alias.starts, after.start)
        first, last = alias.flights[lo], alias.flights[hi - 1]
        if (
            lo < k
            and k + 2 < hi
            and _distance(before, first) <= 50
            and max(outbound.end - first.start, last.end - inbound.start) <= 7 * _DAY
            and max(first.start - before.end, after.start - last.end) <= 45 * _DAY
            and _distance(last, after) <= _distance(end, after) / 4
        ):
            return Visit(e, outbound, inbound, ordinary)
    return None


def _same_trip(v: Visit, peer: Visit, aliases: Mapping[str, History]) -> bool:
    """Require a second stop along a previous ferry route, far from both ends."""
    if (
        max(_distance(v.outbound, peer.inbound), _distance(peer.outbound, v.inbound))
        > 50
    ):
        return False
    a, b = aliases[v.evidence.pia], aliases[peer.evidence.pia]
    last = b.flights[-1]
    return any(
        _distance(f, g) <= 10
        and min(_distance(last, g), _distance(v.outbound, g)) >= 450
        for f in b.flights
        for g in a.flights
        if min(abs(g.start - v.outbound.end), abs(g.start - v.inbound.start))
        <= 7 * _DAY
    )


def _equipment(ids: list[str], profiles: Mapping[str, Profile]) -> bool:
    if any(i not in profiles for i in ids):
        return False
    rows = [profiles[i] for i in ids]
    settings = {(p.nic_baro, p.sda, p.nac_v, p.nav_modes, p.nav_qnh) for p in rows}
    if len(settings) != 1 or None in next(iter(settings)):
        return False
    speeds = [p.max_speed for p in rows]
    heights = [p.max_height for p in rows]
    return (
        all(isfinite(v) and v > 0 for v in speeds + heights)
        and max(speeds) <= 1.4 * min(speeds)
        and max(heights) - min(heights) <= 5000
    )


def _service(index: HistoryIndex, h: History) -> str | None:
    if len(h.specific) != 1:
        return None
    call = next(iter(h.specific))
    if (
        index.by_callsign[call] != {h.icao}
        or index.ordinary_by_callsign.get(call)
        or any(f.callsign != call for f in h.flights)
    ):
        return None
    return _designator(call)


def repeated_visits(
    index: HistoryIndex,
    visits: Sequence[Visit],
    occupied: set[str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    *,
    heights: Heights | None = None,
) -> Iterator[dict[str, tuple[Evidence, str]]]:
    """Require the same unique candidate at two well-separated destinations."""
    counts = Counter(v.evidence.pia for v in visits)
    groups = defaultdict(list)
    for v in visits:
        groups[v.evidence.real].append(v)
    additions = defaultdict(list)
    decisions = {}
    for real, group in groups.items():
        if (
            real in occupied
            or len(group) < 2
            or not all(v.evidence.ladd for v in group)
        ):
            continue
        ids = [v.evidence.pia for v in group]
        if any(
            i not in eligible or counts[i] != 1 or forbidden.get(i) == real for i in ids
        ):
            continue
        if not _equipment([real, *ids], profiles):
            continue
        aliases = sorted((index.aliases[i] for i in ids), key=lambda h: h.starts[0])
        if any(a.flights[-1].end > b.starts[0] for a, b in pairwise(aliases)):
            continue
        prefix = _service(index, aliases[0])
        if not prefix or any(_service(index, h) != prefix for h in aliases[1:]):
            continue
        if any(
            min(_distance(a.outbound, b.inbound), _distance(b.outbound, a.inbound))
            < 450
            for a, b in combinations(group, 2)
        ):
            continue
        decisions[real] = {
            v.evidence.pia: (v.evidence, min(i for i in ids if i != v.evidence.pia))
            for v in group
        }
        # Only complete visits can support a third trip. The other flights
        # put the aircraft at the correct location on either side of it.
        timeline = combined_history(group[0].ordinary, aliases)
        for i in sorted(eligible - counts.keys()):
            a = index.aliases[i]
            if (
                a.base != timeline.base
                or _service(index, a) != prefix
                or not _equipment([real, *ids, i], profiles)
                or any(
                    a.starts[0] < b.flights[-1].end and b.starts[0] < a.flights[-1].end
                    for b in aliases
                )
            ):
                continue
            if v := _longer_visit(a, timeline, heights or {}):
                for peer in group:
                    if _same_trip(v, peer, index.aliases):
                        additions[i].append((v.evidence, peer.evidence.pia))
                        break
    for i, proposals in additions.items():
        if len(proposals) == 1:
            e, source = proposals[0]
            if forbidden.get(i) != e.real:
                decisions[e.real][i] = e, source
    yield from decisions.values()
