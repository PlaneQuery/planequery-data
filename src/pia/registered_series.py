"""Check successive aliases when an ordinary address appears only on short trips."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from itertools import pairwise
from math import inf, isfinite
from pathlib import Path

from aircraft.registration import n_number_to_icao
from pia.altimetry import Altitudes
from pia.equipment import Profile, compatibility
from pia.excursions import Heights, truncated_connection
from pia.handoffs import repeated_taxi_positions
from pia.history import (
    Evidence,
    History,
    HistoryIndex,
    Leg,
    _designator,
    _distance,
    adjacent_contacts,
    combined_history,
    compare,
    compatible_histories,
)

_DAY = 86_400_000


def _visited(h: History, home: str, away: str, before: int) -> bool:
    """Both directions on a single earlier round trip."""
    return any(
        b.end <= before
        and a.origin == b.destination == home
        and a.destination == b.origin == away
        and b.end - a.start <= 10 * _DAY
        for a, b in pairwise(h.flights)
    )


def _round_trip(out: Leg, back: Leg, home: str) -> bool:
    return (
        out.origin == back.destination == home
        and bool(out.destination)
        and out.destination == back.origin != home
        and back.end - out.start <= 10 * _DAY
        and _distance(out, back) <= 3
    )


def _adjacent_trips(
    alias: History, timeline: History, direct: Mapping[str, str]
) -> tuple[Leg, Leg, Leg, Leg] | None:
    """Require a same-day registered trip followed by an overnight self-report.

    Only the two legs on either side of the gap qualify. Skipping an
    intervening flight can manufacture a match at a busy home airport.
    """
    out, back = alias.flights
    home, real = alias.base, timeline.icao
    k = bisect_left(timeline.starts, out.start)
    if k < 2 or k + 2 > len(timeline.flights):
        return None
    first, prior, after, last = timeline.flights[k - 2 : k + 2]
    if (
        direct.get(prior.icao) != real
        or first.icao != prior.icao
        or after.icao != last.icao
        or after.icao != real
        or not _round_trip(first, prior, home)
        or first.start // _DAY != prior.end // _DAY
        or not _round_trip(after, last, home)
        or after.end // _DAY >= last.start // _DAY
        or len({first.destination, out.destination, after.destination}) < 3
        or first.callsign != prior.callsign
        or _designator(prior.callsign) != _designator(out.callsign)
        or any(n_number_to_icao(f.callsign) != real for f in (after, last))
        or max(_distance(prior, out), _distance(back, after)) > 3
    ):
        return None
    return first, prior, after, last


def taxi_returns(
    index: HistoryIndex,
    ordinary: Mapping[str, History],
    direct: Mapping[str, str],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes,
    traces: Path,
) -> dict[str, tuple[Evidence, str]]:
    """Verify a short return between a registered alias and ordinary flights.

    The route must recur under both the ordinary address and a *different*
    registered alias. Check the immediate neighbors in the complete timeline
    and the corresponding surface reports. Reject competing explanations.
    """
    witnesses = defaultdict(list)
    for i, real in direct.items():
        if real in ordinary:
            witnesses[real].append(index.aliases[i])
    result = {}
    for i in eligible:
        a = index.aliases[i]
        home = a.base
        if not home or a.category not in {"A2", "A3"} or len(a.flights) != 2:
            continue
        out, back = a.flights
        name = out.callsign
        prefix = _designator(name)
        if (
            not prefix
            or name != back.callsign
            or name not in a.specific
            or index.by_callsign.get(name) != {i}
            or index.ordinary_by_callsign.get(name)
            or not _round_trip(out, back, home)
            or not 450 <= _distance(out, out) < inf
        ):
            continue
        for real, group in witnesses.items():
            root = ordinary[real]
            if (
                len(group) < 2
                or forbidden.get(i) == real
                or not root.ladd
                or root.base != home
                or root.category != a.category
                or len(root.flights) < 60
                or compatibility(profiles.get(i), profiles.get(real)) < 4
                or not _visited(root, home, out.destination, out.start)
            ):
                continue
            occupants = [
                index.aliases[j]
                for j, r in accepted.items()
                if r == real and j in index.aliases
            ]
            timeline = combined_history(root, occupants)
            e = compare(a, timeline, corroborated_switch=True)
            if (
                not e
                or e.stale_timing
                or e.matches != 2
                or e.switches != 2
                or e.longest_hours > 14 * 24
            ):
                continue
            trips = _adjacent_trips(a, timeline, direct)
            if trips is None:
                continue
            first, prior, after, last = trips
            if not altitudes.consistent_legs((prior, out, back, after)):
                continue
            predecessor = index.aliases[prior.icao]
            key = series_key(predecessor, profiles.get(prior.icao))
            if (
                not key
                or key[:3] != (home, a.category, prefix)
                or not any(
                    h.flights[-1].end <= predecessor.starts[0]
                    and series_key(h, profiles.get(h.icao)) == key
                    and _visited(h, home, out.destination, predecessor.starts[0])
                    for h in group
                )
            ):
                continue
            if repeated_taxi_positions(traces, first, (out, back), (after, last)):
                if i in result:
                    del result[i]
                    break
                result[i] = (e, prior.icao)
    return result


def series_key(h: History, p: Profile | None):
    if (
        not p
        or not h.valid
        or not h.category
        or not h.base
        or h.stale_timing
        or len(h.flights) < 6
        or len({s // _DAY for s in h.starts}) < 3
        or None in (p.nic_baro, p.sda, p.nac_v)
        or not all(isfinite(v) and v > 0 for v in (p.max_speed, p.max_height))
    ):
        return None
    votes = Counter(
        _designator(f.callsign) for f in h.flights if f.callsign in h.specific
    )
    for prefix, count in votes.items():
        if prefix and count >= 0.8 * len(h.flights):
            return (
                h.base,
                h.category,
                prefix,
                p.nic_baro,
                p.sda,
                p.nac_v,
                p.nav_modes,
                p.nav_qnh,
            )
    return None


def _verify(
    ordinary: History, group: list[History], profiles: Mapping[str, Profile]
) -> dict[str, Evidence]:
    """Check the complete timeline and then each member against the rest."""
    if not ordinary.valid or ordinary.stale_timing:
        return {}
    group.sort(key=lambda h: h.starts[0])
    if any(a.flights[-1].end > b.starts[0] for a, b in pairwise(group)):
        return {}
    if (
        ordinary.starts[0] < group[0].starts[0]
        or ordinary.flights[-1].end > group[-1].flights[-1].end
        or any(not compatible_histories(h, ordinary) for h in group)
    ):
        return {}
    speeds = [profiles[h.icao].max_speed for h in group]
    heights = [profiles[h.icao].max_height for h in group]
    if max(speeds) > 1.2 * min(speeds) or max(heights) - min(heights) > 3000:
        return {}
    timeline = combined_history(ordinary, group)
    if not timeline.valid:
        return {}
    # At least two different aliases must connect to the ordinary address
    # away from home. Also require an independent alias-to-alias change away.
    away = []
    contacts = set()
    between = False
    for a, b in pairwise(timeline.flights):
        if a.icao == b.icao:
            continue
        if (
            not a.destination
            or a.destination != b.origin
            or b.start - a.end > 45 * _DAY
        ):
            return {}
        if a.destination == group[0].base:
            continue
        away.append(a.destination)
        if ordinary.icao == a.icao:
            contacts.add(b.icao)
        elif ordinary.icao == b.icao:
            contacts.add(a.icao)
        else:
            between = True
    if not between or len(contacts) < 2 or len(away) < 4 or len(set(away)) < 2:
        return {}
    evidence = {}
    for h in group:
        rest = combined_history(ordinary, [other for other in group if other is not h])
        e = compare(h, rest, corroborated_switch=True)
        if (
            not e
            or e.stale_timing
            or e.matches != e.switches
            or e.shared_airports < (6 if e.switches == 1 else 5)
            or e.shared_routes < 2
            or e.speed_difference > 0.2
            or e.footprint < (0.25 if e.away_switch_airports else 1 / 3)
        ):
            return {}
        evidence[h.icao] = e
    return evidence


def _relocation(
    index: HistoryIndex,
    ordinary: History,
    series: list[History],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes,
) -> Evidence | None:
    """Check a unique final block based at the preceding away stop.

    The two previous aliases must independently be in the verified series.
    The new block contributes nothing to that verification.
    """
    first, last = series[-2:]
    stop = last.flights[-1]
    call = stop.callsign
    if (
        not stop.destination
        or stop.destination == last.base
        or call not in first.specific & last.specific
        or first.flights[-1].callsign != call
        or index.ordinary_by_callsign.get(call)
        or any(
            len({f.start // _DAY for f in h.flights if f.callsign == call}) < 3
            for h in (first, last)
        )
    ):
        return None
    extra = index.by_callsign[call] - {first.icao, last.icao}
    if len(extra) != 1:
        return None
    h = index.aliases.get(next(iter(extra)))
    if not h or h.base != stop.destination or h.flights[0].origin != h.base:
        return None
    key = series_key(h, profiles.get(h.icao))
    previous = series_key(last, profiles.get(last.icao))
    if (
        not key
        or not previous
        or key[1:] != previous[1:]
        or h.category not in {"A2", "A3"}
        or not 0 <= h.starts[0] - stop.end <= 45 * _DAY
        or _distance(stop, h.flights[0]) > 5
        or any(f.callsign != call for f in h.flights)
        or h.specific != {call}
        or min(compatibility(profiles[h.icao], profiles[s.icao]) for s in (first, last))
        < 4
        or not altitudes.confirms_relocation(first, last, h)
    ):
        return None
    e = compare(h, combined_history(ordinary, series))
    if (
        e
        and e.matches == e.switches == 1
        and e.shared_airports >= 3
        and e.speed_difference <= 0.1
    ):
        return e
    return None


def registered_series(
    index: HistoryIndex,
    ordinary: Mapping[str, History],
    registered: Mapping[str, str],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes | None,
) -> Iterator[dict[str, tuple[Evidence, str]]]:
    """A direct registration must identify the series without relying on a peer.

    Use the entire group with the same home, callsign prefix and equipment.
    Never search for a conveniently compatible subset of a busy fleet.
    """
    groups = defaultdict(dict)
    occupants = defaultdict(set)
    for i, h in index.aliases.items():
        if key := series_key(h, profiles.get(i)):
            groups[key][i] = h
        if i in accepted:
            occupants[accepted[i]].add(i)
    for group in groups.values():
        if len(group) < 4 or not group.keys() & eligible:
            continue
        sources = group.keys() & registered.keys()
        if not sources or group.keys() - eligible - sources:
            continue
        witness = min(sources)
        real = registered[witness]
        if (
            real not in ordinary
            or occupants[real] != sources
            or any(registered[i] != real for i in sources)
            or any(forbidden.get(i) == real for i in group)
        ):
            continue
        series = list(group.values())
        checks = _verify(ordinary[real], series, profiles)
        if not checks:
            continue
        if altitudes:
            extra = _relocation(index, ordinary[real], series, profiles, altitudes)
            if extra and extra.pia in eligible and forbidden.get(extra.pia) != real:
                checks[extra.pia] = extra
        yield {i: (checks[i], witness) for i in checks.keys() & eligible}


def _continuation(
    h: History,
    timeline: History,
    peers: Mapping[str, History],
    profiles: Mapping[str, Profile],
) -> tuple[Evidence, str] | None:
    """Check both the complete schedule and the aliases next to the change."""
    key = series_key(h, profiles.get(h.icao))
    if not key or len(h.flights) < 10:
        return None
    e = compare(h, timeline, corroborated_switch=True)
    if (
        not e
        or e.stale_timing
        or e.switches != e.matches
        or e.longest_hours > 14 * 24
        or e.speed_difference > 0.2
        or e.shared_routes < 2
        or e.shared_airports < 3
        or e.footprint < 0.4
    ):
        return None
    contacts = adjacent_contacts(h, timeline)
    adjacent = sorted(contacts.keys() & peers.keys())
    for i in adjacent:
        other = series_key(peers[i], profiles.get(i))
        # Compare the designator, category and five equipment fields.
        # The base can change when the histories cover different periods.
        if not other or key[1:] != other[1:]:
            return None
        if compatibility(profiles[h.icao], profiles[i]) < 2:
            return None
    for i in adjacent:
        peer = peers[i]
        shared = h.routes.keys() & peer.routes.keys()
        away = contacts[i] - {h.base, peer.base, timeline.base}
        if away and len(shared) >= 3:
            return e, i
        # A meeting at home is common. Require a recurring callsign
        # across the change as well as a second neighboring alias or
        # extensive agreement on routes and recurring flight numbers.
        if not e.same_base or peer.base != h.base:
            continue
        repeated = sum(
            min(len(days), len(peer.callsign_days.get(call, ()))) >= 3
            for call, days in h.callsign_days.items()
        )
        if repeated and len(adjacent) >= 2:
            return e, i
        if repeated >= 2 and len(shared) >= 12:
            return e, i
    return None


def continuations(
    aliases: Mapping[str, History],
    ordinary: Mapping[str, History],
    established: Mapping[str, str],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
) -> dict[str, tuple[Evidence, str]]:
    """A new alias must fit exactly one established schedule.

    Compare against the full set of eligible peers in that schedule.
    Include other occupants in conflict checks without letting them
    contribute positive evidence.
    """
    occupants = defaultdict(list)
    groups = defaultdict(dict)
    for i, real in accepted.items():
        if i in aliases:
            occupants[real].append(aliases[i])
            if established.get(i) == real and real in ordinary:
                groups[real][i] = aliases[i]
    candidates = defaultdict(list)
    for real, peers in groups.items():
        timeline = combined_history(ordinary[real], list(peers.values()))
        if not timeline.valid:
            continue
        for i in eligible:
            h = aliases[i]
            if (
                real == forbidden.get(i)
                or len(h.routes.keys() & timeline.routes.keys()) < 2
                or compatibility(profiles.get(i), profiles.get(real)) < 0
                or not compatible_histories(h, ordinary[real])
                or not all(compatible_histories(h, u) for u in occupants[real])
            ):
                continue
            if match := _continuation(h, timeline, peers, profiles):
                candidates[i].append(match)
    return {i: rows[0] for i, rows in candidates.items() if len(rows) == 1}


def truncated_continuations(
    aliases: Mapping[str, History],
    ordinary: Mapping[str, History],
    established: Mapping[str, str],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    heights: Heights,
    altitudes: Altitudes,
) -> dict[str, tuple[Evidence, str]]:
    """Join a series with a verified stop and two incomplete tracks at its end.

    The incomplete tracks only explain an airport mismatch. Require an
    independent predecessor, a close handover away from home, matching
    cruise offsets on all three addresses and agreement on recurring routes.
    """
    candidates = defaultdict(list)
    occupants = defaultdict(list)
    for i, real in accepted.items():
        if i in aliases:
            occupants[real].append(aliases[i])
            if established.get(i) == real and real in ordinary:
                h = aliases[i]
                if key := series_key(h, profiles.get(i)):
                    candidates[key].append(h)

    result = {}
    for i in eligible:
        h = aliases[i]
        key = series_key(h, profiles.get(i))
        if (
            not key
            or h.category not in {"A2", "A3"}
            or len(h.flights) < 15
            or key[2] not in h.changing_designators
            or not h.speeds
            or h.speeds[0] < 600
        ):
            continue
        options = []
        first, last = h.flights[0], h.flights[-1]
        for peer in candidates[key]:
            source = peer.icao
            real = established[source]
            root = ordinary[real]
            before = peer.flights[-1]
            if (
                len(peer.flights) < 30
                or key[2] not in peer.changing_designators
                or not peer.speeds
                or peer.speeds[0] < 600
                or abs(peer.speeds[0] - h.speeds[0])
                > 0.025 * min(peer.speeds[0], h.speeds[0])
                or abs(peer.speeds[1] - h.speeds[1]) > 100
                or not first.origin
                or first.origin in (h.base, root.base)
                or before.destination != first.origin
                or not 0 <= first.start - before.end <= 14 * _DAY
                or _distance(before, first) > 0.5
                or compatibility(profiles[i], profiles[source]) < 4
                or compatibility(profiles[i], profiles.get(real)) < 4
                or not compatible_histories(h, root)
                or not all(compatible_histories(h, a) for a in occupants[real])
            ):
                continue
            pair = compare(h, peer, corroborated_switch=True)
            if (
                not pair
                or pair.shared_routes < 5
                or pair.shared_airports < 6
                or pair.footprint < 0.4
                or not altitudes.confirms_series(h, peer, real)
            ):
                continue
            # No other address may intervene at either boundary or inside
            # the new series. Only the ordinary address may resume it.
            schedule = combined_history(root, occupants[real])
            pos = bisect_left(schedule.starts, first.start)
            if not schedule.valid or not 0 < pos < len(schedule.flights):
                continue
            prior, after = schedule.flights[pos - 1 : pos + 1]
            if (
                prior != before
                or after.icao != real
                or after.start - last.end > 7 * _DAY
                or not truncated_connection(last, after, heights)
            ):
                continue
            e = compare(h, combined_history(root, [peer]), corroborated_switch=True)
            if (
                e
                and not e.stale_timing
                and e.matches == e.breaks == 1
                and e.switches == 2
            ):
                options.append((e, source))
        if len(options) == 1 and options[0][0].real != forbidden.get(i):
            result[i] = options[0]
    return result


def _alternating(e: Evidence) -> bool:
    return (
        not e.stale_timing
        and e.switches >= 4
        and e.matches == e.switches
        and e.shared_routes >= 3
        and e.shared_airports >= 4
        and e.speed_difference <= 0.15
    )


def repeated_switches(
    aliases: Mapping[str, History],
    evidence: Mapping[str, list[Evidence]],
    established: Mapping[str, str],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    *,
    altitudes: Altitudes | None = None,
) -> dict[str, tuple[Evidence, str]]:
    """Check two successive aliases with repeated *ordinary* flights between trips.

    An isolated airport match can score highly at the end of a long gap.
    Resolve a close competition only if exactly one aircraft independently
    reproduces a changing series of flight numbers in two time periods.
    """
    support = defaultdict(list)
    occupied = defaultdict(list)
    for i, real in accepted.items():
        if i in aliases:
            occupied[real].append(aliases[i])
            if established.get(i) == real and any(
                e.real == real and _alternating(e) for e in evidence.get(i, ())
            ):
                support[real].append(i)

    result = {}
    for i in eligible:
        options = [e for e in evidence.get(i, ()) if _alternating(e)]
        if len(options) != 1:
            continue
        e = options[0]
        real, h = e.real, aliases[i]
        key = series_key(h, profiles.get(i))
        if (
            real == forbidden.get(i)
            or not key
            or key[2] not in h.changing_designators
            or e.longest_hours > 45 * 24
            or e.footprint < 0.25
            or compatibility(profiles.get(i), profiles.get(real)) < 3
            or not all(compatible_histories(h, b) for b in occupied[real])
        ):
            continue
        for j in sorted(support[real]):
            other = aliases[j]
            if (
                series_key(other, profiles.get(j)) != key
                or key[2] not in other.changing_designators
                or len(h.routes.keys() & other.routes.keys()) < 3
                or compatibility(profiles[i], profiles[j]) < 3
            ):
                continue
            # Frequent alternation at a shared base is common among
            # training and charter fleets, even when every boundary fits.
            if not e.away_switch_airports and (
                altitudes is None or not altitudes.confirms_series(h, other, real)
            ):
                continue
            pair = compare(h, other, corroborated_switch=True)
            if (
                pair
                and pair.switches == pair.matches == 1
                and pair.shortest_hours <= 90 * 24
                and pair.footprint >= 0.5
                and pair.speed_difference <= 0.15
            ):
                result[i] = e, j
                break
    return result
