"""Check long sequences of addresses that repeatedly use the same flight IDs."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Mapping
from itertools import pairwise, permutations

from aircraft.registration import n_number_to_icao
from pia.altimetry import Altitudes, distinct_changes
from pia.anchors import Witnesses
from pia.equipment import Profile, compatibility
from pia.history import (
    MAX_ROUTE_USERS,
    Evidence,
    History,
    HistoryIndex,
    Leg,
    _designator,
    _distance,
    combined_history,
    compare,
    compatible_histories,
)
from pia.registered_series import series_key

_DAY = 86_400_000


def _consecutive_numbers(index: HistoryIndex, pair: tuple[History, History]):
    """Two exclusive, consecutive numbers establish a group, never its order."""
    calls = []
    for h in pair:
        if len(h.specific) != 1:
            return None
        call = next(iter(h.specific))
        prefix = _designator(call)
        if (
            not prefix
            or not call[len(prefix) :].isdecimal()
            or index.by_callsign[call] != {h.icao}
            or index.ordinary_by_callsign.get(call)
            or sum(f.callsign == call for f in h.flights) < 0.75 * len(h.flights)
        ):
            return None
        calls.append((prefix, int(call[len(prefix) :])))
    (left, a), (right, b) = calls
    return left if left == right and abs(a - b) == 1 else None


def _paired_gaps(
    index: HistoryIndex,
    ordinary: Mapping[str, History],
    evidence: Mapping[str, list[Evidence]],
    direct: Mapping[str, str],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes,
    lower: Altitudes | None,
):
    """Two simultaneous changes repeated later with independent registrations.

    A common base and a synchronized timetable are insufficient to choose
    between the jets. Require both permutations to fit the flights and only
    one to fit the measurements at the actual changes.
    """
    groups = defaultdict(list)
    witnesses = defaultdict(list)
    for i, real in accepted.items():
        witnesses[real].append(i)
    for i, h in index.aliases.items():
        if h.base and h.category in {"A2", "A3"}:
            groups[h.base, h.category].append(h)
    for group in groups.values():
        if len(group) != 2 or any(h.icao not in eligible for h in group):
            continue
        a, b = group
        prefix = _consecutive_numbers(index, (a, b))
        if (
            not prefix
            or min(a.span_hours, b.span_hours) < 90 * 24
            or abs(a.starts[0] - b.starts[0]) > 2 * _DAY
            or abs(a.flights[-1].end - b.flights[-1].end) > 2 * _DAY
        ):
            continue
        options = {
            h.icao: {
                e.real: e
                for e in evidence.get(h.icao, ())
                if e.same_base
                and e.matches == e.switches == 2
                and e.longest_hours <= 45 * 24
                and not e.stale_timing
            }
            for h in group
        }
        roots = options[a.icao].keys()
        if len(roots) != 2 or roots != options[b.icao].keys():
            continue
        if any(r not in ordinary or len(witnesses[r]) != 1 for r in roots):
            continue
        peers = {r: witnesses[r][0] for r in roots}
        if any(direct.get(i) != r or i not in index.aliases for r, i in peers.items()):
            continue
        r, s = sorted(roots)
        first, second = index.aliases[peers[r]], index.aliases[peers[s]]
        if (
            _consecutive_numbers(index, (first, second)) != prefix
            or min(first.starts[0], second.starts[0])
            <= max(ordinary[r].flights[-1].end, ordinary[s].flights[-1].end)
            or abs(first.starts[0] - second.starts[0]) > 2 * _DAY
            or not any(
                e.shared_routes
                for by_real in options.values()
                for e in by_real.values()
            )
        ):
            continue
        # Both aircraft disappear from the base together and return
        # together. Check the whole gap, including any intervening legs.
        start = min(a.starts[0], b.starts[0])
        stops = {}
        for real in roots:
            h = ordinary[real]
            k = bisect_left(h.starts, start)
            if not 0 < k < len(h.flights):
                break
            before, after = h.flights[k - 1 : k + 1]
            if (
                before.destination != a.base
                or after.origin != a.base
                or before.end > start
                or after.start < max(a.flights[-1].end, b.flights[-1].end)
            ):
                break
            stops[real] = before.end, after.start
        if (
            len(stops) != 2
            or max(abs(u - v) for u, v in zip(stops[r], stops[s])) > 2 * _DAY
        ):
            continue
        settings = []
        for code in (a.icao, b.icao, r, s, *peers.values()):
            p = profiles.get(code)
            if not p or None in (p.nic_baro, p.nac_v, p.sda):
                break
            settings.append((p.nic_baro, p.nac_v, p.sda, p.nav_modes, p.nav_qnh))
        if len(settings) != 6 or len(set(settings)) != 1:
            continue
        solutions = []
        for x, y in permutations(roots):
            left = altitudes.change_offsets(a, x, stops[x][0] // _DAY, lower)
            right = altitudes.change_offsets(b, y, stops[y][0] // _DAY, lower)
            if left and right and distinct_changes(left, right):
                solutions.append((x, y))
        if len(solutions) == 1:
            x, y = solutions[0]
            if forbidden.get(a.icao) != x and forbidden.get(b.icao) != y:
                yield {
                    a.icao: (options[a.icao][x], peers[x]),
                    b.icao: (options[b.icao][y], peers[y]),
                }


def _paired_trips(
    alias: History, earlier: History, ordinary: History
) -> Evidence | None:
    """Both users must independently switch to and from the ordinary address."""
    if not (
        ordinary.starts[0] < earlier.starts[0]
        and earlier.flights[-1].end <= alias.starts[0]
        and alias.flights[-1].end < ordinary.flights[-1].end
        and earlier.routes.keys() & alias.routes.keys()
    ):
        return None
    prior = compare(earlier, ordinary)
    current = compare(alias, ordinary)
    if not prior or not current or prior.stale_timing or current.stale_timing:
        return None
    if not (
        prior.matches == prior.switches >= 4
        and prior.shared_routes >= 3
        and current.matches >= 3
        and current.switches - current.matches <= 1
        and current.shared_routes >= 2
        and current.shortest_hours <= 24
        and current.longest_hours <= 14 * 24
        and min(prior.footprint, current.footprint) >= 0.25
    ):
        return None
    # Aircraft from one fleet often take turns using a home airport.
    # A stop away from the ordinary base must actually join the two tracks.
    legs = sorted(ordinary.flights + alias.flights, key=lambda f: f.start)
    if ordinary.base and any(
        a.icao != b.icao
        and a.destination
        and a.destination == b.origin != ordinary.base
        for a, b in pairwise(legs)
    ):
        return current
    return None


def _through_call(
    index: HistoryIndex,
    root: History,
    peer: History,
    alias: History,
    sources: Witnesses,
    accepted: Mapping[str, str],
    profiles: Mapping[str, Profile],
) -> Evidence | None:
    """A flight number survives one address change between two ordinary trips.

    Check the handover itself and a different, established alias that shares
    another number from the same service with the ordinary aircraft.
    """
    before, first, last = peer.flights[-1], alias.flights[0], alias.flights[-1]
    call = before.callsign
    prefix = _designator(call)
    if (
        not prefix
        or root.category != "A1"
        or not root.base
        or any(
            h.category != root.category or h.base != root.base for h in (peer, alias)
        )
        or first.callsign != call
        or before.destination != root.base
        or not 0 <= first.start - before.end <= 10 * _DAY
        or _distance(before, first) > 5
        or len(alias.callsign_days) < 3
        or any(_designator(f.callsign) != prefix for f in alias.flights)
        or sum(_designator(c) == prefix for c in root.callsign_days) < 4
        or any(
            compatibility(profiles.get(alias.icao), profiles.get(h.icao)) < 4
            for h in (peer, root)
        )
    ):
        return None
    if not any(
        i != peer.icao
        and real == root.icao
        and any(
            _designator(c) == prefix and index.ordinary_by_callsign[c] == {real}
            for c in root.callsign_days.keys() & index.aliases[i].callsign_days.keys()
        )
        for i, real in sources.neighbors.items()
    ):
        return None
    # Other accepted occupants can interrupt either boundary.
    occupied = [
        index.aliases[i]
        for i, j in accepted.items()
        if j == root.icao and i in index.aliases
    ]
    schedule = combined_history(root, occupied)
    k = bisect_left(schedule.starts, first.start)
    if not schedule.valid or not 0 < k < len(schedule.flights):
        return None
    prior, after = schedule.flights[k - 1 : k + 1]
    if (
        prior != before
        or after.icao != root.icao
        or not 0 <= after.start - last.end <= 45 * _DAY
        or _distance(last, after) > 5
    ):
        return None
    prior_match = compare(peer, root)
    if not prior_match or not prior_match.away_switch_airports:
        return None
    e = compare(alias, combined_history(root, [peer]), corroborated_switch=True)
    if e and e.matches == e.switches == 2 and not e.stale_timing:
        return e
    return None


def _paired_calls(
    index: HistoryIndex,
    ordinary: Mapping[str, History],
    sources: Witnesses,
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
):
    """Check exclusive flight IDs shared by an established alias and one successor."""
    for call, users in index.by_callsign.items():
        if (
            len(users) != 2
            or not users & eligible
            or not users <= index.aliases.keys()
            or index.ordinary_by_callsign.get(call)
        ):
            continue
        first, last = sorted(
            (index.aliases[i] for i in users), key=lambda h: h.starts[0]
        )
        i, peer = last.icao, first.icao
        real = sources.direct.get(peer) or sources.returns.get(peer)
        if (
            i not in eligible
            or real not in ordinary
            or real == forbidden.get(i)
            or compatibility(profiles.get(i), profiles.get(real)) < 3
            or compatibility(profiles.get(i), profiles.get(peer)) <= 0
        ):
            continue
        if peer in sources.returns:
            if first.flights[-1].callsign == call and (
                e := _through_call(
                    index, ordinary[real], first, last, sources, accepted, profiles
                )
            ):
                yield {i: (e, peer)}
            continue
        if any(
            h.specific != {call}
            or len({f.start // _DAY for f in h.flights if f.callsign == call}) < 3
            for h in (first, last)
        ):
            continue
        if e := _paired_trips(last, first, ordinary[real]):
            yield {i: (e, peer)}


def _round_trip(out: Leg, back: Leg, home: str) -> bool:
    return bool(
        out.origin == back.destination == home
        and out.destination
        and out.destination == back.origin != home
        and out.callsign == back.callsign
        and back.end - out.start <= _DAY
    )


def _numbered_returns(
    index: HistoryIndex,
    ordinary: Mapping[str, History],
    sources: Witnesses,
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
):
    """Follow a series of round trips with a new flight ID on each trip.

    The service prefix alone is common to unrelated aircraft. Require the
    *previous* number on a separately established alias, on the last trip
    before the gap and on a rare route flown again during the gap.
    """
    for i in eligible:
        a = index.aliases[i]
        home = a.base
        trips = len(a.flights) // 2
        if (
            a.category != "A1"
            or not home
            or trips < 2
            or len(a.flights) != 2 * trips
            or len(a.routes) != trips
            or len(a.callsign_days) != trips
            or not a.valid
            or not 2 * 24 <= a.span_hours <= 120 * 24
            or not all(
                _round_trip(out, back, home)
                for out, back in zip(a.flights[::2], a.flights[1::2])
            )
        ):
            continue
        first, last = a.flights[0], a.flights[-1]
        service = _designator(first.callsign)
        if not service or any(
            _designator(c) != service
            or index.by_callsign[c] != {i}
            or index.ordinary_by_callsign.get(c)
            for c in a.callsign_days
        ):
            continue
        for peer, real in sources.histories.items():
            b = ordinary.get(real)
            if (
                not b
                or real == forbidden.get(i)
                or not b.ladd
                or b.base != home
                or b.category != a.category
                or len(b.flights) < 30
                or sum(_designator(c) == service for c in b.callsign_days) < 5
                or sum(b.routes[r] for r in a.routes) > 4
                or min(
                    compatibility(profiles.get(i), profiles.get(j))
                    for j in (real, peer)
                )
                < 4
            ):
                continue
            k = bisect_left(b.starts, first.start)
            if not 2 <= k < len(b.flights):
                continue
            out, back, after = b.flights[k - 2 : k + 1]
            call = back.callsign
            prior = index.aliases[peer]
            if (
                _designator(call) != service
                or not _round_trip(out, back, home)
                or prior.flights[-1].end > out.start
                or call not in prior.callsign_days
                or index.by_callsign[call] != {peer}
                or index.ordinary_by_callsign[call] != {real}
                or not 0 <= first.start - back.end <= 14 * _DAY
                or not 0 <= after.start - last.end <= 180 * _DAY
                or _distance(back, first) > 5
                or _distance(last, after) > 1
                or n_number_to_icao(after.callsign) != real
                or not any(
                    f.callsign == call
                    and f.origin
                    and f.destination
                    and tuple(sorted((f.origin, f.destination))) in a.routes
                    for f in b.flights[:k]
                )
            ):
                continue
            # No established address may occupy the interval, even if
            # all the flights would be possible one at a time.
            others = [
                index.aliases[j]
                for j, r in accepted.items()
                if r == real and j in index.aliases
            ]
            schedule = combined_history(b, others)
            t = bisect_left(schedule.starts, first.start)
            if not schedule.valid or schedule.flights[t - 2 : t + 1] != [
                out,
                back,
                after,
            ]:
                continue
            anchor = compare(prior, b)
            fit = compare(a, b)
            if (
                anchor
                and anchor.matches == anchor.switches >= 4
                and fit
                and fit.matches == fit.switches == 2
                and not fit.stale_timing
            ):
                yield {i: (fit, peer)}


def _groups(index: HistoryIndex, eligible: set[str]):
    """Group by the complete set of observed users, including isolated calls."""
    calls = defaultdict(set)
    for call, users in index.by_callsign.items():
        if 4 <= len(users) <= 16 and users & eligible and users <= index.aliases.keys():
            calls[frozenset(users)].add(call)
    for users, numbers in calls.items():
        members = sorted((index.aliases[i] for i in users), key=lambda h: h.starts[0])
        # Count only days with a flight. Supplemental broadcasts may
        # disqualify a group but never supply the repeated flight evidence.
        dates = defaultdict(set)
        for h in members:
            for f in h.flights:
                if f.callsign in numbers:
                    dates[h.icao, f.callsign].add(f.start // _DAY)
        if len(numbers) == 1:
            call = next(iter(numbers))
            if all(
                h.specific == numbers and len(dates[h.icao, call]) >= 10
                for h in members
            ):
                yield members, call
        else:
            exclusive = sum(
                not index.ordinary_by_callsign.get(c)
                and all(len(dates[h.icao, c]) >= 3 for h in members)
                for c in numbers
            )
            if exclusive >= 3:
                yield members, None


def _consistent(
    group: list[History], profiles: Mapping[str, Profile], fixed: bool
) -> bool:
    keys = [series_key(h, profiles.get(h.icao)) for h in group]
    if not all(keys):
        return False
    if len({k[1:] if fixed else k for k in keys}) != 1:
        return False
    missed = 0
    for left, right in pairwise(group):
        a, b = left.flights[-1], right.flights[0]
        if not 0 <= b.start - a.end <= (14 if fixed else 60) * _DAY:
            return False
        if not a.destination or a.destination != b.origin:
            missed += 1
    return missed == 0 if fixed else missed <= 1


def _corroborates(e: Evidence, fixed: bool) -> bool:
    if e.stale_timing or e.speed_difference > 0.15 or e.shared_airports < 6:
        return False
    if fixed:
        return (
            e.shared_routes >= 1
            and e.matches == e.switches
            and e.longest_hours <= 14 * 24
        )
    # A missed transfer to an ordinary address needs much stronger
    # geographic agreement across the other flights in the series.
    return (
        e.same_base
        and e.footprint >= 0.3
        and e.shared_routes >= (5 if e.matches else 10)
        and e.switches - e.matches <= 2
        and e.shortest_hours <= 30 * 24
    )


def _between(
    root: History,
    alias: History,
    following: History,
    *,
    exclusive: bool,
    altitudes: Altitudes | None,
    busy_routes: set[tuple[str, str]],
) -> Evidence | None:
    """Check an ordinary arrival, an alias period, then the next known alias."""
    k = bisect_left(root.starts, alias.starts[0])
    if (
        not k
        or k == len(root.starts)
        or root.starts[k] <= following.starts[0]
        or not alias.base
        or following.base != alias.base
        or root.category != alias.category
        or min(len(alias.flights), len(following.flights)) < 10
        or not all(h.speeds for h in (root, alias, following))
        or any(len(h.routes) < 0.3 * len(h.flights) for h in (root, alias, following))
    ):
        return None
    before, first = root.flights[k - 1], alias.flights[0]
    last, after = alias.flights[-1], following.flights[0]
    for x, y in ((before, first), (last, after)):
        if (
            not x.destination
            or x.destination != y.origin
            or not 0 <= y.start - x.end <= 14 * _DAY
            or _distance(x, y) > 1
        ):
            return None
    # At home, require an exclusive flight number and a same-day
    # change, or separately measured agreement on all three addresses.
    if not (exclusive and first.start - before.end <= _DAY / 2) and (
        not altitudes
        or max(_distance(before, first), _distance(last, after)) > 0.5
        or not altitudes.confirms_series(alias, following, root.icao)
    ):
        return None
    common = root.routes.keys() & alias.routes.keys() & following.routes.keys()
    repeated = {
        r
        for r in common
        if sum(h.routes[r] >= 2 for h in (root, alias, following)) >= 2
    }
    # Repeated service on popular routes is common among lookalikes.
    if len(repeated) < 2 or not repeated - busy_routes:
        return None
    direct = compare(alias, root)
    peer = compare(alias, following, corroborated_switch=True)
    joint = compare(
        alias, combined_history(root, [following]), corroborated_switch=True
    )
    if not direct or not peer or not joint:
        return None
    if (
        direct.matches == direct.switches == joint.matches == joint.switches == 2
        and peer.matches == peer.switches == 1
        and not (peer.stale_timing or direct.stale_timing or joint.stale_timing)
        and max(direct.speed_difference, peer.speed_difference) <= 0.05
        and direct.shared_routes >= 3
        and joint.shared_airports >= 4
        and direct.footprint >= 0.3
        and peer.footprint >= 0.4
        and joint.footprint >= 0.35
    ):
        return joint
    return None


def _connected_stops(
    index: HistoryIndex,
    ordinary: Mapping[str, History],
    sources: Witnesses,
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes | None,
):
    """Require two separate registration matches or two independent returns."""
    aliases = index.aliases
    busy = {r for r, n in index.route_users.items() if n > MAX_ROUTE_USERS}
    for witnesses in (sources.registrations, sources.round_trips):
        groups = defaultdict(list)
        for i, real in witnesses.items():
            if real in ordinary:
                groups[real].append(aliases[i])
        for real, group in groups.items():
            if len(group) < 2:
                continue
            occupants = [
                aliases[i] for i, j in accepted.items() if j == real and i in aliases
            ]
            timeline = combined_history(ordinary[real], occupants)
            if not timeline.valid:
                continue
            for peer in group:
                key = series_key(peer, profiles.get(peer.icao))
                # An independent witness can use a different provider.
                # Its base, category and equipment must still agree.
                if not key or not any(
                    other is not peer
                    and (other_key := series_key(other, profiles.get(other.icao)))
                    and other_key[:2] + other_key[3:] == key[:2] + key[3:]
                    for other in group
                ):
                    continue
                for i in eligible:
                    h = aliases[i]
                    common = [
                        c
                        for c in peer.specific & h.specific
                        if not index.ordinary_by_callsign.get(c)
                        and peer.callsign_days[c]
                        and h.callsign_days[c]
                        and len(peer.callsign_days[c] | h.callsign_days[c]) >= 3
                    ]
                    if (
                        not common
                        or series_key(h, profiles.get(i)) != key
                        or compatibility(profiles[i], profiles[peer.icao]) < 3
                        or not all(compatible_histories(h, u) for u in occupants)
                    ):
                        continue
                    # No other accepted address may intervene at either
                    # stop, or fly during the proposed alias period.
                    k = bisect_left(timeline.starts, h.starts[0])
                    if (
                        not k
                        or k == len(timeline.starts)
                        or timeline.flights[k - 1].icao != real
                        or timeline.flights[k] != peer.flights[0]
                        or h.flights[-1].end > timeline.starts[k]
                    ):
                        continue
                    exclusive = any(
                        index.by_callsign[c] == {i, peer.icao} for c in common
                    )
                    if real == forbidden.get(i):
                        continue
                    if match := _between(
                        ordinary[real],
                        h,
                        peer,
                        exclusive=exclusive,
                        altitudes=altitudes,
                        busy_routes=busy,
                    ):
                        yield {i: (match, peer.icao)}


def callsign_series(
    index: HistoryIndex,
    ordinary: Mapping[str, History],
    evidence: Mapping[str, list[Evidence]],
    sources: Witnesses,
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    *,
    altitudes: Altitudes | None = None,
    lower: Altitudes | None = None,
) -> list[dict[str, tuple[Evidence, str]]]:
    """Require a registration anchor and a single non-overlapping chronology.

    A single recurring number can be reassigned. In that case require a
    separate history winner and rule out all other ordinary users of that
    number. A rotation of several exclusive numbers needs a direct
    registration. In both cases all members must pass together.
    """
    results = list(
        _paired_calls(index, ordinary, sources, accepted, eligible, forbidden, profiles)
    )
    results.extend(
        _numbered_returns(
            index, ordinary, sources, accepted, eligible, forbidden, profiles
        )
    )
    results.extend(
        _connected_stops(
            index, ordinary, sources, accepted, eligible, forbidden, profiles, altitudes
        )
    )
    if altitudes is not None and sources.direct:
        results.extend(
            _paired_gaps(
                index,
                ordinary,
                evidence,
                sources.direct,
                accepted,
                eligible,
                forbidden,
                profiles,
                altitudes,
                lower,
            )
        )
    for group, call in _groups(index, eligible):
        ids = {h.icao for h in group}
        if ids - eligible - accepted.keys() or not _consistent(
            group, profiles, bool(call)
        ):
            continue
        witnesses = ids & (sources.histories if call else sources.direct).keys()
        if not witnesses or not ids & sources.registrations.keys():
            continue
        witness = min(witnesses)
        real = accepted[witness]
        if (
            real not in ordinary
            or any(
                accepted.get(i, real) != real or forbidden.get(i) == real for i in ids
            )
            or any(not compatible_histories(h, ordinary[real]) for h in group)
        ):
            continue
        if call:
            # A fixed callsign can pass to a different aircraft. Do not
            # extend it back before, or beyond, the ordinary history.
            root = ordinary[real]
            if (
                root.starts[0] >= group[0].starts[0]
                or root.flights[-1].end <= group[-1].flights[-1].end
            ):
                continue
            alternatives = set(index.ordinary_by_callsign.get(call, ()))
            if real not in alternatives:
                continue
            alternatives.remove(real)
            for i in ids:
                alternatives.intersection_update(e.real for e in evidence.get(i, ()))
            if alternatives:
                continue
        occupants = [
            index.aliases[k]
            for k, r in accepted.items()
            if r == real and k not in ids and k in index.aliases
        ]
        if not combined_history(ordinary[real], group + occupants).valid:
            continue
        # Other occupants constrain the schedule. They never add positive
        # geographic or timing evidence to the series.
        checks = {}
        for h in group:
            if h.icao not in eligible:
                continue
            others = combined_history(ordinary[real], [a for a in group if a is not h])
            e = compare(h, others, corroborated_switch=True)
            if not e or not _corroborates(e, bool(call)):
                break
            checks[h.icao] = e
        else:
            results.append({i: (e, witness) for i, e in checks.items()})
    counts = Counter(i for checks in results for i in checks)
    return [checks for checks in results if all(counts[i] == 1 for i in checks)]
