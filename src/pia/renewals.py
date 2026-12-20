"""Corroborate a change of address near a new certificate on the same aircraft.

The same callsign or a visit to the same airport can be incidental. Require
a complete trip, repeated transitions or a return to the original address,
along with independent evidence from the transponder.
"""

from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator, Mapping
from itertools import pairwise, takewhile
from math import inf, isfinite

from aircraft.registration import n_number_to_icao
from pia.altimetry import Altitudes
from pia.equipment import Profile, compatibility
from pia.history import (
    _DAY_MS as _DAY,
)
from pia.history import (
    _HOUR_MS as _HOUR,
)
from pia.history import (
    Evidence,
    History,
    HistoryIndex,
    _distance,
    combined_history,
    compare,
)
from pia.registered_series import series_key


def concurrent_user(a: History, b: History) -> bool:
    """Can another user of this flight ID be ruled out by simultaneous trips?

    Only exclude a rival if both histories record substantial flights. Brief
    clock overlaps, local circuits, missing positions and all-day records are
    insufficient. Never treat a conflict as positive evidence for a renewal.
    """
    if (
        len(a.specific) != 1
        or a.specific.isdisjoint(b.specific)
        or not a.valid
        or not b.valid
        or b.stale_timing
    ):
        return False
    j = 0
    for f in a.flights:
        while j < len(b.flights) and b.flights[j].end <= f.start:
            j += 1
        if j == len(b.flights):
            break
        for k in range(j, len(b.flights)):
            g = b.flights[k]
            if g.start >= f.end:
                break
            if min(f.end, g.end) - max(f.start, g.start) < _HOUR // 2:
                continue
            if all(
                leg.end - leg.start <= 8 * _HOUR and 50 <= _distance(leg, leg) < inf
                for leg in (f, g)
            ):
                return True
    return False


def _resumed_call(a: History, b: History, call: str) -> bool:
    """Local flights on both sides of the switch retain the same flight ID.

    The ordinary address must resume under that ID on separate days and
    then return to its own registration at the same airport.
    """
    cut = bisect_left(b.starts, a.starts[0])
    if cut < 2 or cut + 2 >= len(b.flights):
        return False
    before = b.flights[:cut]
    shared = list(takewhile(lambda f: f.callsign == call, b.flights[cut:]))
    after = b.flights[cut + len(shared) :]
    if (
        not after
        or len({f.start // _DAY for f in shared}) < 2
        or shared[-1].end - shared[0].start > 30 * _DAY
        or after[0].origin != a.base
        or after[0].start - shared[-1].end > 7 * _DAY
        or a.starts[0] - before[-1].end > 7 * _DAY
        or shared[0].start - a.flights[-1].end > 30 * _DAY
        or _distance(before[-1], a.flights[0]) > 5
        or _distance(a.flights[-1], shared[0]) > 5
    ):
        return False
    local = [*before[-2:], a.flights[0], a.flights[-1], *shared]
    return all(f.origin == f.destination == a.base for f in local) and all(
        n_number_to_icao(f.callsign) == b.icao for f in before + after
    )


def _circuit(a: History, b: History, issue: int) -> bool:
    """An outbound trip after renewal is completed under a different address.

    Require a continuous route from the alias's base to a distant stop and
    back. The alias must also repeat the outbound route independently.
    """
    cut = bisect_left(b.starts, issue * _DAY)
    if not 0 < cut <= len(b.flights) - 2:
        return False
    outbound = b.flights[cut:]
    first, last = outbound[0], outbound[-1]
    distance = _distance(last, first)
    if (
        last.end // _DAY - issue > 7
        or last.end - first.start > _DAY
        or first.origin != a.base
        or b.flights[cut - 1].destination != a.base
        or not first.destination
        or first.destination == a.base
        or not last.destination
        or last.destination == a.base
        or not isfinite(distance)
        or distance < 100
        or _distance(last, a.flights[0]) > 1
        or not all(n_number_to_icao(f.callsign) == b.icao for f in b.flights)
    ):
        return False
    home = next((k for k, f in enumerate(a.flights) if f.destination == a.base), None)
    if home is None or a.flights[home].end - a.starts[0] > _DAY:
        return False
    trip = outbound + a.flights[: home + 1]
    # The certificate must precede a single trip with an intermediate
    # stop away from home. Two aircraft flying a shuttle can otherwise
    # supply all the links, including the repeated route below.
    if any(
        not f.destination
        or f.destination == a.base
        or f.destination == f.origin
        or f.destination != g.origin
        for f, g in pairwise(trip)
    ):
        return False
    return any(
        f.origin == a.base and f.destination == first.destination
        for f in a.flights[home + 1 :]
    )


def renewal_candidate(
    a: History, b: History, e: Evidence, days: frozenset[int]
) -> bool:
    """Shortlist only unbroken histories with one recent certificate event."""
    if (
        e.stale_timing
        or e.matches != e.switches
        or e.switches not in (1, 2)
        or e.pia_flights < 10
        or e.real_flights < 20
        or a.category != b.category
        or not a.base
        or len(a.specific) != 1
        or b.mixed_categories
    ):
        return False
    start = a.starts[0] // _DAY
    recent = [d for d in days if 0 <= start - d <= 30]
    call = next(iter(a.specific))
    if (
        len(recent) != 1
        or len(a.callsign_days[call]) < 10
        or not all(f.callsign == call for f in a.flights)
        or not e.shared_airports
    ):
        return False
    if e.switches == 2:
        return (
            start == recent[0]
            and e.ladd
            and e.shared_callsigns == 1
            and e.pia_flights >= 20
            and _resumed_call(a, b, call)
        )
    return (
        b.flights[-1].end <= a.starts[0]
        and e.away_switch_airports > 0
        and e.shared_airports >= 4
        and e.shared_routes >= 1
        and _circuit(a, b, recent[0])
    )


def confirmed_renewals(
    index: HistoryIndex,
    candidates: list[Evidence],
    occupied: set[str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes,
    simultaneous: Mapping[str, set[str]],
) -> dict[str, tuple[Evidence, None]]:
    """Check uniqueness across all batches before admitting a certificate match."""
    uses = Counter(i for e in candidates for i in (e.pia, e.real))
    result = {}
    for e in candidates:
        i, j = e.pia, e.real
        a = index.aliases[i]
        left, right = profiles.get(i), profiles.get(j)
        if (
            i not in eligible
            or j in occupied
            or forbidden.get(i) == j
            or uses[i] != 1
            or uses[j] != 1
            or not left
            or not right
            or not all(
                v is not None and v == w
                for v, w in (
                    (left.sda, right.sda),
                    (left.nac_v, right.nac_v),
                    (left.nic_baro, right.nic_baro),
                    (left.nav_modes, right.nav_modes),
                )
            )
            or not all(
                isfinite(p.max_speed)
                and p.max_speed > 0
                and isfinite(p.max_height)
                and p.max_height >= 27000
                for p in (left, right)
            )
            or abs(left.max_height - right.max_height) > 2000
            or max(left.max_speed, right.max_speed)
            > 1.2 * min(left.max_speed, right.max_speed)
        ):
            continue
        call = next(iter(a.specific))
        users = index.ordinary_by_callsign.get(call, set())
        if e.switches == 2:
            ok = users - simultaneous.get(i, set()) == {
                j
            } and altitudes.supports_return(a, j, 365)
        else:
            ok = (
                not users
                and index.by_callsign.get(call) == {i}
                and compatibility(left, right) == 5
                and altitudes.supports_return(a, j, 120, min_alias_days=4)
            )
        if ok:
            result[i] = (e, None)
    return result


def certificate_return(
    a: History, ordinary: History, e: Evidence, days: frozenset[int]
) -> bool:
    """The last ordinary flight on the issue date is flown back under the alias."""
    day = ordinary.flights[-1].end // _DAY
    if (
        day not in days
        or e.matches != 1
        or e.switches != 1
        or e.stale_timing
        or e.shared_routes < 3
        or e.shared_airports < 4
        or min(e.pia_flights, e.real_flights) < 10
        or a.category != "A1"
        or a.category != ordinary.category
        or len(a.specific) != 1
        or ordinary.starts[-4] // _DAY != day
    ):
        return False
    last = ordinary.flights[-1]
    first, back = a.flights[:2]
    if (
        not 0 <= first.start - last.end <= 7 * _DAY
        or not 0 <= back.start - first.end <= 14 * _DAY
        or not last.origin
        or not last.destination
        or last.origin == last.destination
        or last.origin != first.destination
        or last.destination != first.origin
        or (back.origin, back.destination) != (last.origin, last.destination)
        or _distance(last, first) > 0.5
        or _distance(first, last) > 2
        or _distance(last, last) < 100
        or last.start >= last.end
        or not 0.6 <= (first.end - first.start) / (last.end - last.start) <= 1.6
    ):
        return False
    route = tuple(sorted((first.origin, first.destination)))
    return a.routes[route] >= 4 and all(
        n_number_to_icao(f.callsign) == ordinary.icao for f in ordinary.flights
    )


def renewal_series(
    index: HistoryIndex,
    returns: list[tuple[Evidence, History]],
    occupied: set[str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
) -> Iterator[dict[str, tuple[Evidence, str]]]:
    """Require the reciprocal trip to recur under two consecutive aliases.

    A shared flight ID can have many users. Check the base, equipment and
    repeated routes independently, including the handoff to the later alias.
    The original aircraft may have changed equipment at the certificate date.
    """
    candidates = []
    uses = Counter()
    for e, root in returns:
        a = index.aliases[e.pia]
        key = series_key(a, profiles.get(e.pia))
        if not key or root.icao not in profiles:
            continue
        call = next(iter(a.specific))
        route = tuple(sorted((a.flights[0].origin, a.flights[0].destination)))
        peers = index.by_callsign[call] & index.aliases.keys()
        for other in peers - {a.icao}:
            b = index.aliases[other]
            if (
                b.specific != {call}
                or series_key(b, profiles.get(other)) != key
                or len(b.flights) < 10
                or b.routes[route] < 4
                or not 0 <= b.starts[0] - a.flights[-1].end <= 7 * _DAY
                or _distance(a.flights[-1], b.flights[0]) > 0.5
                or a.flights[-1].destination != b.flights[0].origin
                or not b.flights[0].origin
            ):
                continue
            speeds = [profiles[h.icao].max_speed for h in (root, a, b)]
            if not all(isfinite(v) and v > 0 for v in speeds) or max(
                speeds
            ) > 1.25 * min(speeds):
                continue
            link = compare(b, a)
            if not link or link.shared_routes < 3:
                continue
            following = compare(b, combined_history(root, [a]))
            if following:
                candidates.append((e, following))
                uses.update((root.icao, a.icao, b.icao))
    for first, second in candidates:
        i, j, r = first.pia, second.pia, first.real
        if (
            {i, j} <= eligible
            and r not in occupied
            and r not in (forbidden.get(i), forbidden.get(j))
            and uses[i] == uses[j] == uses[r] == 1
        ):
            yield {i: (first, j), j: (second, i)}
