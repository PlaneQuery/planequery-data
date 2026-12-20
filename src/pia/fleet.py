"""Check concurrent address changes in a small, repeatedly observed fleet.

Flight overlaps can rule out an assignment. They cannot establish that the
candidate list is complete. Require repeated coverage of the whole fleet
and independent route and timing evidence for each proposed pair.
"""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping
from itertools import combinations, product
from typing import NamedTuple

from pia.altimetry import Altitudes
from pia.equipment import Profile
from pia.history import (
    Evidence,
    History,
    _distance,
    combined_history,
    compare,
    compatible_histories,
    histories_overlap,
)
from pia.registered_series import series_key


class FleetMatch(NamedTuple):
    evidence: Evidence
    witness: str
    partner: str | None


def _repeated_groups(
    group: Mapping[str, History], conflicts: Mapping[str, set[str]], size: int
) -> bool:
    """Find non-overlapping periods that each require at least `size` aircraft."""
    covered = set()
    periods = []
    for subset in combinations(group, size):
        if all(j in conflicts[i] for i, j in combinations(subset, 2)):
            covered.update(subset)
            periods.append(
                (
                    max(group[i].flights[-1].end for i in subset),
                    min(group[i].starts[0] for i in subset),
                )
            )
    if 4 * len(covered) < 3 * len(group):
        return False
    # Earliest finish first maximizes the number of disjoint periods.
    prior = None
    count = 0
    for end, start in sorted(periods):
        if prior is None or start > prior:
            count += 1
            prior = end
    return count >= 3


def _placements(
    group: Mapping[str, History],
    ordinary: Mapping[str, History],
    established: Mapping[str, str],
) -> dict[str, str]:
    """Return only assignments forced by occupied intervals and prior matches.

    A forbidden pair is never deleted from a domain to create a new winner.
    Bound both the number of overlap checks and the final feasibility search.
    """
    size = len(ordinary)
    if not 2 <= size <= 4 or not max(8, 3 * size) <= len(group) <= 28:
        return {}
    domains = {}
    for i, alias in group.items():
        options = {j for j, h in ordinary.items() if compatible_histories(alias, h)}
        if i in established:
            options &= {established[i]}
        if not options:
            return {}
        domains[i] = options

    conflicts = {i: set() for i in group}
    for i, j in combinations(group, 2):
        if histories_overlap(group[i], group[j]):
            conflicts[i].add(j)
            conflicts[j].add(i)
    pending = [i for i, choices in domains.items() if len(choices) == 1]
    fixed = {}
    while pending:
        i = pending.pop()
        real = fixed[i] = next(iter(domains[i]))
        for j in conflicts[i]:
            if real not in domains[j]:
                continue
            domains[j].remove(real)
            if not domains[j]:
                return {}
            if len(domains[j]) == 1:
                pending.append(j)
    if 4 * len(fixed) < 3 * len(group) or not _repeated_groups(group, conflicts, size):
        return {}

    # The remaining, ambiguous part must have a conflict-free completion.
    # With at most seven undecided aliases this costs at most 4**7 trials.
    rest = sorted(group.keys() - fixed.keys())
    edges = [(i, j) for i, j in combinations(rest, 2) if i in conflicts[j]]
    for choices in product(*(sorted(domains[i]) for i in rest)):
        assignment = dict(zip(rest, choices, strict=True))
        if all(assignment[i] != assignment[j] for i, j in edges):
            return fixed
    return {}


def _supported(
    alias: History, ordinary: History, known: list[History], others: list[History]
) -> Evidence | None:
    direct = compare(alias, ordinary, corroborated_switch=True)
    if not direct or direct.stale_timing:
        return None
    # A fleet can share both its home airport and its routes. Require
    # repeated changes with the ordinary address or a long, well-travelled
    # block with matching boundaries on both sides.
    repeated = (
        direct.switches >= 4
        and direct.switches - direct.matches <= 1
        and direct.shared_routes >= 2
    )
    block = (
        direct.switches == direct.matches == 2
        and direct.shared_routes >= 6
        and len(alias.flights) >= 40
        and ordinary.starts[0] < alias.starts[0]
        and ordinary.flights[-1].end > alias.flights[-1].end
    )
    if not (repeated or block):
        return None
    e = compare(alias, combined_history(ordinary, known), corroborated_switch=True)
    if (
        not e
        or e.stale_timing
        or e.shared_routes < 3
        or e.shared_airports < 4
        or e.footprint < 1 / 3
        or e.speed_difference > 0.12
    ):
        return None
    # Include the other forced placements only as a final consistency check.
    merged = compare(
        alias, combined_history(ordinary, others), corroborated_switch=True
    )
    if (
        not merged
        or merged.stale_timing
        or not merged.same_base
        or merged.footprint < 1 / 3
        or merged.shared_routes < 3
        or merged.matches < 2
        or merged.switches - merged.matches > 2
    ):
        return None
    return e


def _cropped_block(
    alias: History, ordinary: History, locked: list[History], others: list[History]
) -> Evidence | None:
    """Check a forced placement whose first and last tracks stop short of base.

    Extending each observed leg back to the ordinary endpoint must add
    almost exactly the missing distance. A nearby airport in a different
    direction cannot fill the gap. Keep these as unmatched switches.
    """
    if (
        len(locked) < 2
        or len(alias.flights) < 20
        or len(ordinary.flights) < 40
        or not alias.base
        or alias.base != ordinary.base
        or not alias.speeds
        or not ordinary.speeds
    ):
        return None
    direct = compare(alias, ordinary, corroborated_switch=True)
    if (
        not direct
        or direct.stale_timing
        or direct.switches != 2
        or direct.matches
        or direct.longest_hours > 14 * 24
        or direct.shared_routes < 3
        or direct.footprint < 1 / 3
        or direct.speed_difference > 0.05
    ):
        return None
    first, last = alias.flights[0], alias.flights[-1]
    pos = bisect_left(ordinary.starts, first.start)
    if not 0 < pos < len(ordinary.starts) or last.end > ordinary.starts[pos]:
        return None
    before, after = ordinary.flights[pos - 1 : pos + 1]
    if before.destination != alias.base or after.origin != alias.base:
        return None
    out = first._replace(first_lat=before.last_lat, first_lon=before.last_lon)
    back = last._replace(last_lat=after.first_lat, last_lon=after.first_lon)
    for leg, extended, gap in (
        (first, out, _distance(before, first)),
        (last, back, _distance(last, after)),
    ):
        length = _distance(leg, leg)
        excess = length + gap - _distance(extended, extended)
        if not (10 <= gap <= 75 and length >= 50 and abs(excess) <= 5):
            return None

    # Confirm the routes with earlier independent decisions alone. Also
    # check that including the rest of the forced placements preserves them.
    confirmed = compare(
        alias, combined_history(ordinary, locked), corroborated_switch=True
    )
    if not confirmed or confirmed.speed_difference > 0.12:
        return None
    merged = compare(
        alias, combined_history(ordinary, others), corroborated_switch=True
    )
    for e in (confirmed, merged):
        if (
            not e
            or e.stale_timing
            or not e.same_base
            or e.switches != 2
            or e.shared_routes < 6
            or e.shared_airports < 8
            or e.footprint < 1 / 3
        ):
            return None
    return confirmed


def _last_pair(
    group: Mapping[str, History],
    ordinary: Mapping[str, History],
    fixed: Mapping[str, str],
    known: Mapping[str, list[str]],
    altitudes: Altitudes,
) -> dict[str, str]:
    """Check the final two aliases only if both pairings remain possible."""
    rest = sorted(group.keys() - fixed.keys())
    if len(rest) != 2 or not histories_overlap(group[rest[0]], group[rest[1]]):
        return {}
    timelines = {
        real: combined_history(h, [group[i] for i, j in fixed.items() if j == real])
        for real, h in ordinary.items()
    }
    first, second = (
        {r for r, h in timelines.items() if compatible_histories(group[i], h)}
        for i in rest
    )
    if len(first) != 2 or first != second:
        return {}
    x, y = sorted(first)
    a, b = (altitudes.prefer(group[i], (x, y), known) for i in rest)
    if not a or not b or a == b:
        return {}
    return {rest[0]: a, rest[1]: b}


def fleet_assignments(
    aliases: Mapping[str, History],
    ordinary: Mapping[str, History],
    established: Mapping[str, str],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    *,
    altitudes: Altitudes | None = None,
) -> dict[str, FleetMatch]:
    """Withhold a group if any member or earlier occupant contradicts it."""
    groups = defaultdict(dict)
    for i, alias in aliases.items():
        if key := series_key(alias, profiles.get(i)):
            groups[key][i] = alias
    result = {}
    for key, group in groups.items():
        if (
            not group.keys() & eligible
            or group.keys() - accepted.keys() - eligible
            or sum(key[2] in h.changing_designators for h in group.values()) < 4
        ):
            continue
        sources = {i: established[i] for i in group.keys() & established.keys()}
        roots = set(sources.values())
        if not roots <= ordinary.keys() or any(
            j in roots and i not in group and i in aliases for i, j in accepted.items()
        ):
            continue
        locked = {i: accepted[i] for i in group.keys() & accepted.keys()}
        schedules = {j: ordinary[j] for j in roots}
        fixed = _placements(group, schedules, locked)
        if not fixed or any(forbidden.get(i) == j for i, j in fixed.items()):
            continue
        known = {j: sorted(k for k, r in sources.items() if r == j) for j in roots}
        pair = (
            _last_pair(group, schedules, fixed, known, altitudes) if altitudes else {}
        )
        if any(forbidden.get(i) == j for i, j in pair.items()):
            pair = {}
        matches = {}
        for i, real in (fixed | pair).items():
            if i not in eligible:
                continue
            others = [group[k] for k, r in fixed.items() if r == real and k != i]
            evidence = _supported(
                group[i], ordinary[real], [group[k] for k in known[real]], others
            )
            if evidence is None and i in fixed:
                prior = [group[k] for k, r in locked.items() if r == real and k != i]
                evidence = _cropped_block(group[i], ordinary[real], prior, others)
            if evidence:
                partner = next((k for k in pair if k != i), None) if i in pair else None
                matches[i] = FleetMatch(evidence, known[real][0], partner)
        # Altitude alone cannot justify either side of a swap. Require
        # positive, independent flight evidence for both before using it.
        if pair.keys() - matches.keys():
            for i in pair:
                matches.pop(i, None)
        result.update(matches)
    return result
