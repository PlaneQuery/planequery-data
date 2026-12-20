"""Corroborate repeated filed addresses against previously resolved timelines."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping
from itertools import combinations

import polars as pl

from pia.equipment import Profile, compatibility
from pia.history import (
    Evidence,
    History,
    canonical_icao,
    combined_history,
    compare,
    compatible_histories,
)
from pia.registered_series import series_key

_DAY = 86_400_000


def filed_successors(
    links: pl.DataFrame | None, aliases: Mapping[str, History]
) -> dict[str, str]:
    """Find isolated pairs when a new alias repeatedly files the preceding one."""
    if links is None:
        return {}
    claims = defaultdict(set)
    candidates = {}
    for a, b, reg, legs, dates, precise in links.select(
        "pia_icao", "filed_icao", "registered_icao", "departures", "dates", "precise"
    ).iter_rows():
        if not a or not b:
            continue
        new, old = canonical_icao(a), canonical_icao(b)
        claims[new].add(old)
        claims[old].add(new)
        if reg:
            claims[new].add(canonical_icao(reg))
        if (
            new not in aliases
            or old not in aliases
            or reg
            or not (legs and dates and precise)
            or not (legs >= 6 and 3 <= dates <= legs and 2 <= precise <= legs)
        ):
            continue
        left, right = aliases[old], aliases[new]
        x, y = left.flights[-1], right.flights[0]
        if (
            0 <= y.start - x.end <= 30 * _DAY
            and x.destination
            and x.destination == y.origin
            and len(left.routes.keys() & right.routes.keys()) >= 5
        ):
            candidates[old] = new
    return {
        i: j for i, j in candidates.items() if claims[i] == {j} and claims[j] == {i}
    }


def _same_network(*tracks: History) -> bool:
    """Require the same recurring routes on all three diverse histories.

    Two operators at the same field often have a few routes in common.
    Reject shuttle traffic and a third history sharing only a fraction of
    the routes common to the other two.
    """
    if any(2 * len(h.routes) < len(h.flights) for h in tracks):
        return False
    common = set.intersection(*(set(h.routes) for h in tracks))
    if len(common) < 5 or any(
        3 * len(common) < 2 * len(a.routes.keys() & b.routes.keys())
        for a, b in combinations(tracks, 2)
    ):
        return False
    return sum(sum(h.routes[r] >= 2 for h in tracks) >= 2 for r in common) >= 4


def filed_pair(
    first: History, second: History, root: History
) -> tuple[Evidence, Evidence] | None:
    """Verify a succession against the ordinary aircraft in its own right.

    A filed alias connects the two PIA periods, but provides no ordinary
    identity. Require an observed switch away from home, and a common set
    of routes flown under all three addresses.
    """
    n = bisect_left(root.starts, first.starts[0])
    if (
        not n
        or (n < len(root.starts) and root.starts[n] < second.starts[0])
        or not first.base
        or first.base != second.base
        or first.base != root.base
        or first.category != second.category
        or first.category != root.category
        or min(len(first.flights), len(second.flights), len(root.flights)) < 20
    ):
        return None
    arrival, departure = root.flights[n - 1], first.flights[0]
    if (
        not arrival.destination
        or arrival.destination == root.base
        or arrival.destination != departure.origin
        or not 0 <= departure.start - arrival.end <= 3 * _DAY
        or not _same_network(first, second, root)
    ):
        return None
    left, right = compare(first, root), compare(second, root)
    if not left or not right:
        return None
    if any(
        e.stale_timing or e.speed_difference > 0.15 or e.footprint < 0.35
        for e in (left, right)
    ):
        return None
    return left, right


def paired_filings(successors, aliases, ordinary, eligible, forbidden, profiles):
    for i, j in successors.items():
        if i not in eligible or j not in eligible:
            continue
        key = series_key(aliases[i], profiles.get(i))
        if not key or series_key(aliases[j], profiles.get(j)) != key:
            continue
        options = {
            r: pair
            for r, root in ordinary.items()
            if (pair := filed_pair(aliases[i], aliases[j], root))
        }
        # Lack of a trace, or hiding an aircraft in a benchmark, cannot
        # remove the ambiguity when two ordinary histories fit.
        if len(options) != 1:
            continue
        real, (left, right) = next(iter(options.items()))
        if real in (forbidden.get(i), forbidden.get(j)):
            continue
        if all(
            compatibility(profiles.get(x), profiles.get(y)) >= 3
            for x, y in ((i, j), (i, real), (j, real))
        ):
            yield {i: (left, j), j: (right, i)}


def _shared_routes(e: Evidence) -> bool:
    """Check geography independently of the address in the filing."""
    return (
        not e.stale_timing
        and e.shared_routes >= 3
        and e.shared_airports >= 5
        and e.speed_difference <= 0.2
    )


def _supports_change(e: Evidence) -> bool:
    if not _shared_routes(e) or e.longest_hours > 90 * 24:
        return False
    if e.matches == e.switches:
        return True
    # A gap in coverage can hide an airport change. Require a large
    # common set of routes and a short gap at every boundary in that case.
    return e.shared_routes >= 10 and e.longest_hours <= 21 * 24


def _profile_witness(
    alias: History,
    other: History,
    profiles: Mapping[str, Profile],
) -> bool:
    """Require a close handover to an independently identified aircraft.

    A setting such as reported pressure can change between registrations.
    Use the nearer profile only when the aliases also share multiple
    distinctive broadcasts, routes and a switch at the same airport.
    """
    if (
        compatibility(profiles.get(alias.icao), profiles.get(other.icao)) < 4
        or alias.changing_designators
        or other.changing_designators
    ):
        return False
    e = compare(alias, other)
    return bool(
        e
        and _shared_routes(e)
        and e.matches == e.switches == 1
        and e.longest_hours <= 14 * 24
        and e.shared_callsigns >= 2
        and e.footprint >= 0.4
    )


def corroborate_links(
    links: pl.DataFrame,
    aliases: Mapping[str, History],
    ordinary: Mapping[str, History],
    established: Mapping[str, str],
    accepted: Mapping[str, str],
    eligible: set[str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    *,
    rotations: Mapping[str, str] | None = None,
) -> dict[str, tuple[Evidence, str]]:
    """Extend from an independently established alias in either direction.

    Never use a plan to resolve both ends of a link. Keep competing claims
    in the ambiguity check, even if their timeline is unavailable. An
    ordinary address in a filing needs independent alias support too.
    """
    support = defaultdict(list)
    occupants = defaultdict(list)
    for i, r in accepted.items():
        if i in aliases:
            occupants[r].append(aliases[i])
            if i in established:
                support[r].append(i)

    claims = defaultdict(set)
    witnesses = defaultdict(set)
    for i, j, code, departures, dates, precise in (
        links.select(
            "pia_icao",
            "filed_icao",
            "registered_icao",
            "departures",
            "dates",
            "precise",
        )
        .drop_nulls(["pia_icao", "filed_icao", "departures", "dates", "precise"])
        .iter_rows()
    ):
        if not (
            2 <= dates <= departures and 3 <= departures and 1 <= precise <= departures
        ):
            continue
        i, j = canonical_icao(i), canonical_icao(j)
        if i not in aliases or i == j:
            continue
        for alias, other in ((i, j), (j, i)):
            if alias not in eligible:
                continue
            if code:
                claims[alias].add(canonical_icao(code))
            if other in aliases:
                if other in accepted:
                    claims[alias].add(accepted[other])
                if other in established:
                    witnesses[alias].add(other)
            else:
                claims[alias].add(other)
                witnesses[alias].update(support.get(other, ()))

    groups = defaultdict(dict)
    for i, peers in witnesses.items():
        if not peers or len(claims[i]) != 1:
            continue
        real = next(iter(claims[i]))
        if real == forbidden.get(i) or real not in ordinary:
            continue
        h = aliases[i]
        fit = compatibility(profiles.get(i), profiles.get(real))
        if fit < 0:
            if fit < -1:
                continue
            peers = {k for k in peers if _profile_witness(h, aliases[k], profiles)}
            if not peers:
                continue
        if not compatible_histories(h, ordinary[real]):
            continue
        if not all(compatible_histories(h, other) for other in occupants[real]):
            continue
        groups[real][i] = min(peers)

    # An already accepted rotation can explain the intervening flights of
    # its own parent. It cannot serve as an independent filing witness.
    for i, parent in (rotations or {}).items():
        if parent in established and accepted.get(i) == established[parent]:
            support[accepted[i]].append(i)

    result = {}
    for real, candidates in groups.items():
        anchor = combined_history(
            ordinary[real], [aliases[k] for k in sorted(support[real])]
        )
        # Each filing link must share routes with an established timeline
        # on its own. Other filings may explain time gaps, never identity.
        members = {}
        for i in sorted(candidates):
            direct = compare(aliases[i], anchor, corroborated_switch=True)
            if direct and _shared_routes(direct):
                members[i] = aliases[i]
        if not members or not combined_history(anchor, list(members.values())).valid:
            continue
        # Publish the group only if all switches stay supported. Dropping
        # a failed intermediate member could leave a long unexplained gap.
        checks = {}
        for i, h in members.items():
            others = [v for k, v in members.items() if k != i]
            combined = combined_history(anchor, others)
            e = compare(h, combined, corroborated_switch=True)
            if not e or not _supports_change(e):
                break
            checks[i] = e, candidates[i]
        else:
            result.update(checks)
    return result
