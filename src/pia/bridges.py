"""Check whether an undecided address repairs an established flight history."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

from pia.equipment import Profile, compatibility
from pia.history import Evidence, History, adjacent_aliases, combined_history, compare
from pia.history_model import Assessment, ModelPair, context
from pia.scoring import Decision, Policy, history_score

if TYPE_CHECKING:
    from pia.solver import IdentitySolver


class _Bridge(NamedTuple):
    anchor: History
    support: frozenset[str]
    score: float
    complete_contact: bool


def _repair(alias: History, timeline: History) -> Evidence | None:
    """Ignore flight numbers and require a net gain in matched stops."""
    e = compare(alias, timeline)
    if (
        not e
        or e.implausible_switch
        or e.stale_timing
        or e.matches < 2
        or 2 * e.matches < e.switches
        or e.breaks <= e.switches - e.matches
        or not e.away_switch_airports
        or e.speed_difference > 0.15
        or e.shared_airports < 3
        or not e.shared_routes
    ):
        return None
    return replace(
        e, shared_callsigns=0, recent_callsign=False, persistent_callsign=None
    )


def _supported(
    best: Assessment, policy: Policy, alias: History, bridge: _Bridge
) -> bool:
    """Incomplete trips need independent measurements. With no measurements,
    require a complete trip between an established alias and the ordinary address.
    """
    e = best.evidence
    if best.signature > 0:
        return best.score >= policy.minimum_model_score + 1.5
    if (
        best.signature < 0
        or best.score < policy.minimum_model_score + 1
        or e.switches != e.matches
        or not e.nearby
        or e.longest_hours > 14 * 24
        or not alias.speeds
        or not bridge.anchor.speeds
    ):
        return False
    return bridge.complete_contact


def _touches_ordinary(alias: History, anchor: History) -> bool:
    # Every boundary matches. Check which address is on the other side.
    for start in alias.starts:
        pos = bisect_left(anchor.starts, start)
        if (pos and anchor.flights[pos - 1].icao == anchor.icao) or (
            pos < len(anchor.starts) and anchor.flights[pos].icao == anchor.icao
        ):
            return True
    return False


def _margin(best: Assessment, previous: Assessment | None) -> float | None:
    """Compare distinct targets, including the best ordinary competitor."""
    gap = best.margin
    if previous:
        rival = previous.score
        if previous.evidence.real == best.evidence.real:
            if previous.margin is None:
                return gap
            rival -= previous.margin
        gap = best.score - rival if gap is None else min(gap, best.score - rival)
    return gap


def _groups(solver, choices, policy):
    established = defaultdict(list)
    extra = defaultdict(list)
    pending = {}
    for i, h in solver.index.aliases.items():
        d = choices[i]
        if d.accepted:
            if i in solver.known:
                continue  # Already included in the ordinary flight history.
            registered = (
                d.reason == "registration"
                and policy.use_registered_histories
                and len(solver.targets[i]) == 1
            )
            independent = (
                d.reason == "history"
                and not d.supporting_alias
                and not solver.targets.get(i)
                and d.score >= policy.minimum_score + policy.minimum_margin
                and d.margin >= policy.minimum_margin
                and d.profile_adjustment >= 0
            )
            if (registered or independent) and not h.stale_timing:
                established[d.predicted_icao].append(h)
            else:
                extra[d.predicted_icao].append(h)
        elif (
            d.reason in {"no_candidate", "weak_evidence", "ambiguous"}
            and not solver.targets.get(i)
            and h.valid
            and not h.stale_timing
            and not h.mixed_categories
            and len(h.flights) >= 2
            and h.category
            and h.routes
        ):
            pending[i] = h

    return established, extra, pending


def _options(solver, choices, policy, forbidden):
    established, extra, pending = _groups(solver, choices, policy)
    if not pending:
        return
    for real, members in sorted(established.items()):
        if real not in solver.anchor_histories:
            continue
        anchor = combined_history(solver.anchor_histories[real], members)
        complete = combined_history(anchor, extra[real]) if extra[real] else anchor
        if not complete.valid:
            continue
        for i, h in pending.items():
            if (
                h.category != anchor.category
                or forbidden.get(i) == real
                or h.routes.keys().isdisjoint(anchor.routes)
                or not (e := _repair(h, anchor))
            ):
                continue
            support = adjacent_aliases(h, anchor)
            occupied = e
            if anchor is not complete:
                occupied = _repair(h, complete)
                if not occupied:
                    continue
                support &= adjacent_aliases(h, complete)
            if support:
                score = min(history_score(e), history_score(occupied))
                contact = (
                    occupied.matches == occupied.switches
                    and _touches_ordinary(h, anchor)
                    and (anchor is complete or _touches_ordinary(h, complete))
                )
                yield (
                    ModelPair(e, context(h, anchor)),
                    _Bridge(anchor, frozenset(support), score, contact),
                )


def history_bridges(
    solver: IdentitySolver,
    choices: Mapping[str, Decision],
    policy: Policy,
    profiles: Mapping[str, Profile],
    forbidden: Mapping[str, str],
    previous: Mapping[str, Assessment],
) -> dict[str, tuple[Assessment, str]]:
    """Fit one round of repairs after all earlier assignments have settled."""
    model = solver.history_model
    if not policy.use_history_anchors or model is None or not model.extended:
        return {}
    candidates = list(_options(solver, choices, policy, forbidden))
    if not candidates:
        return {}
    options = {(e.pia, e.real): b for (e, _), b in candidates}
    winners = model.assess({}, forbidden, pairs=[row for row, _ in candidates])
    proposals = {}
    slots = Counter()
    for i, best in winners.items():
        h, real = solver.index.aliases[i], best.evidence.real
        bridge = options[i, real]
        margin = _margin(best, previous.get(i))
        competing = max(
            (
                history_score(t)
                for t in solver.evidence.get(i, ())
                if t.real not in (real, forbidden.get(i)) and solver.supported(t)
            ),
            default=0,
        )
        other = choices[i]
        if other.predicted_icao != real and other.score is not None:
            competing = max(competing, other.score)
        if (
            (
                margin is not None
                and (margin <= 0 or margin < policy.minimum_model_margin)
            )
            or bridge.score < policy.minimum_score
            or bridge.score <= competing
            or bridge.score - competing < policy.minimum_margin
            or not _supported(best, policy, h, bridge)
            or (
                policy.profile_weight
                and solver.altitudes is not None
                and solver.altitudes.doubtful(h, real)
            )
            or any(
                compatibility(profiles.get(i), profiles.get(k)) < 0
                for k in (real, *bridge.support)
            )
        ):
            continue
        # Two independent insertions in the same gap can invalidate each
        # other's contacts even if their flights do not overlap.
        positions = {(real, bisect_left(bridge.anchor.starts, t)) for t in h.starts}
        proposals[i] = (best._replace(margin=margin), min(bridge.support), positions)
        slots.update(positions)
    return {
        i: (a, source)
        for i, (a, source, positions) in proposals.items()
        if all(slots[q] == 1 for q in positions)
    }
