"""Select witnesses before considering any additional assignment.

Membership in a fleet only nominates an aircraft for a group of physical
conflict checks. Using one history to establish another directly requires
stronger standalone support.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from pia.history import Evidence, History
from pia.scoring import Decision, Policy

MIN_ANCHOR_SCORE = 17
_MIN_FLEET_SCORE = 12

Group = Mapping[str, tuple[Evidence, str | None]]


def unsupported(accepted: set[str], required: Mapping[str, str]) -> set[str]:
    """Find accepted aliases that lost a required witness, including indirectly.

    A pair can confirm two different aircraft. Keep mutual evidence while
    both members survive and propagate a withdrawal through the whole chain.
    """
    dependents = defaultdict(list)
    for alias, source in required.items():
        if alias in accepted:
            dependents[source].append(alias)
    pending = list(dependents.keys() - accepted)
    lost = set()
    while pending:
        for alias in dependents.pop(pending.pop(), ()):
            lost.add(alias)
            pending.append(alias)
    return lost


def withdraw_unsupported(choices: Mapping[str, Decision]) -> None:
    accepted = {i for i, d in choices.items() if d.accepted}
    required = {
        i: d.supporting_alias
        for i, d in choices.items()
        if d.supporting_alias and d.reason != "known"
    }
    for i in unsupported(accepted, required):
        choices[i].reason = "conflicting_support"


class Confirmations:
    """Collect independent proposals and groups that must succeed together.

    Two checks can share a member. Keep their original groups intact, even
    when they use the same method. Flattening first can hide a disagreement
    or give one group credit for a member supported only by another.
    """

    def __init__(self):
        self._groups: list[tuple[str, Group]] = []

    def independent(self, method: str, proposals: Group) -> None:
        self.together(method, ({i: v} for i, v in proposals.items()))

    def together(self, method: str, groups: Iterable[Group]) -> None:
        self._groups.extend((method, group) for group in groups)

    def supported(
        self, excluded: Iterable[str] = ()
    ) -> dict[str, tuple[str, Evidence, str | None]]:
        """Withhold disputes. Keep an alternative only if its whole group survives."""
        blocked = set(excluded)
        targets = {}
        for _, group in self._groups:
            for i, (e, _) in group.items():
                if e.implausible_switch or targets.setdefault(i, e.real) != e.real:
                    blocked.add(i)
        result = {}
        for method, group in self._groups:
            if blocked.isdisjoint(group):
                for i, (e, source) in group.items():
                    result.setdefault(i, (method, e, source))
        return result


def retain(e: Evidence, score: float) -> bool:
    """Keep only ordinary histories which might be needed for a later check."""
    if e.stale_timing or not e.shared_routes or e.matches * 2 < e.switches:
        return False
    if score >= MIN_ANCHOR_SCORE:
        return e.shared_airports >= 3 or (e.shared_airports >= 2 and e.matches >= 4)
    return (
        score >= _MIN_FLEET_SCORE
        and e.shared_routes >= 3
        and e.shared_airports >= 4
        and e.matches >= 2
        and e.switches - e.matches <= 1
    )


@dataclass
class Witnesses:
    direct: dict[str, str] = field(default_factory=dict)
    plans: dict[str, str] = field(default_factory=dict)
    rotations: dict[str, str] = field(default_factory=dict)
    neighbors: dict[str, str] = field(default_factory=dict)
    fleet: dict[str, str] = field(default_factory=dict)
    registrations: dict[str, str] = field(default_factory=dict)
    histories: dict[str, str] = field(default_factory=dict)
    round_trips: dict[str, str] = field(default_factory=dict)
    returns: dict[str, str] = field(default_factory=dict)


def witnesses(
    choices: Mapping[str, Decision],
    aliases: Mapping[str, History],
    targets: Mapping[str, set[str]],
    sources: Mapping[str, dict[str, set[str]]],
    policy: Policy,
) -> Witnesses:
    result = Witnesses()
    for i, d in choices.items():
        if not d.accepted or i not in aliases or aliases[i].stale_timing:
            continue
        real = d.predicted_icao
        if (
            policy.use_registered_histories
            and d.reason == "registration"
            and len(targets[i]) == 1
        ):
            result.registrations[i] = real
        if (
            d.reason == "registration"
            and policy.use_registered_histories
            and ({"flight_plan", "callsign"} & sources.get(i, {}).keys())
        ):
            result.plans[i] = real
            result.neighbors[i] = real
            if len(targets[i]) == 1:
                result.direct[i] = result.fleet[i] = real
            continue
        if d.reason != "history" or not policy.use_history_anchors or targets.get(i):
            continue

        # An independently observed return to the ordinary address can
        # corroborate a stop, but only with a second such history.
        if (
            not d.supporting_alias
            and d.matches == d.switches >= 2
            and d.shared_routes >= 3
            and d.profile_adjustment >= 1
            and d.score >= policy.minimum_score
            and d.margin >= policy.minimum_margin
        ):
            result.round_trips[i] = real
        if d.margin < 2 * policy.minimum_margin:
            continue

        if (
            not d.supporting_alias
            and d.matches == d.switches == 2
            and d.shared_routes
            and d.profile_adjustment >= 1
            and d.score >= policy.minimum_score
            and d.margin >= 3 * policy.minimum_margin
        ):
            result.returns[i] = real

        corroborated = (
            d.matches >= 1
            and (d.matches >= 2 or d.shared_routes >= 6)
            and d.shared_routes >= 2
            and d.score >= policy.minimum_score + policy.minimum_margin
        )
        if d.supporting_alias:
            if corroborated:
                result.rotations[i] = d.supporting_alias
            continue
        if corroborated:
            result.plans[i] = real
        score = d.score - d.profile_adjustment
        if score >= MIN_ANCHOR_SCORE and d.matches >= 3 and d.shared_routes:
            result.histories[i] = real
        # Even one repeated route can help when there have been enough
        # address changes and all the boundaries match.
        repeated = (
            d.matches == d.switches
            and d.matches >= 4
            and d.shared_routes >= 1
            and d.shared_airports >= 2
        )
        if score >= MIN_ANCHOR_SCORE and (corroborated or repeated):
            result.neighbors[i] = real
        if (
            score >= _MIN_FLEET_SCORE
            and d.profile_adjustment >= 1
            and d.matches >= 2
            and d.switches - d.matches <= 1
            and d.shared_routes >= 3
            and d.shared_airports >= 4
        ):
            result.fleet[i] = real

    # Only one hop, even if the caller's input order happens to put a
    # second rotation immediately after its parent.
    result.neighbors.update(
        {
            i: result.neighbors[parent]
            for i, parent in result.rotations.items()
            if result.neighbors.get(parent) == choices[i].predicted_icao
        }
    )
    return result
