"""Check short gaps between flight histories using equipment and route evidence.

A shared route alone cannot place an aircraft at a particular airport.
Check whether each missing flight could have used an observed route, then
look for a unique, self-identified counterpart with independent measurements.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from typing import TYPE_CHECKING, NamedTuple

from pia.equipment import compatibility
from pia.history import _HOUR_MS, Evidence, History, Leg, _designator, _distance
from pia.registration_days import self_identified
from pia.scoring import Decision

if TYPE_CHECKING:
    from pia.solver import IdentitySolver

_MAX_HOURS = 21 * 24
_MIN_SCORE = 2


def _connects(first: Leg, next_leg: Leg, a: History, h: History) -> bool:
    start, end = first.destination, next_leg.origin
    if not start or not end:
        return False
    km = _distance(first, next_leg)
    if start == end:
        return km <= 15
    route = tuple(sorted((start, end)))
    # Allow 18 minutes for ground time, plus enough time to fly the gap.
    hours = (next_leg.start - first.end) / _HOUR_MS
    speed = 650 if a.category == "A1" else 1000
    return hours > 0.3 + km / speed and (route in a.routes or route in h.routes)


def bridges_gap(a: History, h: History, e: Evidence) -> bool:
    """Keep rivals even if they match only one route or both boundaries."""
    if (
        e.switches != 2
        or e.pia_flights < 3
        or e.longest_hours > 2 * _MAX_HOURS
        or not e.shared_routes
        or (e.shared_routes < 3 and not (e.matches and e.same_base))
        or e.implausible_switch
        or e.stale_timing
        or a.category != h.category
        or a.category not in {"A1", "A2", "A3", "A7"}
        or a.mixed_categories
        or h.mixed_categories
        or e.speed_difference > 0.1
        or not a.speeds
        or not h.speeds
    ):
        return False
    k = bisect_left(h.starts, a.starts[0])
    return (
        0 < k < len(h.flights)
        and a.flights[-1].end <= h.starts[k]
        and _connects(h.flights[k - 1], a.flights[0], a, h)
        and _connects(a.flights[-1], h.flights[k], a, h)
    )


def _at_base(a: History, h: History, e: Evidence) -> bool:
    """Keep plausible competitors even if their flight IDs are missing."""
    if (
        e.switches != 1
        or e.matches != 1
        or not e.same_base
        or e.longest_hours > _MAX_HOURS
        or e.pia_flights < 10
        or not 3 <= e.real_flights <= 19
        or h.flights[-1].end > a.starts[0]
        or a.category != h.category
        or a.category not in {"A1", "A2", "A3", "A7"}
    ):
        return False
    base = a.base
    return (
        base is not None
        and base == a.flights[0].origin == h.flights[-1].destination
        and a.airports[base] >= e.pia_flights
        and h.airports[base] >= e.real_flights
        and _distance(h.flights[-1], a.flights[0]) <= 5
    )


def _stable_service(h: History, dates: int) -> str | None:
    call = h.flights[0].callsign
    if (
        h.callsigns == {call}
        and call in h.specific
        and len(h.callsign_days[call]) >= dates
        and all(f.callsign == call and f.category == h.category for f in h.flights)
    ):
        return _designator(call)
    return None


def _changed_number(a: History, h: History, e: Evidence) -> str | None:
    """Two different, persistent numbers in the same service at one base."""
    if (
        h.flights[0].origin != a.base
        or e.shared_callsigns
        or e.longest_hours > 14 * 24
        or _distance(h.flights[-1], a.flights[0]) > 1
        or e.speed_difference > 0.1
    ):
        return None
    service = _stable_service(h, 3)
    if service and _stable_service(a, 10) == service:
        return a.flights[0].callsign
    return None


class Candidate(NamedTuple):
    evidence: Evidence
    routes: frozenset[tuple[str, str]]
    new_number: str | None = None


class RouteGaps:
    def __init__(self):
        self.users = Counter()
        self.options: list[Candidate] = []
        self.at_base: list[Candidate] = []

    def observe(self, a: History, h: History, e: Evidence):
        if _at_base(a, h, e):
            self.at_base.append(Candidate(e, frozenset(), _changed_number(a, h, e)))
            return
        if not bridges_gap(a, h, e):
            return
        # A missing leg can hide the only use of a route or push the next
        # observation past the time limit. Keep those rivals for vetoes.
        routes = frozenset()
        if (
            e.matches == 1
            and e.shared_routes >= 2
            and e.longest_hours <= _MAX_HOURS
            and self_identified(h)
        ):
            routes = frozenset(a.routes.keys() & h.routes.keys())
        self.options.append(Candidate(e, routes))

    def resolve(
        self, solver: IdentitySolver, choices, policy, profiles, forbidden, winners
    ) -> None:
        if getattr(solver.history_model, "signatures", None) is None:
            return
        if any(x.routes for x in self.options):
            self._choose(
                self.options, solver, choices, policy, profiles, forbidden, winners
            )
        if any(x.new_number for x in self.at_base):
            self._choose(
                self.at_base, solver, choices, policy, profiles, forbidden, winners
            )

    def _choose(self, options, solver, choices, policy, profiles, forbidden, winners):
        signatures = solver.history_model.signatures
        measurements = signatures.measurements
        scores = signatures.scores([x.evidence for x in options])
        # Apply competition before removing occupied, forbidden or poorly
        # identified aircraft. A removal must never promote a runner-up.
        qualified = [
            (x, float(score))
            for x, score in zip(options, scores, strict=True)
            if score >= _MIN_SCORE - 1
            and measurements.days(x.evidence.pia) >= 3
            and measurements.days(x.evidence.real) >= 3
        ]
        targets = Counter(x.evidence.real for x, _ in qualified)
        aliases = Counter(x.evidence.pia for x, _ in qualified)
        used = {d.predicted_icao for d in choices.values() if d.accepted}
        for (e, routes, call), score in qualified:
            i, j = e.pia, e.real
            if call:
                if (
                    measurements.days(i) < 10
                    or solver.index.by_callsign.get(call) != {i}
                    or solver.index.ordinary_by_callsign.get(call)
                ):
                    continue
            elif not any(0 < self.users[r] <= 10 for r in routes):
                continue
            if (
                aliases[i] != 1
                or targets[j] != 1
                or j in used
                or j in solver.seed_legs
                or j == forbidden.get(i)
                or solver.targets.get(i)
                or choices[i].reason
                not in {"weak_evidence", "no_candidate", "ambiguous"}
                or score < max(_MIN_SCORE, policy.minimum_model_score)
                or solver._unreliable_history(e)
                or compatibility(profiles.get(i), profiles.get(j)) < 0
                or (
                    solver.altitudes
                    and solver.altitudes.doubtful(solver.index.aliases[i], j)
                )
            ):
                continue
            best = winners.get(i)
            if best and best.evidence.real != j and best.score >= 2:
                continue
            choices[i] = Decision(
                predicted_icao=j,
                reason="service_change" if call else "route_gap",
                score=score,
                switches=e.switches,
                matches=e.matches,
                shared_airports=e.shared_airports,
                shared_routes=e.shared_routes,
                shared_callsigns=e.shared_callsigns,
                joint=True,
            )
