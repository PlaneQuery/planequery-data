"""Find the best assignment of complete optional histories to fixed timelines.

Each timeline is a path through time. All observations in a proposed alias
must occur on that path or all must be skipped. One alias can participate
in at most one path. The empty assignment is always an option.
"""

from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from itertools import groupby, pairwise
from typing import NamedTuple

import numpy as np
from networkx.utils import UnionFind
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from pia.history import History, Leg

_SCALE = 1000


@dataclass(frozen=True)
class Timeline:
    anchor: History
    # The score is the prior for selecting the alias before joining flights.
    options: Mapping[str, tuple[History, float]]

    def fits(self, max_variables: int) -> bool:
        """Count assignment and edge variables before allocating the matrix."""
        if not self.options:
            return True
        remaining = max_variables - len(self.options)
        if remaining < 0:
            return False
        path = _path(self)
        for i in range(len(path)):
            for _ in _successors(path, i):
                remaining -= 1
                if remaining < 0:
                    return False
        return True


class Fit(NamedTuple):
    assignments: dict[str, str]
    gain: float


class _Run(NamedTuple):
    alias: str | None
    first: Leg | None
    last: Leg | None


def _path(timeline: Timeline) -> list[_Run]:
    """Collapse inseparable adjacent legs and add the source and sink."""
    legs = [(f, None) for f in timeline.anchor.flights]
    for alias, (h, _) in sorted(timeline.options.items()):
        legs.extend((f, alias) for f in h.flights)
    legs.sort(key=lambda v: v[0].start)
    end = _Run(None, None, None)
    result = [end]
    for key, group in groupby(legs, key=lambda v: v[1]):
        block = list(group)
        result.append(_Run(key, block[0][0], block[-1][0]))
    result.append(end)
    return result


def _successors(path: list[_Run], i: int) -> Iterator[int]:
    """Yield only edges that can connect consecutive selected runs."""
    a = path[i]
    seen = set()
    for j in range(i + 1, len(path)):
        b = path[j]
        # If we skip a run, that alias cannot be the next destination
        # at a later occurrence. Fixed runs and later runs of the
        # current alias are mandatory even when they overlap.
        if b.alias in seen:
            continue
        seen.add(b.alias)
        if (
            not a.last
            or not b.first
            or (a.last.end <= b.first.start and a.last.start < b.first.start)
        ):
            yield j
        if b.alias is None or a.alias == b.alias:
            break


class SequenceFit:
    """Maximize the change in score relative to keeping every path separate.

    Only the assignment variables are integral. For any fixed set of
    assignments the first active run must take the source's entire unit
    of flow. Inductively the next active run must take the entire unit
    from its predecessor. This forces a unique chronological traversal,
    or proves infeasibility if two selected runs overlap.
    """

    def __init__(
        self,
        timelines: Mapping[str, Timeline],
        transition: Callable[[Leg, Leg, History], float],
    ):
        self._index: dict[tuple[str, str], int] = {}
        self._offset = 0
        costs = []
        lower, upper = [], []
        rows, cols, values = [], [], []

        def constraint(terms, lo, hi):
            for var, factor in terms:
                rows.append(len(lower))
                cols.append(var)
                values.append(factor)
            lower.append(lo)
            upper.append(hi)

        # Create all binary variables first, then the continuous edge flows.
        competitors = defaultdict(list)
        for real, timeline in sorted(timelines.items()):
            if not timeline.anchor.valid:
                raise ValueError("Overlapping observations on a fixed timeline")
            for alias, (h, prior) in sorted(timeline.options.items()):
                if not h.valid:
                    raise ValueError("Overlapping observations on an optional history")
                self._index[alias, real] = len(costs)
                competitors[alias].append(len(costs))
                costs.append(-round(prior * _SCALE))
        for group in competitors.values():
            if len(group) > 1:
                constraint(((var, 1) for var in group), 0, 1)

        for real, timeline in sorted(timelines.items()):
            if not timeline.options:
                continue
            path = _path(timeline)
            standalone = defaultdict(list)
            for run in path[1:-1]:
                standalone[run.alias].append(run)
            # Only edges between runs can change. All internal transitions
            # of a run cancel in the difference of the two path scores.
            for key, blocks in standalone.items():
                separate = sum(
                    round(transition(a.last, b.first, timeline.anchor) * _SCALE)
                    for a, b in pairwise(blocks)
                )
                if key is None:
                    self._offset += separate
                else:
                    costs[self._index[key, real]] += separate

            incoming = defaultdict(list)
            for i, a in enumerate(path):
                outgoing = []
                for j in _successors(path, i):
                    b = path[j]
                    outgoing.append((len(costs), 1))
                    incoming[j].append((len(costs), 1))
                    score = (
                        transition(a.last, b.first, timeline.anchor)
                        if a.last and b.first
                        else 0
                    )
                    costs.append(-round(score * _SCALE))
                if a.alias is None:
                    if i:
                        constraint(incoming.pop(i), 1, 1)
                    if i < len(path) - 1:
                        constraint(outgoing, 1, 1)
                else:
                    active = (self._index[a.alias, real], -1)
                    # A run that overlaps the preceding fixed observation
                    # can have no incoming edges. This forces its alias off.
                    constraint([*incoming.pop(i, ()), active], 0, 0)
                    constraint([*outgoing, active], 0, 0)

        self._costs = np.array(costs, dtype=float)
        self._integral = np.arange(len(costs)) < len(self._index)
        if costs:
            matrix = coo_array(
                (np.array(values, dtype=float), (rows, cols)),
                shape=(len(lower), len(costs)),
            ).tocsc()
            self._constraints = LinearConstraint(matrix, lower, upper)

    def solve(self, without: tuple[str, str] | None = None) -> Fit | None:
        """Return a certified optimum only. Never use an incomplete margin."""
        if not self._index:
            return Fit({}, 0.0)
        upper = np.ones(len(self._costs))
        if without:
            upper[self._index[without]] = 0
        result = milp(
            self._costs,
            integrality=self._integral,
            bounds=Bounds(0, upper),
            constraints=self._constraints,
            options={"node_limit": 500, "mip_rel_gap": 0.0},
        )
        if not result.success:
            return None
        assignments = {
            i: r for (i, r), var in self._index.items() if result.x[var] > 0.5
        }
        return Fit(assignments, (round(-result.fun) - self._offset) / _SCALE)


class JointFit:
    """Fit competing timelines and score removals exactly.

    The initial assignment always uses the full model. For a removal
    only the score matters, so a tie between optima is harmless. First
    relax the constraint that an alias can go to only one aircraft.
    Each timeline then has a known optimum from screening, except the
    one affected by the removal. Their sum is an upper bound.

    If no two chosen assignments share an alias, that bound is attained.
    Otherwise, merge the groups in conflict and solve them with all
    internal constraints. Every merge reduces the number of groups.
    """

    def __init__(
        self,
        timelines: Mapping[str, Timeline],
        transition: Callable[[Leg, Leg, History], float],
        individual: Mapping[str, Fit],
    ):
        if timelines.keys() != individual.keys():
            raise ValueError("Expected one screening optimum for each timeline")
        self._timelines = timelines
        self._transition = transition
        self._joint = SequenceFit(timelines, transition)
        self._individual = {frozenset([k]): v for k, v in individual.items()}
        self._models: dict[str, SequenceFit] = {}

    def solve(self) -> Fit | None:
        return self._joint.solve()

    def _model(self, group: frozenset[str]) -> SequenceFit:
        if len(group) > 1:
            return SequenceFit({r: self._timelines[r] for r in group}, self._transition)
        # The same aircraft often needs several alternative scores.
        real = next(iter(group))
        if real not in self._models:
            self._models[real] = SequenceFit(
                {real: self._timelines[real]}, self._transition
            )
        return self._models[real]

    def gain_without(self, alias: str, real: str) -> float | None:
        without = (alias, real)
        parts = self._individual.copy()
        pending = [frozenset([real])]
        while pending:
            for group in pending:
                if len(group) == len(self._timelines):
                    return self._fallback(without)
                fit = self._model(group).solve(without if real in group else None)
                if fit is None:
                    return self._fallback(without)
                parts[group] = fit

            owners: dict[str, frozenset[str]] = {}
            conflicts = UnionFind()
            for group, fit in parts.items():
                for key in fit.assignments:
                    other = owners.setdefault(key, group)
                    if other != group:
                        conflicts.union(group, other)
            pending = []
            for conflict in conflicts.to_sets():
                pending.append(frozenset().union(*conflict))
                for key in conflict:
                    del parts[key]
        return sum(round(fit.gain * _SCALE) for fit in parts.values()) / _SCALE

    def _fallback(self, without: tuple[str, str]) -> float | None:
        # Never use a partial bound if a subproblem hit its work limit.
        result = self._joint.solve(without)
        return result.gain if result else None
