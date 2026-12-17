"""Resolve competition for the same aircraft across overlapping PIA histories."""

from collections import defaultdict
from collections.abc import Callable
from itertools import combinations

import networkx as nx
from ortools.sat.python import cp_model

# CP-SAT optimizes integer costs. Keep sub-millipoint differences while
# treating numerical noise as a tie.
_SCALE = 1_000_000


def _optimum(solver, model, objective) -> int:
    if solver.solve(model) != cp_model.OPTIMAL:
        raise RuntimeError("Could not optimize competing alias histories")
    return solver.value(objective)


def joint_margins(
    gains: dict[str, dict[str, float]], overlap: Callable[[str, str], bool]
) -> dict[str, tuple[str | None, float]]:
    """Find the best compatible assignments and the loss from forbidding each.

    Gains are relative to abstaining. An aircraft can fly under multiple
    aliases, provided their occupied intervals never intersect. Only return
    decisions for aliases in a contested component. The other independent
    decisions already have exact local margins.
    """
    by_target = defaultdict(list)
    for alias, options in gains.items():
        for real in options:
            by_target[real].append(alias)
    conflicts = nx.Graph()
    for real, aliases in by_target.items():
        for a, b in combinations(aliases, 2):
            if not conflicts.has_edge(a, b):
                if not overlap(a, b):
                    continue
                conflicts.add_edge(a, b, targets=[])
            conflicts[a][b]["targets"].append(real)

    result = {}
    for group in nx.connected_components(conflicts):
        model = cp_model.CpModel()
        assigned = {}
        for alias in sorted(group):
            choices = []
            for real in sorted(gains[alias]):
                x = model.new_bool_var("")
                assigned[alias, real] = x
                choices.append(x)
            model.add_at_most_one(choices)
            result[alias] = (None, 0.0)
        for a, b, targets in conflicts.edges(group, data="targets"):
            for real in targets:
                model.add_at_most_one(assigned[a, real], assigned[b, real])
        objective = sum(
            round(gains[a][r] * _SCALE) * x for (a, r), x in assigned.items()
        )
        model.maximize(objective)
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1

        best = _optimum(solver, model, objective)
        selected = [key for key, x in assigned.items() if solver.value(x)]
        for alias, real in selected:
            model.add_assumption(~assigned[alias, real])
            cost = best - _optimum(solver, model, objective)
            model.clear_assumptions()
            result[alias] = real, cost / _SCALE
    return result
