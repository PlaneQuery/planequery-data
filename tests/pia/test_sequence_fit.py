from itertools import pairwise, product
from random import Random

import pytest

from pia.history import History, Leg
from pia.sequence_fit import Fit, SequenceFit, Timeline


def history(name, slots):
    return History(
        [
            Leg(name, s, e, origin, dest, None, None, None, None, "", "A2", False)
            for s, e, origin, dest in slots
        ]
    )


def transition(a, b, anchor):
    return (5 if a.destination == b.origin else -6) - (b.start - a.end) / 100


def test_must_visit_all_blocks_of_an_alias_while_avoiding_conflicts():
    root = history("r", [(0, 2, "A", "B"), (9, 11, "A", "X")])
    a = history("a", [(2, 4, "B", "C"), (7, 9, "D", "A")])
    b = history("b", [(4, 7, "C", "D")])
    conflict = history("c", [(3, 4, "B", "C"), (8, 10, "D", "A")])
    fit = SequenceFit(
        {"r": Timeline(root, {"a": (a, -6), "b": (b, -3), "c": (conflict, 100)})},
        transition,
    )
    assert fit.solve() == Fit({"a": "r", "b": "r"}, 23.1)
    assert fit.solve(("a", "r")) == Fit({}, 0)


def exhaustive(timelines, without=None):
    candidates = {k for t in timelines.values() for k in t.options}
    domains = {
        i: [None]
        + [r for r, t in timelines.items() if i in t.options and (i, r) != without]
        for i in candidates
    }
    scores = {}
    for destination in product(*domains.values()):
        assigned = {i: r for i, r in zip(domains, destination) if r}
        value = 0
        for real, t in timelines.items():

            def score(flights, anchor=t.anchor):
                return sum(transition(a, b, anchor) for a, b in pairwise(flights))

            combined = t.anchor.flights.copy()
            value -= score(combined)
            for alias, target in assigned.items():
                if target == real:
                    h, prior = t.options[alias]
                    combined.extend(h.flights)
                    value += prior - score(h.flights)
            combined.sort(key=lambda f: f.start)
            if not History(combined).valid:
                break
            value += score(combined)
        else:
            scores[frozenset(assigned.items())] = round(value, 3)
    return scores


@pytest.mark.parametrize("seed", range(24))
def test_fit_and_forbidden_pair_match_exhaustive_history_merge(seed):
    rng = Random(seed)

    def random_history(name):
        slots = []
        for start in sorted(rng.sample(range(50), rng.randrange(1, 7))):
            end = start + rng.randrange(5)
            if not slots or slots[-1][1] <= start:
                slots.append((start, end, rng.choice("ABC"), rng.choice("ABC")))
        return history(name, slots)

    aliases = {k: random_history(k) for k in "abcde"}
    timelines = {
        r: Timeline(
            random_history(r),
            {
                i: (a, rng.randint(-10, 10))
                for i, a in aliases.items()
                if rng.random() < 0.85
            },
        )
        for r in "XY"
    }
    model = SequenceFit(timelines, transition)
    best = model.solve()
    for forbidden in [None, *best.assignments.items()]:
        result = model.solve(forbidden)
        expected = exhaustive(timelines, forbidden)
        assert expected[frozenset(result.assignments.items())] == max(expected.values())
        assert result.gain == max(expected.values())


def test_empty_optional_histories_are_a_zero_gain_solution():
    root = history("r", [(1, 2, "A", "B")])
    empty = Timeline(root, {})
    assert empty.fits(0)
    assert SequenceFit({"r": empty}, transition).solve() == Fit({}, 0)


def test_budget_counts_possible_transitions_in_each_gap():
    n = 151
    visits = {
        str(i): (history(str(i), [(4 * i + 2, 4 * i + 3, "B", "A")]), 1)
        for i in range(n)
    }
    flights = [(4 * i, 4 * i + 1, "A", "B") for i in range(n + 1)]
    separate = Timeline(history("r", flights), visits)
    together = Timeline(history("r", [flights[0], flights[-1]]), visits)
    # Each gap has three possible transitions and one choice, plus a
    # source and sink edge for the timeline.
    size = 4 * n + 2
    assert separate.fits(size)
    assert not separate.fits(size - 1)
    assert not together.fits(size)
    assert together.fits((n + 1) * (n + 2) // 2 + n + 2)
    assert not together.fits((n + 1) * (n + 2) // 2 + n + 1)


def test_overlap_and_repeated_runs_use_the_same_budget_as_the_matrix():
    root = history("r", [(0, 2, "A", "B"), (9, 11, "A", "X")])
    a = history("a", [(2, 4, "B", "C"), (7, 9, "D", "A")])
    b = history("b", [(3, 5, "B", "D")])
    timeline = Timeline(root, {"a": (a, -1), "b": (b, 3)})
    model = SequenceFit({"r": timeline}, transition)
    assert timeline.fits(len(model._costs))
    assert not timeline.fits(len(model._costs) - 1)


def test_incomplete_solution_cannot_be_used_for_a_margin(monkeypatch):
    root = history("r", [(1, 2, "A", "B")])
    a = history("a", [(2, 3, "B", "C")])
    model = SequenceFit({"r": Timeline(root, {"a": (a, 1)})}, transition)
    from scipy.optimize import OptimizeResult

    monkeypatch.setattr(
        "pia.sequence_fit.milp",
        lambda *a, **k: OptimizeResult(success=False, x=[1], fun=-10),
    )
    assert model.solve() is None
