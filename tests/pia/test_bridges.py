from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import pytest

from pia.bridges import _margin, history_bridges
from pia.history import History, Leg
from pia.history_model import Assessment
from pia.solver import Decision, Policy


def _legs(code, hour, route):
    sites = {"A": (1, 1), "B": (1, 4), "C": (4, 4), "D": (4, 1)}
    for n, (a, b) in enumerate(pairwise(route)):
        start = (hour + n * 2) * 3_600_000
        yield Leg(
            code,
            start,
            start + 3_600_000,
            a,
            b,
            *sites[a],
            *sites[b],
            "ABC81",
            "A2",
            True,
        )


class _Model:
    extended = True
    score = 5
    signal = 0

    def assess(self, evidence, forbidden, *, pairs):
        # Exercise both rankings without relying on a particular fitted model.
        assert not evidence
        assert all(not e.shared_callsigns for e, _ in pairs)
        return {e.pia: Assessment(e, self.score, None, self.signal) for e, _ in pairs}


def _case():
    aliases = {
        "prior": History(list(_legs("prior", 36, "AB"))),
        "new": History(list(_legs("new", 44, "BCD"))),
    }
    root = History([*_legs("root", 0, "ABCDABCDA"), *_legs("root", 68, "DABCDA")])
    choices = {
        "prior": Decision("root", "history", score=24, margin=10),
        "new": Decision(),
    }
    solver = SimpleNamespace(
        index=SimpleNamespace(aliases=aliases),
        history_model=_Model(),
        targets={},
        known={},
        anchor_histories={"root": root},
        evidence={},
        supported=lambda e: True,
        altitudes=None,
        previous={},
    )
    return solver, choices


def _match(solver, choices, *, policy=None, forbidden=None):
    return history_bridges(
        solver, choices, policy or Policy(), {}, forbidden or {}, solver.previous
    )


def test_missing_trip_needs_an_independent_predecessor_and_an_ordinary_return():
    solver, choices = _case()
    best, prior = _match(solver, choices)["new"]
    assert prior == "prior"
    assert best.evidence.real == "root"
    assert best.evidence.matches == best.evidence.switches == 2
    assert best.evidence.breaks == 1
    assert not choices["new"].accepted
    assert not _match(solver, choices, forbidden={"new": "root"})
    assert not _match(solver, choices, policy=Policy(use_history_anchors=False))
    assert not _match(solver, choices, policy=Policy(minimum_score=100))
    choices["prior"].supporting_alias = "parent"
    assert not _match(solver, choices)
    choices["prior"] = Decision("root", "registration")
    solver.targets["prior"] = {"root"}
    assert _match(solver, choices)
    assert not _match(solver, choices, policy=Policy(use_registered_histories=False))
    solver.targets["new"] = {"different"}
    assert not _match(solver, choices)


def test_two_candidates_cannot_both_repair_the_same_gap():
    solver, choices = _case()
    solver.index.aliases["other"] = History(list(_legs("other", 55, "BCD")))
    choices["other"] = Decision()
    assert not _match(solver, choices)
    choices["other"] = Decision("root", "sequence")
    assert not _match(solver, choices)


def test_unmeasured_change_between_aliases_alone_is_insufficient():
    solver, choices = _case()
    solver.index.aliases["prior"] = History(
        [*_legs("prior", 36, "AB"), *_legs("prior", 55, "DA")]
    )
    assert not _match(solver, choices)
    solver.history_model.signal = 2
    assert _match(solver, choices)


@pytest.mark.parametrize("score, signal", [(4, -1), (2.5, 0), (3, 1)])
def test_bridge_score_and_measurements_must_both_support_the_match(score, signal):
    solver, choices = _case()
    solver.history_model.score = score
    solver.history_model.signal = signal
    assert not _match(solver, choices)


def test_ordinary_rivals_still_compete_with_a_bridge():
    solver, choices = _case()
    best, _ = _match(solver, choices)["new"]
    rival = replace(best.evidence, real="rival")
    runner = Assessment(rival, 4, 5)
    assert _margin(best, runner) == 1
    assert _margin(best, best._replace(margin=6)) == 6
    assert _margin(best._replace(margin=3), best) == 3
    solver.previous = {"new": runner}
    assert not _match(solver, choices)
    solver.previous = {}
    solver.evidence["new"] = [rival]
    assert not _match(solver, choices)
