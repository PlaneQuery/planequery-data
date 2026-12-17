"""Compare joint history scores and margins against exhaustive assignments."""

import random
from itertools import combinations, product

import pytest

from pia.assignment import joint_margins


@pytest.mark.parametrize("seed", range(80))
def test_joint_margins_match_enumeration(seed):
    rng = random.Random(seed)
    aliases = list("pqrst")
    gains = {
        p: {r: rng.randint(0, 20) / 4 for r in "xyz" if rng.random() < 0.7}
        for p in aliases
    }
    conflicts = {
        (a, b)
        for a, b in combinations(aliases, 2)
        if gains[a].keys() & gains[b].keys() and rng.random() < 0.5
    }
    results = joint_margins(gains, lambda a, b: (a, b) in conflicts)
    assert results.keys() == {p for pair in conflicts for p in pair}
    covers = []
    for targets in product(*([None, *gains[p]] for p in aliases)):
        cover = dict(zip(aliases, targets))
        if any(cover[a] and cover[a] == cover[b] for a, b in conflicts):
            continue
        score = sum(gains[p].get(cover[p], 0) for p in aliases)
        covers.append((score, cover))
    best = max(s for s, _ in covers)
    assert any(
        s == best and all(cover[p] == r for p, (r, _) in results.items())
        for s, cover in covers
    )
    for p, (r, loss) in results.items():
        if r:
            assert best - max(s for s, cover in covers if cover[p] != r) == loss
        else:
            assert loss == 0


def test_same_anchor_can_serve_two_nonoverlapping_aliases():
    scores = {"early": {"x": 9}, "middle": {"x": 10}, "late": {"x": 8}}
    result = joint_margins(scores, lambda a, b: "middle" in {a, b})
    assert result == {"early": ("x", 7), "middle": (None, 0), "late": ("x", 7)}
