from collections import Counter

import pytest

from scripts.pia.audit_dependencies import compare


def test_withholding_one_lookup_counts_changes_to_other_aliases_separately():
    original = {"a": "x", "b": "x", "c": "y", "d": "z"}
    calls = Counter()

    def solve(block):
        key = next(iter(block), None)
        calls[key] += 1
        assert block == ({} if key is None else {key: original[key]})
        if key == "a":
            # Two losses, only one affecting another target. The focal
            # alias gets a substitute, another changes and e is new.
            return {"a": "w", "c": "z", "e": "x", "outside": "x"}
        if key == "c":
            return {"a": "x", "d": "z"}
        return {a: j for a, j in original.items() if a != key}

    rows, summary = compare(set("abcde"), original, solve)
    assert calls == {None: 2, **dict.fromkeys(original, 1)}
    assert rows["pia_icao"].to_list() == list("abcd")
    assert rows["aliases_with_same_target"].to_list() == [2, 2, 1, 1]
    assert rows["substitute_when_blocked"].to_list() == [True, False, False, False]
    assert rows["other_lookups_lost"].to_list() == [2, 0, 1, 0]
    assert rows["other_targets_affected_by_loss"].to_list() == [1, 0, 1, 0]
    assert rows["other_lookups_changed"].to_list() == [1, 0, 0, 0]
    assert rows["new_lookups"].to_list() == [1, 0, 0, 0]
    assert rows["lost_in_other_runs"].to_list() == [0, 2, 0, 1]
    assert rows["changed_in_other_runs"].to_list() == [0, 0, 1, 0]
    assert summary == {
        "lookups": 4,
        "substituted_when_blocked": 1,
        "runs_losing_other_lookups": 2,
        "runs_with_losses_on_other_targets": 2,
        "runs_changing_other_lookups": 1,
        "runs_gaining_lookups": 1,
        "most_other_lookups_lost": 2,
        "distinct_lookups_lost_in_other_runs": 2,
        "distinct_lookups_changed_in_other_runs": 1,
    }


def test_empty_lookup_list_has_complete_zero_report():
    rows, counts = compare({"a"}, {}, lambda _: {"outside": "x"})
    assert rows.is_empty() and "pia_icao" in rows
    assert not any(counts.values())


def test_before_and_after_sanity_checks_and_exclusion():
    original = {"a": "x"}
    with pytest.raises(ValueError, match="baseline"):
        compare({"a"}, original, lambda _: {})
    with pytest.raises(ValueError, match="survived"):
        compare({"a"}, original, lambda _: original)
    trials = iter([original, {}, {}])
    with pytest.raises(ValueError, match="changed"):
        compare({"a"}, original, lambda _: next(trials))
