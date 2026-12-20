import polars as pl
import pytest

from scripts.pia.validate_registrations import (
    fold_results,
    held_results,
    mask,
    partition,
    references_with_peers,
)


def test_balance_without_using_labels_or_input_order():
    aliases = {f"p{k}" for k in range(22)}
    groups = partition(aliases, 5)
    assert list(map(len, groups)) == [5, 5, 4, 4, 4]
    assert set.union(*groups) == aliases
    assert partition({"a", "b", "c", "d"}, 2) == [{"d", "b"}, {"a", "c"}]
    for count in [1, 23]:
        with pytest.raises(ValueError):
            partition(aliases, count)


def test_remove_each_held_registration_from_all_three_inputs():
    flights = pl.DataFrame(
        {
            "icao": ["p1", "p1", "p1", "p2"],
            "callsign": ["N123", " nAa123 ", " abc12 ", "N456"],
        }
    )
    calls = flights.rename({"icao": "pia_icao"})
    plans = pl.DataFrame(
        {"pia_icao": ["p1", "p2", "p3"], "registration": ["N123", "N456", "N789"]}
    )
    rows, radio, filings = mask(flights, calls, plans, {"p1", "p3"})
    assert rows["callsign"].to_list() == ["", "", "ABC12", "N456"]
    assert radio.rows() == [("p1", "ABC12"), ("p2", "N456")]
    assert filings.rows() == [("p2", "N456")]
    assert flights["callsign"][0] == "N123"


def test_fold_scoring_keeps_abstentions_and_rejects_leaks_and_omissions():
    rows = pl.DataFrame(
        {
            "pia_icao": ["p1", "p2", "p3"],
            "registration_candidates": [0, 1, 0],
            "accepted": [False, True, True],
        }
    )
    assert held_results(rows, {"p1", "p3"})["accepted"].to_list() == [False, True]
    with pytest.raises(ValueError, match="registration"):
        held_results(rows, {"p2"})
    with pytest.raises(ValueError, match="one decision"):
        held_results(rows, {"p4"})
    with pytest.raises(ValueError, match="one decision"):
        held_results(pl.concat([rows, rows]), {"p1"})


def test_compare_same_targets_after_conservative_filtering():
    rows = pl.DataFrame(
        {
            "pia_icao": ["a", "b", "c", "d"],
            "predicted_icao": ["w", "x", "y", "z"],
            "registration_candidates": [0, 0, 0, 1],
            "accepted": [True, True, False, True],
        }
    )

    class Solver:
        strict = rows.with_columns(accepted=pl.Series([False, True, False, True]))

        def resolve(self, policy=None, profiles=None):
            assert profiles == {"x": 1}
            if policy is None:
                return rows
            assert policy.conservative and policy.reject_registration_conflicts
            return self.strict.reverse()

    solver = Solver()
    held = {"a", "b", "c"}
    result = fold_results(solver, {"x": 1}, held)
    assert result["accepted"].to_list() == [True, True, False]
    assert result["uncontested"].to_list() == [False, True, False]
    solver.strict = solver.strict.with_columns(predicted_icao=pl.lit("y"))
    with pytest.raises(ValueError, match="new assignment"):
        fold_results(solver, {"x": 1}, held)


def test_peers_in_one_fold_cannot_supply_each_other_with_registrations():
    groups = [{"a", "b", "c"}, {"d", "e"}, {"f", "g"}]
    labels = {"a": "x", "b": "x", "c": "y", "d": "y", "e": "z", "g": "y"}
    assert references_with_peers(groups, labels) == {"c": "y", "d": "y", "g": "y"}
