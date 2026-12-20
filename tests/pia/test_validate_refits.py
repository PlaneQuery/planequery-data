import polars as pl
import pytest

from scripts.pia import validate_refits as audit


def test_count_repeated_errors_even_if_two_aliases_point_to_the_same_aircraft():
    truth = {"a": "x", "b": "y", "c": "z", "d": "t", "e": "p"}
    baseline = {"a": "x", "b": "x", "c": "z", "d": "t"}
    first = {"a": "x", "b": "x", "c": "z", "d": "t", "e": "p"}
    second = {"b": "x", "c": "y", "d": "t"}
    result = audit.score(truth, baseline, [first, second])
    assert result["cases"] == 5
    assert result["switched"] == 1
    assert result["baseline"] == {"correct": 3, "wrong": 1, "assigned": 4}
    assert result["refits"][0]["assigned"] == 5
    assert result["without_switches"] == {
        "1": {"correct": 2, "wrong": 1, "assigned": 3},
        "2": {"correct": 1, "wrong": 1, "assigned": 2},
    }
    with pytest.raises(ValueError, match="refit"):
        audit.score(truth, baseline, [])
    with pytest.raises(ValueError, match="Unexpected"):
        audit.score(truth, baseline, [{"extra": "x"}])


def test_refits_need_the_original_single_address_masks_and_distinct_models():
    codes = ["a00007", "a00001"]
    original = ["model1", "sig1"]
    weights = [original, ["model2", "sig2"]]
    report = {
        "model_sha256": original,
        "all": {"cases": 2},
        "selection_sha256": audit.selection_digest(codes),
        "conservative": True,
        "use_register": True,
        "reject_registration_conflicts": True,
    }
    audit._check(report, codes[::-1], weights)
    for invalid in (codes[:1], [codes[0], None], ["a", "a"], ["a", "b"]):
        with pytest.raises(ValueError, match="selection"):
            audit._check(report, invalid, weights)
    for option in ("calendar", "keep_services", "multiple", "keep_broadcasts"):
        with pytest.raises(ValueError, match="hidden"):
            audit._check({**report, option: True}, codes, weights)
    for invalid in (
        weights[:1],
        weights[::-1],
        [original, original],
        [original, ["x"]],
    ):
        with pytest.raises(ValueError, match="baseline|weights"):
            audit._check(report, codes, invalid)


def test_resample_only_the_profiles_requested_by_each_model(monkeypatch):
    requested = []

    class Solver:
        def resolve(self, policy, profiles):
            assert policy.conservative and policy.reject_registration_conflicts
            requested.append((self.history_model, set(profiles)))
            return pl.DataFrame(
                {"pia_icao": ["masked"], "predicted_icao": ["real"], "accepted": [True]}
            )

    def request(prepared, ids, days):
        assert ids == {"first", "second"}
        return pl.DataFrame({"day": [2, 1], "icao": sorted(ids)})

    def selected(masked, truth, ids, days):
        assert ids == {"first", "second", "masked", "real"}
        return pl.DataFrame({"day": [1], "icao": ["masked"], "physical": ["real"]})

    monkeypatch.setattr(audit, "trace_dates", lambda *_: {1, 2})
    monkeypatch.setattr(
        audit, "profile_ids", lambda solver: {"masked", "real", solver.history_model}
    )
    monkeypatch.setattr(audit, "profile_requests", request)
    monkeypatch.setattr(audit, "masked_requests", selected)
    monkeypatch.setattr(
        audit, "sample_profiles", lambda rows, *_: dict.fromkeys(rows["icao"], True)
    )
    truth = {"masked": "real"}
    results = audit._predict(
        Solver(), ["first", "second"], None, None, truth, None, None
    )
    assert requested == [
        ("first", {"first", "masked"}),
        ("second", {"second", "masked"}),
    ]
    assert results == [truth, truth]
