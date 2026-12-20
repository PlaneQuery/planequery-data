import polars as pl
import pytest

from scripts.pia.validate_absence import conceal, count


def flights():
    return pl.DataFrame(
        {
            "icao": ["a00003", "a00002", "a00003"],
            "pia": [False] * 3,
            "ladd": [True] * 3,
            "registration": ["N1", "N2", "N1"],
            "callsign": ["N1", "JTX43", "JTX44"],
            "aircraft_type": ["TST1"] * 3,
        }
    )


def test_whole_history_mask_keeps_only_explicitly_requested_services():
    source = flights()
    ids = ["a00003", "a00002"]
    masked, labels = conceal(source, ids)
    assert masked["icao"].to_list() == ["masked1", "masked0", "masked1"]
    assert masked["pia"].all() and not masked["ladd"].any()
    for column in ("registration", "aircraft_type", "callsign"):
        assert masked[column].to_list() == [""] * 3
    assert labels.rows() == [("masked0", "a00002"), ("masked1", "a00003")]
    services, same = conceal(source, ids[::-1], keep_services=True)
    assert labels.equals(same)
    assert services["callsign"].to_list() == ["", "JTX43", "JTX44"]
    assert services.drop("callsign").equals(masked.drop("callsign"))


def test_reject_incomplete_or_contaminated_cohorts():
    source = flights()
    ids = ["a00003", "a00002"]
    for selection in ([], ids[:1], ids * 2, [*ids, "a00004"]):
        with pytest.raises(ValueError):
            conceal(source, selection)
    with pytest.raises(ValueError, match="ordinary"):
        conceal(source.with_columns(pia=pl.lit(True)), ids)


def test_count_separates_substitutes_from_abstentions():
    labels = pl.DataFrame({"pia_icao": ["x", "y", "z"], "real": ["a", "b", "c"]})
    decisions = pl.DataFrame(
        {
            "pia_icao": ["y", "z", "x"],
            "predicted_icao": ["other", "c", "other"],
            "accepted": [False, True, True],
            "reason": ["weak_evidence", "registration", "history"],
        }
    )
    assert count(labels, decisions) == {
        "cases": 3,
        "abstained": 1,
        "correct": 1,
        "substitutes": 1,
        "substitutes_by_method": {"history": 1},
    }
    with pytest.raises(ValueError, match="each"):
        count(labels, decisions.head(2))
    with pytest.raises(ValueError, match="each"):
        count(pl.concat([labels, labels]), decisions)
    with pytest.raises(ValueError, match="missing"):
        count(labels, decisions.with_columns(predicted_icao=pl.lit(None)))
