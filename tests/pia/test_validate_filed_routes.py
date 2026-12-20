from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from pia.local import prepared_parts
from pia.signatures import split_days
from scripts.pia.validate_filed_routes import alias_days, compare, sample, stage


def pool(path):
    first = datetime(2025, 12, 31, 23, tzinfo=UTC)

    def leg(icao, call, hours):
        start = first + timedelta(hours=hours)
        return (icao, call, start, start + timedelta(hours=2), True, False, "secret")

    frame = pl.DataFrame(
        [
            leg("b", " abc2 ", 3),
            leg("a", "ABC1", -24),
            leg("a", "ABC1", 0),
            leg("a", "N1", 5),
            leg("c", "XYZ4", 0),
        ],
        schema=[
            "icao",
            "callsign",
            "takeoff_time",
            "landing_time",
            "ladd",
            "pia",
            "owner",
        ],
        orient="row",
    )
    (path / "parts").mkdir(parents=True)
    frame.write_parquet(path / "parts" / "part=0.parquet")
    (path / "manifest.json").write_text('{"partitions":["part=0.parquet"]}')


def test_no_measurements_from_hidden_or_shared_dates(tmp_path):
    pool(tmp_path)
    raw, labels = sample(tmp_path, ("ABC",), date(2026, 1, 1))
    # The first service leg straddles midnight. Its first day also has a
    # pre-window arrival and its last day contains another ordinary flight.
    days = alias_days(raw, labels)
    assert days.rows() == [
        ("masked1", datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC))
    ]
    observations = pl.DataFrame(
        {
            "icao": ["a", "a", "b"],
            "day": [date(2025, 12, 31), date(2026, 1, 1), date(2026, 1, 1)],
        }
    )
    assert split_days(observations, days, labels).rows() == [
        ("masked1", date(2026, 1, 1))
    ]


def test_surviving_side_of_midnight_keeps_its_measurements(tmp_path):
    pool(tmp_path)
    raw, labels = sample(tmp_path, ("ABC",), date(2026, 1, 1))
    without_n = raw.filter(pl.col("callsign") != "N1")
    days = alias_days(without_n, labels)
    assert days.sort("icao").select("icao", "takeoff_time").rows() == [
        ("masked0", datetime(2026, 1, 1, tzinfo=UTC)),
        ("masked1", datetime(2026, 1, 1, tzinfo=UTC)),
    ]


def test_whole_service_and_cross_midnight_landings(tmp_path):
    pool(tmp_path)
    masked, labels = sample(tmp_path, ("ABC",), date(2026, 1, 1))
    assert labels.rows() == [("masked0", "a"), ("masked1", "b")]
    assert masked.filter("pia").select("icao", "callsign", "ladd", "owner").sort(
        "icao"
    ).rows() == [
        ("masked0", "ABC1", False, ""),
        ("masked1", "ABC2", False, ""),
    ]
    assert masked.filter(~pl.col("pia"))["callsign"].to_list() == ["ABC1", "N1"]
    with pytest.raises(ValueError, match="No ordinary"):
        sample(tmp_path, ("DEF",), date(2026, 1, 1))


@pytest.mark.parametrize("remove", [True, False])
def test_plan_search_sees_no_hidden_legs(tmp_path, remove):
    prepared = tmp_path / "input"
    pool(prepared)
    masked, labels = sample(prepared, ("ABC",), date(2026, 1, 1))
    stage(prepared, tmp_path, masked, labels, remove=remove, repeated_only=False)
    assert pl.read_parquet(tmp_path / "pia.parquet").equals(masked.filter("pia"))
    ordinary = pl.read_parquet(prepared_parts(tmp_path), hive_partitioning=False)
    assert sorted(ordinary["callsign"]) == (
        ["XYZ4"] if remove else ["ABC1", "N1", "XYZ4"]
    )
    assert not ordinary["pia"].any()


def test_repeated_routes_only_skip_additional_evidence(tmp_path):
    prepared = tmp_path / "input"
    pool(prepared)
    masked, labels = sample(prepared, ("ABC",), date(2026, 1, 1))
    stage(prepared, tmp_path, masked, labels, remove=False, repeated_only=True)
    assert (tmp_path / "pia.parquet").is_file()
    assert not (tmp_path / "parts").exists()


def test_wrong_filing_can_be_rejected_or_corrected():
    expected = {"i": "a", "j": "b", "k": "c", "l": "d"}
    report = compare(
        expected, {"i": "a", "j": "a", "k": "a"}, {"i": "a", "j": "b", "l": "a"}
    )
    assert report["filed"]["wrong"] == 2
    assert report["wrong_filing"]["cases"] == 2
    assert report["wrong_filing"]["assigned"] == report["wrong_filing"]["correct"] == 1
    assert report["with_filing"]["precision"] == 1
    assert report["without_filing"]["wrong"] == 1
    assert report["all"]["cases"] == 4
    with pytest.raises(ValueError, match="Unknown"):
        compare(expected, {"unrelated": "a"}, {})
