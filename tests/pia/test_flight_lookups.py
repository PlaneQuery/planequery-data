import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from scripts.pia.flight_lookups import counts, flight_lookups


@pytest.fixture
def study(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    run = tmp_path / "run"
    run.mkdir()
    start = datetime(2025, 4, 1, tzinfo=UTC)
    # Two flights fall outside the evaluation. A span restricts the
    # third address. The fourth has only a dated registration.
    ids = [
        "000010",
        "000010",
        "000020",
        "000030",
        "000030",
        "000040",
        "000040",
        "000050",
    ]
    times = [start + timedelta(days=i) for i in range(len(ids))]
    pl.DataFrame(
        {
            "icao": ids,
            "takeoff_time": times,
            "landing_time": [t + timedelta(hours=1) for t in times],
        }
    ).write_parquet(prepared / "pia.parquet")
    meta = {
        "flight_cache": {"days": 8},
        "since": "2025-04-02",
        "as_of": "2025-04-07",
        "catalogue": 5,
        "catalogue_with_flights": 4,
        "catalogue_flight_rows": 6,
        "uncontested_identities": {
            "catalogue_matches": 2,
            "activity": {"assigned_catalogue_flight_rows": 2},
            "timelines": {"catalogue_flight_rows": 1},
        },
    }
    (prepared / "manifest.json").write_text('{"days": 8, "input_files": []}')
    (run / "metrics.json").write_text(json.dumps(meta))
    (run / "diagnostics.csv").write_text(
        "pia_icao,flight_count,in_catalogue\n"
        "000010,1,true\n000020,1,true\n000030,2,true\n000040,2,true\n000050,0,true\n"
    )
    header = "pia_icao,predicted_icao,in_catalogue,reason,scope_start,scope_end"
    (run / "uncontested.csv").write_text(
        f"{header},timeline_compatible,registered_serials\n"
        "000010,000101,true,history,,,true,1\n"
        "000020,000102,true,observed_handoffs,,,false,\n"
    )
    (run / "accepted.csv").write_text(
        f"{header}\n"
        "000010,000101,true,history,,\n"
        "000030,000103,true,observed_span,2025-04-04,2025-04-04\n"
        "000050,000105,true,registration,,\n"
    )
    (run / "registration_days.csv").write_text(
        "pia_icao,day,predicted_icao,source,support_days,flight_rows,in_catalogue\n"
        "000020,2025-04-03,000102,callsign,2,1,true\n"
        "000040,2025-04-06,000104,flight_plan,2,1,true\n"
    )
    return prepared, run


def sources(prepared):
    from scripts.pia.audit_flight_sources import prepared_rows

    suspect = pl.col("prepared_row").is_in([2, 3, 5])
    return prepared_rows(prepared).with_columns(
        radio_check=pl.when(suspect)
        .then(pl.lit("suspect_relay"))
        .otherwise(pl.lit("unobserved")),
        direct_positions=pl.lit(0),
        relayed_positions=suspect.cast(pl.UInt32),
        aligned_times=suspect.cast(pl.UInt32),
    )


def test_relay_filter_clears_only_affected_flights_after_validation(study, tmp_path):
    path = tmp_path / "sources.parquet"
    sources(study[0]).reverse().write_parquet(path)
    before = flight_lookups(*study)
    rows = flight_lookups(*study, source_audit=path)
    assert rows["prepared_row"].equals(before["prepared_row"])
    suspect = rows.filter(pl.col("radio_check") == "suspect_relay")
    assert suspect["prepared_row"].to_list() == [2, 3, 5]
    for k in (
        "lookup_icao",
        "lookup_reason",
        "span_icao",
        "day_icao",
        "day_source",
        "scope_start",
        "scope_end",
        "registered_serials",
        "timeline_compatible",
    ):
        assert suspect[k].null_count() == len(suspect)
    assert (
        rows.filter(pl.col("radio_check") != "suspect_relay")
        .select(before.columns)
        .equals(before.filter(~pl.col("prepared_row").is_in([2, 3, 5])))
    )
    assert counts(rows)["unassigned"] == 5


def test_keep_mixed_source_rows_for_review(study, tmp_path):
    path = tmp_path / "sources.parquet"
    data = sources(study[0])
    suspect = pl.col("radio_check") == "suspect_relay"
    data.with_columns(
        radio_check=pl.when(suspect)
        .then(pl.lit("mixed_relay"))
        .otherwise("radio_check"),
        direct_positions=suspect.cast(pl.UInt32),
    ).write_parquet(path)
    expected = flight_lookups(*study)
    actual = flight_lookups(*study, source_audit=path)
    assert actual.select(expected.columns).equals(expected)
    assert actual.filter(pl.col("radio_check") == "mixed_relay").height == 3


@pytest.mark.parametrize(
    "change",
    [
        {"aligned_times": -1},
        {"direct_positions": 1},
        {"relayed_positions": 0},
        {"radio_check": "unsupported"},
        {"relayed_positions": 2.5},
    ],
)
def test_impossible_source_counts(study, tmp_path, change):
    path = tmp_path / "sources.parquet"
    sources(study[0]).with_columns(
        **{name: pl.lit(value) for name, value in change.items()}
    ).write_parquet(path)
    with pytest.raises(ValueError, match="Inconsistent"):
        flight_lookups(*study, source_audit=path)


def test_reject_a_different_or_contradictory_radio_check(study, tmp_path):
    path = tmp_path / "sources.parquet"
    data = sources(study[0])
    for frame in (
        data.slice(1),
        data.with_columns(pia_icao=pl.lit("000050")),
        data.with_columns(
            landing_time=pl.col("landing_time") + timedelta(milliseconds=1)
        ),
    ):
        frame.write_parquet(path)
        with pytest.raises(ValueError, match="prepared rows"):
            flight_lookups(*study, source_audit=path)
    data.with_columns(aligned_times=pl.lit(0)).write_parquet(path)
    with pytest.raises(ValueError, match="Inconsistent"):
        flight_lookups(*study, source_audit=path)


def test_keeps_scopes_separate_and_never_counts_a_day_twice(study):
    rows = flight_lookups(*study)
    assert rows["prepared_row"].to_list() == list(range(1, 7))
    assert rows["lookup_icao"].to_list() == ["000101", "000102", None, None, None, None]
    assert rows["timeline_compatible"].to_list() == [
        True,
        False,
        None,
        None,
        None,
        None,
    ]
    assert rows["span_icao"].to_list() == [None, None, "000103", None, None, None]
    assert rows["day_icao"].to_list() == [None, "000102", None, None, "000104", None]
    assert counts(rows) == {
        "flight_rows": 6,
        "lookup": 2,
        "span": 1,
        "day_only": 1,
        "unassigned": 2,
    }


def test_partial_span_must_cover_landing_as_well(study):
    prepared, run = study
    data = prepared / "pia.parquet"
    original = pl.read_parquet(data)
    overnight = original.with_columns(
        landing_time=pl.when(pl.col("takeoff_time").dt.day() == 4)
        .then(pl.col("landing_time") + pl.duration(days=1))
        .otherwise("landing_time")
    )
    overnight.write_parquet(data)
    assert not flight_lookups(prepared, run)["span_icao"].count()


def test_registration_day_blocks_overnight_arrivals(study):
    prepared, run = study
    data = prepared / "pia.parquet"
    # There is still exactly one departure on the seventh. The extra
    # arrival from the sixth makes it unsafe to attach a whole day.
    days = run / "registration_days.csv"
    days.write_text(days.read_text().replace("2025-04-06", "2025-04-07"))
    pl.read_parquet(data).with_columns(
        landing_time=pl.when(pl.col("takeoff_time").dt.day() == 6)
        .then(pl.col("landing_time") + pl.duration(hours=23))
        .otherwise("landing_time")
    ).write_parquet(data)
    with pytest.raises(ValueError, match="complete flight days"):
        flight_lookups(prepared, run)


def test_registration_days_are_optional_but_never_inferred(study):
    prepared, run = study
    (run / "registration_days.csv").unlink()
    assert not flight_lookups(prepared, run)["day_icao"].count()
    (run / "registration_days.json").write_text("{}")
    with pytest.raises(ValueError, match="Missing"):
        flight_lookups(prepared, run)


def test_different_prepared_cache(study):
    prepared, run = study
    (prepared / "manifest.json").write_text('{"days": 9}')
    with pytest.raises(ValueError, match="cache"):
        flight_lookups(prepared, run)


def test_wrong_coverage_is_detected(study):
    prepared, run = study
    path = run / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["uncontested_identities"]["activity"]["assigned_catalogue_flight_rows"] = 3
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="Result totals"):
        flight_lookups(prepared, run)


@pytest.mark.parametrize(
    ("name", "before", "after", "error"),
    [
        ("diagnostics", "000030,2", "000030,1", "Flight counts"),
        ("uncontested", "000101", "000100", "Timeline"),
        ("uncontested", "history,,,", "history,2025-04-02,,", "unscoped"),
        ("accepted", "2025-04-04,2025-04-04", "2025-04-04,", "scope"),
        ("accepted", "observed_span", "registration", "scope"),
        ("registration_days", "000102", "000109", "conflicts"),
        ("registration_days", "flight_plan,2,1", "flight_plan,1,1", "flight days"),
        ("registration_days", "flight_plan,2,1", "flight_plan,2,9", "flight days"),
    ],
)
def test_unsafe_join_rejected(study, name, before, after, error):
    prepared, run = study
    path = run / (name + ".csv")
    path.write_text(path.read_text().replace(before, after))
    with pytest.raises(ValueError, match=error):
        flight_lookups(prepared, run)


@pytest.mark.parametrize("name", ["uncontested", "accepted", "registration_days"])
def test_never_expands_the_flight_table(study, name):
    prepared, run = study
    path = run / (name + ".csv")
    path.write_text(path.read_text() + path.read_text().splitlines()[-1] + "\n")
    with pytest.raises(ValueError, match="repeated"):
        flight_lookups(prepared, run)
