import gzip
import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from scripts.pia.audit_flight_sources import DAY, _path, alternatives, audit

START = datetime(2025, 10, 1, tzinfo=UTC)
DATE = int(START.timestamp()) // 86400


def point(t, kind="adsb_icao"):
    return [t, 37.0 + 0.001 * (t % 100), -100.0, 10000, 216, 0, 0, 0, {}, kind]


def write(root, code, points, day=DATE):
    path = _path(root, day, code)
    path.parent.mkdir(exist_ok=True, parents=True)
    doc = {"icao": code, "timestamp": day * DAY / 1000, "trace": points}
    path.write_bytes(gzip.compress(json.dumps(doc).encode()))
    return path


def flights(*spans):
    return pl.DataFrame(
        {
            "pia_icao": ["a00001"] * len(spans),
            "takeoff_time": [START + timedelta(seconds=x) for x, _ in spans],
            "landing_time": [START + timedelta(seconds=y) for _, y in spans],
        }
    ).with_row_index("prepared_row")


def test_sources_are_checked_for_each_flight_and_both_endpoints(tmp_path):
    write(
        tmp_path, "a00001", [point(101), point(3, "adsr_icao"), point(5, "adsr_icao")]
    )
    write(tmp_path, "a00000", [point(t) for t in range(0, 25, 2)])
    data = flights((3, 5), (10, 110), (5, 101), (6, 8))
    result = audit(data, tmp_path)
    assert result["radio_check"].to_list() == [
        "suspect_relay",
        "direct",
        "mixed_relay",
        "unobserved",
    ]
    assert result["positions"].to_list() == [2, 1, 2, 0]
    assert result["aligned_times"].to_list() == [2, 0, 1, 0]
    assert result["aligned_addresses"].to_list() == [1, 0, 1, 0]
    assert result["prepared_row"].to_list() == [0, 1, 2, 3]


def test_two_neighbours_do_not_double_count_matches(tmp_path):
    write(tmp_path, "a00001", [point(5, "adsr_icao")])
    for code in ("a00000", "b00001"):
        write(tmp_path, code, [point(t) for t in range(0, 25, 2)])
    result = audit(flights((0, 10)), tmp_path)
    assert result["aligned_times"][0] == 1
    assert result["aligned_addresses"][0] == 2
    assert len(set(alternatives("a00001"))) == 24


def test_source_type_and_hour_of_observation_matter(tmp_path):
    write(
        tmp_path,
        "a00001",
        [point(5, "mlat"), point(9, "adsr_icao"), point(13, "tisb_icao")],
    )
    write(tmp_path, "a00000", [point(t) for t in range(30, 50)])
    result = audit(flights((5, 5), (8, 10), (5, 13)), tmp_path)
    assert result["radio_check"].to_list() == ["other", "relay_only", "relay_and_other"]
    assert not result["aligned_times"].sum()


def test_missing_and_invalid_dates_are_not_evidence(tmp_path):
    path = write(tmp_path, "a00001", [point(1)])
    path.write_bytes(b"invalid")
    result = audit(flights((0, 1), (86400, 86401)), tmp_path)
    assert result["radio_check"].to_list() == ["unobserved", "unobserved"]
    assert result["invalid_days"].to_list() == [1, 0]
    assert result["read_days"].sum() == 0
    write(tmp_path, "a00001", [point(86399), point(86400)])
    partial = audit(flights((86399, 86401)), tmp_path)
    assert partial["radio_check"][0] == "partial"
    assert partial["positions"][0] == 1
    write(tmp_path, "a00001", [point(-1), point(0), point(1)], DATE + 1)
    complete = audit(flights((86399, 86401)), tmp_path)
    assert complete["positions"][0] == 3
    assert complete["read_days"][0] == 2


def test_invalid_input_before_any_trace_read(tmp_path):
    row = flights((0, 1))
    with pytest.raises(ValueError, match="directory"):
        audit(row, tmp_path / "not-a-folder")
    with pytest.raises(ValueError, match="six-digit"):
        audit(row.with_columns(pia_icao=pl.lit("../123")), tmp_path)
    with pytest.raises(ValueError, match="interval"):
        audit(flights((2, 1)), tmp_path)
    with pytest.raises(ValueError, match="unique"):
        audit(pl.concat([row, row]), tmp_path)
