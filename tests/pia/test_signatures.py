import json
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pia.altimetry import Altitudes
from pia.signatures import (
    daily,
    day_counts,
    measurement_days,
    read_signatures,
    split_days,
    summarize,
)
from scripts.pia.altitudes import cruise_reports, daily_offsets
from scripts.pia.masked_benchmark import masked_altitudes
from scripts.pia.prepare_range_control import measurements
from scripts.pia.scan_signatures import aggregate, collect_day, prepared_targets, scan

DAY = date(2026, 3, 2)
START = datetime(2026, 3, 2, 6, tzinfo=UTC)


def test_targets_include_every_prepared_address_and_the_catalogue(
    tmp_path, monkeypatch
):
    catalogue = tmp_path / "catalogue.csv"
    catalogue.write_text("icao\np\nq\n")
    monkeypatch.setattr("scripts.pia.scan_signatures.CATALOGUE", catalogue)
    (tmp_path / "parts").mkdir()
    (tmp_path / "manifest.json").write_text('{"partitions":["part=0.parquet"]}')
    pl.DataFrame({"icao": ["p", "s"]}).write_parquet(tmp_path / "pia.parquet")
    pl.DataFrame({"icao": ["r", "r"]}).write_parquet(tmp_path / "parts/part=0.parquet")
    assert prepared_targets(tmp_path)["icao"].to_list() == ["p", "q", "r", "s"]


def test_scan_refuses_to_mix_canonical_roots_or_target_sets(tmp_path):
    (tmp_path / "signatures.json").write_text('{"root":"old"}')
    with pytest.raises(ValueError, match="another source"):
        scan(tmp_path / "new", tmp_path, resume=True, as_of=None)
    with pytest.raises(ValueError, match="explicit"):
        scan(
            tmp_path,
            tmp_path,
            resume=False,
            as_of=None,
            prepared=tmp_path,
            altitude_targets=tmp_path,
        )


def trace(code, n=100, *, speed=210, setting=1):
    return pl.DataFrame(
        {
            "icao": code,
            "time": [START + timedelta(seconds=j) for j in range(n)],
            "baro_altitude_ft": 17000,
            "ground_speed_kt": speed,
            "baro_rate_fpm": 0,
            "geom_rate_fpm": None,
            "nav_modes": [["alt_hold"]] * n,
            "nic_baro": 1,
            "nac_p": 9,
            "nac_v": setting,
            "sda": 2,
            "nic": 8,
            "gva": 2,
            "nav_heading_deg": 222,
            "nav_qnh_hpa": None,
            "nav_altitude_fms_ft": None,
            "nav_altitude_mcp_ft": None,
            "roll_deg": None,
        }
    )


def test_preserve_icao_groups_at_batch_boundaries_and_ignore_sparse_ground(tmp_path):
    members = [trace("a00001", 202), trace("a11234"), trace("afffff")]
    data = pl.concat(
        members + [trace("afff01", 3), trace("a34567", speed=0), trace("b00002")]
    ).sort("icao")
    path = tmp_path / "test.parquet"
    data.write_parquet(path, row_group_size=27)
    rows = collect_day(path, DAY, batch_size=20)
    assert_frame_equal(rows, daily(day_counts(pl.concat(members)), DAY))
    assert rows.height == 3
    assert rows["n_nav_qnh_hpa"].sum() == 0
    assert rows["n_grate"].sum() == 0
    assert rows["n_nav_modes"].min() == 1
    assert rows["full100"].min() == 1
    assert collect_day(path, DAY + timedelta(days=1)).is_empty()
    rows.write_parquet(path)
    assert_frame_equal(aggregate([path]), summarize(rows).sort("icao"))


def test_unsorted_canonical_data_fails_loudly(tmp_path):
    path = tmp_path / "unsorted.parquet"
    pl.concat([trace("a22222"), trace("a11111")]).write_parquet(path)
    with pytest.raises(ValueError, match="sorted"):
        collect_day(path, DAY, batch_size=20)


def test_other_range_can_be_scanned_without_leaking_into_the_default(tmp_path):
    path = tmp_path / "combined.parquet"
    codes = ["a00001", "c10002"]
    pl.concat([trace(i) for i in codes]).write_parquet(path)
    us = collect_day(path, DAY)
    other = collect_day(path, DAY, batch_size=57, prefix="c")
    assert us["icao"].to_list() == codes[:1]
    assert other["icao"].to_list() == codes[1:]
    pl.concat([us, other]).write_parquet(path)
    assert aggregate([path])["icao"].to_list() == codes[:1]
    assert aggregate([path], prefixes=("a", "c"))["icao"].to_list() == codes


def test_measurements_keep_reference_days_without_other_traffic(tmp_path):
    canonical = tmp_path / "raw"
    new = (
        canonical
        / f"year={DAY:%Y}/month={DAY:%m}/day={DAY:%d}/icao_bucket=6/data.parquet"
    )
    new.parent.mkdir(parents=True)
    trace("c12345").with_columns(
        lat=pl.lit(10.0), lon=pl.lit(0.0), geom_altitude_ft=pl.lit(17100)
    ).write_parquet(new)
    extra = tmp_path / "addresses.parquet"
    pl.DataFrame({"icao": ["c12345"]}).write_parquet(extra)
    old = tmp_path / "original"
    (old / "daily").mkdir(parents=True)
    tomorrow = DAY + timedelta(days=1)
    us = daily(day_counts(trace("a00001")), DAY)
    next_day = us.with_columns(day=pl.lit(tomorrow))
    us.write_parquet(old / "daily" / f"{DAY}.parquet")
    next_day.write_parquet(old / "daily" / f"{tomorrow}.parquet")
    summarize(pl.concat([us, next_day])).write_parquet(old / "signatures.parquet")
    # Only the original measurements contain a pressure observation.
    for file in ("altitudes.parquet", "lower_altitudes.parquet"):
        pl.DataFrame(
            {"icao": ["a00001"], "day": [DAY], "offset_ft": [12.0]},
            schema_overrides={"offset_ft": pl.Float32},
        ).write_parquet(old / file)
    (old / "signatures.json").write_text(
        json.dumps({"root": str(canonical), "days": [str(DAY), str(tomorrow)]})
    )
    dest = tmp_path / "combined"
    measurements(old, [extra], dest)
    assert json.loads((dest / "signatures.json").read_text())["missing_c"] == [
        str(tomorrow)
    ]
    assert read_signatures(dest).select("icao", "days").rows() == [
        ("a00001", 2),
        ("c12345", 1),
    ]
    assert read_signatures(dest, as_of=DAY).select("icao", "days").rows() == [
        ("a00001", 1),
        ("c12345", 1),
    ]
    assert read_signatures(dest, since=tomorrow)["icao"].to_list() == ["a00001"]
    assert pl.read_parquet(dest / "altitudes.parquet").equals(
        pl.read_parquet(old / "altitudes.parquet")
    )
    assert pl.read_parquet(dest / "lower_altitudes.parquet").equals(
        pl.read_parquet(old / "lower_altitudes.parquet")
    )


def test_estimate_height_from_other_aircraft_on_the_same_day(tmp_path):
    def cruise(code, difference):
        return trace(code, n=1200).with_columns(
            lat=pl.lit(47.0),
            lon=pl.lit(-125.0),
            baro_altitude_ft=pl.lit(34000),
            geom_altitude_ft=pl.lit(34000 + difference),
        )

    target = cruise("a00000", 456)
    neighbors = [cruise(f"a0000{k}", 400) for k in range(1, 10)]
    points = pl.concat([target, *neighbors])
    expected = [("a00000", DAY, 56.0)]
    reports = cruise_reports(points)
    selection = ["a00000"]
    result = daily_offsets(reports, selection, DAY)
    assert result.rows() == expected
    assert daily_offsets(reports, selection, DAY + timedelta(days=1)).is_empty()
    # Repeated nearby measurements by one aircraft still give one vote.
    few = reports.filter(pl.col("icao") != "a00009")
    assert daily_offsets(few, selection, DAY).is_empty()
    path = tmp_path / "input.parquet"
    destination = tmp_path / "offsets.parquet"
    points.write_parquet(path, row_group_size=500)
    collect_day(path, DAY, batch_size=700, addresses=selection, offsets=destination)
    assert pl.read_parquet(destination).rows() == expected
    with pytest.raises(ValueError, match="address-day"):
        Altitudes(pl.concat([result, result]))
    # Lower-band observations never supply a missing cruise measurement.
    middle = (
        pl.concat([points, points.with_columns(pl.col("time") + timedelta(minutes=20))])
        .sort("icao", "time")
        .with_columns(pl.col("baro_altitude_ft", "geom_altitude_ft") - 15000)
    )
    middle.write_parquet(path)
    second = tmp_path / "lower.parquet"
    collect_day(
        path, DAY, addresses=selection, offsets=destination, lower_offsets=second
    )
    assert pl.read_parquet(destination).is_empty()
    assert pl.read_parquet(second).rows() == expected
    low = cruise_reports(middle).with_columns(pl.col("alt", "geom") - 2000)
    assert daily_offsets(low, selection, DAY, lower=True).is_empty()


def test_equal_daily_votes_and_no_shared_day_in_masked_measurements():
    def day(k, n=100, value=1):
        offset = timedelta(days=k)
        points = trace("a00123", n, setting=value).with_columns(pl.col("time") + offset)
        return daily(day_counts(points), DAY + offset)

    data = pl.concat([day(0, 300, 2), day(1), day(2), day(3), day(4)])
    flights = pl.DataFrame(
        {
            "icao": ["a00123", "a00123", "alias", "alias"],
            "takeoff_time": [START + timedelta(days=k) for k in [0, 1, 2, 3]],
            "landing_time": [START + timedelta(days=k) for k in [0, 2, 2, 3]],
        }
    )
    labels = pl.DataFrame({"pia_icao": ["alias"], "real": ["a00123"]})
    rows = split_days(data, flights, labels).sort("day")
    assert rows["day"].to_list() == [DAY + timedelta(days=k) for k in [0, 1, 3]]
    measurements = summarize(rows).sort("icao")
    assert measurements["days"].to_list() == [2, 1]
    assert measurements["nac_v"].to_list() == [1.5, 1]


def test_missing_split_observations_cannot_fall_back_to_complete_history(tmp_path):
    days = tmp_path / "daily"
    days.mkdir()
    reports = daily(day_counts(pl.concat([trace("a00001"), trace("a00002")])), DAY)
    reports.write_parquet(days / f"{DAY}.parquet")
    summarize(reports).write_parquet(tmp_path / "signatures.parquet")
    (tmp_path / "signatures.json").write_text(json.dumps({"days": [str(DAY)]}))
    with pytest.raises(ValueError, match="date range"):
        read_signatures(tmp_path, as_of=DAY - timedelta(days=1))
    flights = pl.DataFrame(
        {
            "icao": ["alias", "a00001"],
            "takeoff_time": [START] * 2,
            "landing_time": [START] * 2,
        }
    )
    labels = pl.DataFrame({"pia_icao": ["alias"], "real": ["a00001"]})
    result = read_signatures(tmp_path, masked=flights, labels=labels)
    assert result["icao"].to_list() == ["a00002"]
    for code in ["a00001", "alias"]:
        assert measurement_days(
            tmp_path, {code}, masked=flights, labels=labels
        ).is_empty()
    subset = measurement_days(
        tmp_path, {"alias", "a00002"}, masked=flights.head(1), labels=labels
    )
    assert sorted(subset["icao"]) == ["a00002", "alias"]
    with pytest.raises(ValueError, match="both"):
        measurement_days(tmp_path, {"alias"}, masked=flights)


def test_altitude_check_masks_every_occupied_day(tmp_path):
    # One timeline spans a whole intervening day containing an alias flight.
    records = [("a00001", DAY + timedelta(days=k), float(k)) for k in range(5)] + [
        ("a00002", DAY, 12.0)
    ]
    path = tmp_path / "offsets.parquet"
    pl.DataFrame(
        records, orient="row", schema=["icao", "day", "offset_ft"]
    ).write_parquet(path)
    labels = pl.DataFrame({"pia_icao": ["alias"], "real": ["a00001"]})
    flights = pl.DataFrame(
        {
            "icao": ["a00001", "alias", "alias"],
            "takeoff_time": [START + timedelta(days=k) for k in (0, 1, 4)],
            "landing_time": [START + timedelta(days=k) for k in (2, 1, 4)],
        }
    )
    actual = masked_altitudes(path, flights, labels)
    assert actual.select("icao", "offset_ft").sort("offset_ft").rows() == [
        ("a00001", 0.0),
        ("a00001", 2.0),
        ("alias", 4.0),
        ("a00002", 12.0),
    ]


def test_rebuild_signatures_only_from_completed_days(tmp_path):
    folder = tmp_path / "daily"
    folder.mkdir()
    tomorrow = DAY + timedelta(days=1)
    early = daily(day_counts(trace("a00001")), DAY)
    later = trace("a00001", setting=2).with_columns(pl.col("time") + timedelta(days=1))
    # A repeated point at the start of a second day would contaminate
    # the summary and could appear on both sides of a masked split.
    crossing = day_counts(pl.concat([trace("a00001"), later.head(1)]))
    assert daily(crossing, DAY).is_empty()
    late = daily(day_counts(later), tomorrow)
    early.write_parquet(folder / f"{DAY}.parquet")
    summarize(pl.concat([early, late])).write_parquet(tmp_path / "signatures.parquet")
    (tmp_path / "signatures.json").write_text(
        json.dumps({"days": [str(DAY), str(tomorrow)]})
    )
    # The out-of-window daily file is deliberately absent.
    assert_frame_equal(read_signatures(tmp_path, as_of=DAY), summarize(early))
    assert_frame_equal(measurement_days(tmp_path, {"a00001"}, as_of=DAY), early)
    assert read_signatures(tmp_path)["nac_v"].item() == 1.5
    late.write_parquet(folder / f"{tomorrow}.parquet")
    (folder / f"{DAY}.parquet").unlink()
    assert_frame_equal(read_signatures(tmp_path, since=tomorrow), summarize(late))
    assert_frame_equal(
        measurement_days(tmp_path, {"a00001"}, since=tomorrow, as_of=tomorrow), late
    )
