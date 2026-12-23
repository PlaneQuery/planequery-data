"""Unit checks use fictitious straight tracks at the equator."""

from __future__ import annotations

import gzip
import json
import math
from datetime import date, timedelta

import polars as pl
import pytest

from pia.handoffs import _path
from pia.signatures import _MEANS, _PERFORMANCE
from scripts.pia.audit_speed_units import RESULTS, observed, revise, run, selection
from scripts.pia.speed_units import (
    EPOCH,
    MPS_TO_KNOTS,
    corrections,
    intervals,
    stretches,
)

DAY = date(2025, 5, 1)
CODE = "a00001"
RATE = 175
KNOTS = RATE * MPS_TO_KNOTS
C = pl.col


def trace(
    day=DAY, code=CODE, *, kind="mlat", windows=3, actual=KNOTS, reported=RATE, origin=0
):
    lines = []
    for i in range(7 * windows):
        t = i * 20
        angle = math.degrees(actual * 1.852 * t / 3600 / 6371)
        lon = (origin + angle + 180) % 360 - 180
        lines.append([t, 0, lon, 35000, reported, 90, 0, 0, {}, kind])
    return {"icao": code, "timestamp": (day - EPOCH).days * 86400, "trace": lines}


def test_speed_follows_positions_not_calendar():
    example = trace(origin=179.9)
    result = corrections(example, DAY)
    assert len(result) == 21
    assert all(v == pytest.approx(KNOTS) for v in result.values())
    assert example["trace"][0][4] == RATE
    assert not corrections(example, DAY + timedelta(days=1))
    assert not corrections(trace(kind="adsb_icao"), DAY)
    assert not corrections(trace(windows=2), DAY)
    assert not corrections(trace(reported=KNOTS), DAY)
    assert not corrections(trace(actual=RATE * 1.5), DAY)


@pytest.mark.parametrize(
    "cause",
    [
        "gap",
        "absent",
        "ground",
        "source",
        "turn",
        "duplicate",
        "slow",
        "low",
        "bad_coordinate",
    ],
)
def test_unusable_position_blocks_the_minimum_window_count(cause):
    example = trace()
    rows = example["trace"]
    middle = rows[10]
    if cause == "gap":
        for row in rows[10:]:
            row[0] += 60
    elif cause == "absent":
        middle[4] = None
    elif cause == "ground":
        middle[3] = "ground"
    elif cause == "source":
        middle[9] = "adsb_icao"
    elif cause == "turn":
        middle[1] = 1
    elif cause == "duplicate":
        rows.append(middle.copy())
    elif cause == "slow":
        for row in rows:
            row[2] *= 0.1
    elif cause == "low":
        middle[3] = 1000
    else:
        middle[2] = 999
    assert not corrections(example, DAY)


def test_conflict_within_one_continuous_stretch_and_separate_tracks():
    record = trace(windows=11)
    rows = record["trace"]
    for row in rows[-7:]:
        row[4] = KNOTS
    assert not corrections(record, DAY)
    for row in rows[-7:]:
        row[0] += 90
    assert len(corrections(record, DAY)) == 70
    assert [len(intervals(x)) for x in stretches(record, DAY)] == [10, 1]


def test_individual_values_and_count_above_80_are_protected():
    example = trace()
    example["trace"][0][4] = 80
    example["trace"][4][4] = 270
    out = corrections(example, DAY)
    assert len(out) == 19
    first = example["timestamp"] * 1000
    assert first not in out and first + 80_000 not in out


def test_original_summary_and_time_guard():
    example = trace()
    assert observed(example, DAY, 110, 120)[0] == "different_input"
    example["trace"].append(example["trace"][-1] + [])
    example["trace"][-1][0] += 100
    example["trace"].append(example["trace"][-1].copy())
    assert observed(example, DAY, RATE, RATE)[0] == "ambiguous_time"
    with pytest.raises(ValueError, match="Malformed"):
        corrections({"trace": [[]], "timestamp": 0}, DAY)


def daily(day):
    src = pl.DataFrame(
        {
            "icao": [CODE, "a00002", "a00003"],
            "day": [day] * 3,
            **{k: pl.Series(k, [None, None, 1], dtype=pl.Float32) for k in _MEANS},
            **{
                k: pl.Series(
                    k, [10000 if k == "p95_alt" else RATE] * 3, dtype=pl.Float32
                )
                for k in _PERFORMANCE
            },
        }
    )
    return src


def measurements(folder):
    path = folder / "daily"
    path.mkdir(parents=True)
    dates = [DAY, DAY + timedelta(days=1)]
    for day in dates:
        daily(day).write_parquet(path / f"{day}.parquet")
    (folder / "signatures.json").write_text(
        json.dumps({"days": list(map(str, dates)), "aircraft": 3})
    )


def test_end_to_end_separate_replay(tmp_path):
    source, root, out = [tmp_path / k for k in ("input", "traces", "output")]
    measurements(source)
    original = source / "daily" / f"{DAY}.parquet"
    unchanged = original.read_bytes()
    path = _path(root, (DAY - EPOCH).days, CODE)
    path.parent.mkdir(parents=True)
    path.write_bytes(gzip.compress(json.dumps(trace()).encode()))
    summary = run(source, root, out, through=DAY, workers=1, build=True)
    assert dict(summary.select("status", "days").iter_rows()) == {
        "revised": 1,
        "missing": 1,
    }
    assert original.read_bytes() == unchanged
    replay = out / "measurements"
    revised = pl.read_parquet(replay / "daily" / original.name)
    assert revised["p95_gs"].to_list() == pytest.approx([KNOTS, RATE, RATE])
    assert revised.drop("p95_gs", "peak_ground_speed_kt").equals(
        daily(DAY).drop("p95_gs", "peak_ground_speed_kt")
    )
    later = DAY + timedelta(days=1)
    assert pl.read_parquet(replay / "daily" / f"{later}.parquet").equals(daily(later))
    assert len(pl.read_parquet(replay / "signatures.parquet")) == 3
    assert json.loads((replay / "signatures.json").read_text())["mlat_speed_days"] == 1
    edits = pl.read_parquet(out / "speed_checks.parquet")
    assert edits.schema == RESULTS
    with pytest.raises(ValueError, match="changed"):
        revise(revised, edits)
    with pytest.raises(ValueError, match="Invalid revised"):
        revise(daily(DAY), pl.concat([edits, edits]))
    with pytest.raises(FileExistsError):
        run(source, root, out, build=True)
    with pytest.raises(ValueError, match="No measured"):
        selection(source, DAY + timedelta(days=3))


def test_invalid_metadata(tmp_path):
    measurements(tmp_path)
    fp = tmp_path / "daily" / f"{DAY}.parquet"
    daily(DAY).with_columns(icao=pl.lit("../file")).write_parquet(fp)
    with pytest.raises(ValueError, match="Invalid daily"):
        selection(tmp_path)
    with pytest.raises(ValueError, match="worker"):
        run(tmp_path, tmp_path, tmp_path / "scratch", workers=0)
