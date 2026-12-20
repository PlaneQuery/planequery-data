from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from pia.rebroadcasts import RebroadcastAudit, Report, matches, neighbors
from scripts.pia.audit_rebroadcasts import Controls, scan


def point(t, *, height=10000, lat=45.0, speed=76, direction=90, start=0):
    return Report(start + round(t * 1000), lat, t / 2000, height, speed, direction)


def frame(code, rows, source="adsr_icao"):
    return pl.DataFrame(
        [
            (
                code,
                datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None)
                + timedelta(milliseconds=r.time),
                *r[1:],
                source,
            )
            for r in rows
        ],
        schema=[
            "icao",
            "time",
            "lat",
            "lon",
            "baro_altitude_ft",
            "ground_speed_kt",
            "track_deg",
            "type",
        ],
        orient="row",
    )


def test_choices():
    choices = list(neighbors("A00008"))
    assert len(set(choices)) == 20
    assert all((int(i, 16) ^ 0xA00008).bit_count() == 1 for i in choices)
    assert list(neighbors("azzzzz")) == list(neighbors("b00000")) == []


def test_controls_never_test_a_neighbor_or_alias():
    ids = {"a00001", "a00002", "a00003"}
    for i, options in Controls(72243).candidates(ids, ids).items():
        assert len(options) >= 17
        assert options.isdisjoint(ids)
        assert options.isdisjoint(neighbors(i))
        assert all((int(i, 16) ^ int(j, 16)).bit_count() == 2 for j in options)


def test_interpolation_uses_distinct_before_and_after():
    track = [point(i) for i in range(13)]
    assert matches([point(0), point(4), point(4.5), point(12)], track) == {4000, 4500}
    assert not matches([point(3)], track[:9])
    assert not matches([point(3)], [point(3)] * 30)
    assert not matches([point(0)], [point(i) for i in range(-50, 61, 20)])
    assert not matches([point(3), point(3, height=5000)], track)
    assert not matches([point(3, height=10200)], track)
    assert not matches([point(3, lat=float("nan"))], track)
    assert not matches([point(3, lat=45.1)], track)
    # Exact duplicate observations are harmless, including a tied timestamp.
    assert matches([point(3)] * 2, list(reversed(track)) * 2) == {3000}


def test_missing_altitude_requires_speed_and_track():
    track = [point(i) for i in range(10)]
    assert matches([point(4, height=None)], track) == {4000}
    for args in [
        {"speed": None},
        {"direction": None},
        {"speed": 190},
        {"direction": 270},
        {"lat": 45.001},
    ]:
        assert not matches([point(4, height=None, **args)], track)


def test_no_single_source_after_another_aircraft_matches():
    audit = RebroadcastAudit()
    for k, code in enumerate(("a00002", "a00001")):
        start = k * 86400000
        audit.add(
            frame("a00003", [point(4, start=start)]),
            frame(code, [point(t, start=start) for t in range(14)]),
        )
    assert audit.results().rows() == [("a00003", None, "multiple_sources", 2, 2, 2)]


@pytest.mark.parametrize(
    ("source", "n", "expected"),
    [
        ("adsb_icao", 1, "mixed_sources"),
        ("adsr_icao", 1, "probable_rebroadcast_error"),
        ("adsr_icao", 2, "partial"),
    ],
)
def test_other_days_contribute_to_denominator(tmp_path, source, n, expected):
    track = frame("a00004", [point(i) for i in range(14)], "adsb_icao")
    first = frame("a00005", [point(7)])
    next_day = frame("a00005", [point(i, start=86400000) for i in range(n)], source)
    for i, data in enumerate([pl.concat([track, first, next_day]), next_day], 1):
        folder = tmp_path / f"year=2025/month=01/day={i:02}/icao_bucket=5"
        folder.mkdir(parents=True)
        data.write_parquet(folder / "data.parquet")
    dest = tmp_path / "test"
    scan(tmp_path, dest, {"a00005"}, control_seed=111)
    result = dest / "rebroadcasts.parquet"
    assert pl.read_parquet(result).rows() == [
        ("a00005", "a00004", expected, n + 1, 1, 1)
    ]
    scan(tmp_path, dest, {"a00005"}, as_of=date(2025, 1, 1))
    assert pl.read_parquet(result)["reports"].item() == 1
    scan(tmp_path, dest, {"a00005", "a00004"})
    assert pl.read_parquet(result).is_empty()
