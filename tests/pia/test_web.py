import json
from collections import Counter
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from scripts.pia.web import build


@pytest.fixture
def study(tmp_path):
    results = tmp_path / "2025-2026"
    prepared = tmp_path / "2026/study/flight/prepared"
    full = tmp_path / "2026/full"
    results.mkdir()
    (prepared / "parts").mkdir(parents=True)
    full.mkdir()
    (results / "all_pias.csv").write_text(
        "pia_icao,predicted_icao,status,reason,timeline_compatible,registered_serials,"
        "first_seen,last_seen,seen_days,flagged_reports,flight_count\n"
        "00000a,abc123,matched,history,true,1,2025-12-31,2026-01-01,2,0,2\n"
        "00000b,abc123,matched,sequence,true,1,2026-01-01,2026-01-01,1,2,1\n"
        "00000c,abc999,matched,dual_reports,false,,2025-12-31,2025-12-31,1,0,1\n"
        "00000d,,unresolved,no_input,,,2026-01-02,2026-01-02,1,9,0\n"
        "00000e,,unresolved,date_limited,,,2026-01-01,2026-01-01,1,0,1\n"
        "00000f,,unresolved,registration_overlap,,,2025-12-31,2025-12-31,1,0,1\n"
    )
    (prepared / "manifest.json").write_text(
        '{"first":"2025-12-31","last":"2026-01-02","partitions":["part=b.parquet"],'
        '"file_dates_without_departures":["2026-01-02"]}'
    )
    pl.DataFrame(
        {
            "icao": ["00000d", "00000b"],
            "day": [date(2026, 1, 2), date(2026, 1, 1)],
            "current": [9, 2],
        }
    ).write_parquet(tmp_path / "2026/flags.parquet")

    def flights(name, ids, hours):
        times = [datetime(2025, 12, 31, tzinfo=UTC) + timedelta(hours=h) for h in hours]
        pl.DataFrame(
            {
                "icao": ids,
                "takeoff_time": times,
                "landing_time": [t + timedelta(hours=1) for t in times],
                "takeoff_airport_ident": ["KAAA"] * len(ids),
                "landing_airport_ident": [None] * len(ids),
                "callsign": ["omit-me"] * len(ids),
            }
        ).write_parquet(prepared / name)

    flights("pia.parquet", [f"00000{i}" for i in "abacfe"], [24, 28, 0, 2, 6, 32])
    flights("parts/part=b.parquet", ["abc123", "abc777"], [4, 8])
    (full / "accepted.csv").write_text(
        "pia_icao,predicted_icao,reason,scope_start,scope_end\n"
        "00000a,abc123,history,,\n00000b,abc123,sequence,,\n"
        "00000e,abc456,observed_span,2026-01-01,2026-01-01\n"
    )
    (full / "registration_days.csv").write_text(
        "pia_icao,day,predicted_icao,source,flight_rows\n"
        "00000f,2025-12-31,abc456,callsign,1\n"
    )
    (full / "handoff_days.csv").write_text(
        "pia_icao,day,registered_icao,observed_changes,delayed_identifications\n"
        "00000f,2025-12-31,abc456,2,1\n"
    )
    (full / "overlap_links.csv").write_text(
        "pia_icao,registered_icao,overlaps,observed_changes,aligned_reports,aligned_days\n"
        "00000c,abc999,1,0,5,1\n"
    )
    return tmp_path


def test_all_addresses_and_utc_flights(study):
    data = build.build_data(study)
    pias = {p["id"]: p for p in data["pias"]}
    assert len(pias) == 6
    assert data["missing"] == ["2026-01-02"]
    assert pias["00000A"]["real"] == pias["00000B"]["real"] == "ABC123"
    assert pias["00000A"]["serials"] == 1
    assert pias["00000D"]["reports"] == [[2, 9]]
    flights = data["flights"]
    assert flights["00000A"] == [
        [1767139200000, 1767142800000, "KAAA", None],
        [1767225600000, 1767229200000, "KAAA", None],
    ]
    assert flights["00000D"] == flights["ABC999"] == []
    assert set(flights) == pias.keys() | {"ABC123", "ABC999"}
    assert len(flights["ABC123"]) == 1
    assert "omit-me" not in json.dumps(data)


def test_preserve_overlap_and_dated_evidence_without_new_matches(study):
    pias = {p["id"]: p for p in build.build_data(study)["pias"]}
    assert pias["00000C"]["compatible"] is False
    assert pias["00000C"]["overlap"]["aligned"] == 5
    assert pias["00000E"]["real"] is pias["00000F"]["real"] is None
    assert pias["00000E"]["span"]["real"] == "ABC456"
    assert pias["00000F"]["handoffDays"][0]["delayed"] == 1
    assert pias["00000F"]["registrationDays"][0]["day"] == "2025-12-31"


def test_reject_mismatched_export(study):
    csv = study / "2025-2026/all_pias.csv"
    csv.write_text(csv.read_text().replace(",1,9,0", ",1,8,0"))
    with pytest.raises(ValueError, match="00000D"):
        build.build_data(study)


def test_airports_keep_last_valid_position_and_count_both_endpoints(tmp_path):
    path = tmp_path / "airports.parquet"
    pl.DataFrame(
        {
            "id": [1, 1, 1, 1, 2, 2, 3],
            "ident": ["KAAA"] * 4 + ["KBBB", "KBBB", "KCCC"],
            "observed_at": [
                datetime(2026, 1, d, tzinfo=UTC) for d in [5, 1, 3, 2, 1, 4, 1]
            ],
            "present": [True, True, True, True, True, False, True],
            "latitude_deg": [9.0, 8.0, 91.0, 4.123456, -5.0, 0.0, 2.0],
            "longitude_deg": [1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 7.0],
            "municipality": [
                "Future",
                "Old",
                "Invalid",
                "New",
                None,
                "Retired",
                "Other",
            ],
        }
    ).write_parquet(path)
    flights = {"ABC123": [[0, 1, "KAAA", "KBBB"], [2, 3, "KBBB", None]]}
    assert build.airport_lookup(path, flights, "2026-01-04") == {
        "KAAA": [4.12346, 4.0, "New", 1],
        "KBBB": [-5.0, 5.0, None, 2],
    }


def test_write_snapshot_round_trip_and_stable_order(study):
    data = build.build_data(study)
    data["airports"] = {"KAAA": [1.0, 2.0, 'São "Pedro"', 7]}
    output = study / "snapshot/study.json"
    build.write_snapshot(data, output)
    payload = output.read_bytes()
    assert json.loads(payload) == data
    data["flights"] = dict(reversed(data["flights"].items()))
    build.write_snapshot(data, output)
    assert output.read_bytes() == payload
    with pytest.raises(ValueError):
        build.write_snapshot({"invalid": float("nan")}, output)
    assert output.read_bytes() == payload


def test_tracked_snapshot_flights_airports_and_owner_sources():
    data = json.loads((build.WEB / "snapshot/study.json").read_bytes())
    assert (data["first"], data["last"]) == ("2025-01-01", "2026-12-22")
    assert data["missing"] == ["2026-05-05", "2026-05-06"]
    assert "ODbL" in data["attribution"]
    aliases = {p["id"] for p in data["pias"]}
    targets = {p["real"] for p in data["pias"] if p["real"]}
    assert len(aliases) == 754 and len(targets) == 268
    assert set(data["flights"]) == aliases | targets
    assert sum(len(data["flights"][code]) for code in targets) == 37_034
    airports = Counter()
    for legs in data["flights"].values():
        for start, end, origin, destination in legs:
            assert start < end
            airports.update(code for code in (origin, destination) if code)
    assert len(airports) == 5_343
    assert {key: row[3] for key, row in data["airports"].items()} == airports
    assert data["registry"].keys() == data["reported"].keys() == targets
    allowed = {
        "observed",
        "issued",
        "expires",
        "registration",
        "type",
        "name",
        "status",
        "confirmed",
    }
    for history in data["registry"].values():
        dates = [r["observed"] for r in history]
        assert dates == sorted(dates)
        assert all(r.keys() <= allowed for r in history)
        assert all(
            r["name"] is None or r["status"] == "Valid Registration" for r in history
        )
    sources = Counter()
    for code, reports in data["reported"].items():
        days = {
            datetime.fromtimestamp(start / 1000, UTC).date().isoformat()
            for start, *_ in data["flights"][code]
        }
        for r in reports:
            sources[r["source"]] += 1
            assert r["dates"] == sorted(set(r["dates"]))
            assert set(r["dates"]) <= days
            assert r["days"] == len(r["dates"])
            assert (r["first"], r["last"]) == (r["dates"][0], r["dates"][-1])
    assert set(sources) == {"Flight", "ADS-B"}
