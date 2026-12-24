import json
from datetime import UTC, datetime, timedelta
from zipfile import ZipFile

import polars as pl
import pytest

from scripts.pia.web.owners import flight_owners, owner_history


@pytest.fixture
def register(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text(
        "download_date,transponder_code_hex,registration_number,certificate_issue_date,"
        "expiration_date,registrant_name,registrant_type,status,registrant_street_1,serial_number\n"
        "2023-09-01,A00001,N1,,2029-01-31,PREVIOUS,LLC,Valid Registration,omit,serial-sample\n"
        "2024-09-01,A00001,N1,,2029-01-31,FIRST,LLC,Valid Registration,omit,serial-sample\n"
        "2025-04-02,A00001,N1,,,PENDING,LLC,Registration pending,omit,serial-sample\n"
        "2025-04-10,A00001,N1,2025-04-09,2030-04-30,SECOND,LLC,Valid Registration,omit,serial-sample\n"
        "2026-01-01,A00001,N1,2025-04-09,2030-04-30,,LLC,Valid Registration,omit,serial-sample\n"
        "2026-02-01,A00001,N1,,2030-04-30,FUTURE,LLC,Valid Registration,omit,serial-sample\n"
        "2024-02-01,A00002,N1A,,2024-12-31,EXPIRED,LLC,Valid Registration,omit,serial-sample\n"
    )
    return path


def test_cutoff_keeps_only_last_baseline_and_preserves_missing_names(register):
    histories = owner_history(
        ["a00001", "A00002"], register, "2025-01-01", "2026-01-01"
    )
    records = histories["A00001"]
    assert [r["name"] for r in records] == ["FIRST", None, "SECOND", None]
    assert records[1]["status"] == "Registration pending"
    assert records[2]["observed"] == "2025-04-10"
    assert records[2]["issued"] == "2025-04-09"
    assert histories["A00002"] == []
    assert "omit" not in json.dumps(histories)
    assert "serial-sample" not in json.dumps(histories)


@pytest.mark.parametrize("still_listed", [True, False])
def test_cross_check_final_faa_snapshot(register, tmp_path, still_listed):
    archive = tmp_path / "ReleasableAircraft_2025-12-31.zip"
    with ZipFile(archive, "w") as master:
        master.writestr(
            "MASTER.txt",
            "N-NUMBER,MODE S CODE HEX,NAME,STATUS CODE\n"
            + ("1, A00001 , SECOND , V \n" if still_listed else "1A,A00002,OTHER,V\n"),
        )
    records = owner_history(
        ["A00001"], register, "2025-01-01", "2025-12-31", master=archive
    )["A00001"]
    if still_listed:
        assert records[-1]["confirmed"] == "2025-12-31"
        assert records[-1]["name"] == "SECOND"
    else:
        assert records[-1]["name"] is None
        assert records[-1]["status"] == "Not listed in snapshot"


def test_flight_labels_and_exact_day_adsb_fallback(tmp_path):
    start = datetime(2025, 12, 28, tzinfo=UTC)
    flights = tmp_path / "original.parquet"
    extra = tmp_path / "reconstructed.parquet"
    pl.DataFrame(
        {
            "icao": ["a00001"] * 9,
            "takeoff_time": [
                start + timedelta(hours=h) for h in [-1, 0, 1, 48, 72, 73, 96, 120, 216]
            ],
            "owner": ["EARLY", "ONE", "ONE", "ONE", "TWO", "THREE", "ONE", "", "LATE"],
        }
    ).write_parquet(flights)
    pl.DataFrame(
        {
            "icao": ["a00001"],
            "takeoff_time": [start + timedelta(days=6)],
        }
    ).write_parquet(extra)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"input_files": [str(extra), str(flights)]})
    )
    adsb = tmp_path / "adsb.csv"
    adsb.write_text(
        "time,icao,ownOp\n"
        "2025-12-28T01:00:00,a00001,IGNORE WHEN NAMED\n"
        "2025-12-29T01:00:00,a00001,NO FLIGHT\n"
        "2026-01-02T01:00:00,a00001,FOUR\n"
        "2026-01-03T01:00:00,a00001,FOUR\n"
    )
    history = flight_owners(
        {"A00001"}, tmp_path, "2025-12-28", "2026-01-03", adsb=adsb
    )["A00001"]
    assert [r["name"] for r in history] == ["ONE", "TWO", "THREE", "ONE", "FOUR"]
    assert history[0]["dates"] == ["2025-12-28", "2025-12-30"]
    assert history[0]["source"] == "Flight"
    assert history[1]["first"] == history[2]["last"] == "2025-12-31"
    assert history[-1]["source"] == "ADS-B"
    assert history[-1]["days"] == 2
    assert history[-1]["dates"] == ["2026-01-02", "2026-01-03"]


def test_deregistration_only_ends_the_matching_certificate(register, tmp_path):
    archive = tmp_path / "ReleasableAircraft_2025-12-31.zip"
    with ZipFile(archive, "w") as master:
        master.writestr(
            "MASTER.txt",
            "N-NUMBER,MODE S CODE HEX,NAME,STATUS CODE\n1A,A00002,OTHER,V\n",
        )
        master.writestr(
            "DEREG.txt",
            "MODE S CODE HEX,SERIAL-NUMBER,CERT-ISSUE-DATE,CANCEL-DATE\n"
            "A00001,serial-sample,20250409,20250612\n"
            "A00001,another,20250409,20250413\n"
            "A00001,serial-sample,20240409,20251001\n",
        )
    records = owner_history(
        ["A00001"], register, "2025-01-01", "2025-12-31", master=archive
    )["A00001"]
    assert records[-1]["observed"] == "2025-06-12"
    assert records[-1]["status"] == "Registration cancelled"
    assert records[-1]["name"] is None
    assert "serial-sample" not in json.dumps(records)


def test_historical_cancellation_before_a_new_master_listing(register, tmp_path):
    with register.open("a") as f:
        f.write(
            "2025-05-01,A00001,N1,2025-04-09,2030-04-30,SECOND,LLC,Valid Registration,omit,serial-sample\n"
            "2025-08-01,A00001,N1,2025-07-20,2031-07-31,REPLACEMENT,LLC,Valid Registration,omit,new-serial\n"
        )
    archive = tmp_path / "ReleasableAircraft_2025-12-31.zip"
    with ZipFile(archive, "w") as master:
        master.writestr(
            "MASTER.txt",
            "N-NUMBER,MODE S CODE HEX,NAME,STATUS CODE\n1,A00001,REPLACEMENT,V\n",
        )
        master.writestr(
            "DEREG.txt",
            "MODE S CODE HEX,SERIAL-NUMBER,CERT-ISSUE-DATE,CANCEL-DATE\n"
            "A00001,serial-sample,20250409,20250612\n"
            "A00001,new-serial,20250409,20250514\n"
            "A00002,serial-sample,20250409,20250515\n",
        )
    records = owner_history(
        ["A00001"], register, "2025-01-01", "2025-12-31", master=archive
    )["A00001"]
    assert [
        r["observed"] for r in records if r["status"] == "Registration cancelled"
    ] == ["2025-06-12"]
    assert records[-2]["name"] is None
    assert records[-1]["name"] == "REPLACEMENT"
    assert records[-1]["confirmed"] == "2025-12-31"
    assert "serial" not in json.dumps(records)
