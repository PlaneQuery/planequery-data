from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from scripts.pia import audit_scheduled


@pytest.fixture()
def airline(tmp_path, monkeypatch):
    def airports(*_):
        return {
            "KAAA": ("AAA", ZoneInfo("America/Los_Angeles")),
            "KBBB": ("BBB", ZoneInfo("America/Chicago")),
        }

    monkeypatch.setattr(audit_scheduled, "_airports", airports)
    # Local evening on the west coast and just after midnight at destination.
    start = datetime(2026, 2, 1, 4, 45, tzinfo=UTC).replace(tzinfo=None)
    flights = pl.DataFrame(
        [
            {
                "icao": "a01111",
                "callsign": "AAL8",
                "takeoff_airport_ident": "KAAA",
                "landing_airport_ident": "KBBB",
                "takeoff_time": start - timedelta(days=d),
                "landing_time": start + timedelta(minutes=90, days=-d),
            }
            for d in range(3)
        ]
    )
    entries = pl.DataFrame(
        [
            {
                "OP_UNIQUE_CARRIER": "AA",
                "OP_CARRIER_FL_NUM": 8,
                "ORIGIN": "AAA",
                "DEST": "BBB",
                "FL_DATE": f"01/{d}/2026 12:00:00 AM",
                "TAIL_NUM": "N2",
                "CANCELLED": 0,
                "DIVERTED": 0,
                "WHEELS_OFF": "2045",
                "WHEELS_ON": "0015",
                "AIR_TIME": 90,
            }
            for d in (29, 30, 31)
        ]
    )
    path = tmp_path / "year=2026/month=01/T_ONTIME_REPORTING.csv"
    path.parent.mkdir(parents=True)

    def check(table):
        if table is not None:
            table.write_csv(path)
        return audit_scheduled.audit(flights, tmp_path, tmp_path)

    return entries, check


def test_complete_multi_day_agreement_and_competing_records(airline):
    records, check = airline
    assert check(None).is_empty()
    complete = check(records).row(0, named=True)
    assert complete["reported_icao"] == n_number_to_icao("N2")
    assert complete["complete_multi_day"] and complete["matched"] == 3
    assert not check(records.head(2))["complete_multi_day"].item()
    competing = records.tail(1).with_columns(TAIL_NUM=pl.lit("N3"))
    conflict = check(pl.concat([records, competing])).row(0, named=True)
    assert conflict["reported_icao"] is None and not conflict["complete_multi_day"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("CANCELLED", 1),
        ("DIVERTED", 1),
        ("AIR_TIME", 100),
        ("AIR_TIME", float("nan")),
        ("WHEELS_OFF", "2052"),
        ("WHEELS_ON", "0022"),
        ("WHEELS_ON", "2360"),
        ("OP_CARRIER_FL_NUM", 9),
        ("DEST", "CCC"),
        ("OP_UNIQUE_CARRIER", "WN"),
    ],
)
def test_rejects_other_airline_movements(airline, field, value):
    records, check = airline
    assert check(records.with_columns(pl.lit(value).alias(field))).is_empty()
