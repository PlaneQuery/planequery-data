from datetime import UTC, date, datetime, timedelta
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
    ("call", "tail", "expected"),
    [
        ("AAY7", "123NV", "N123NV"),
        ("AAY1234", " 321mg ", "N321MG"),
        ("AAY1234", "N123NV", "N123NV"),
        ("AAY1234", "123IO", None),
        ("AAY1234", "012NV", None),
        ("AAY1234", "1234A", None),
        ("AAY1234", None, None),
        ("AAY", "123NV", None),
        ("AAY7A", "123NV", None),
        ("AAL1234", "123NV", None),
        ("AAL1234", "N123NV", "N123NV"),
    ],
)
def test_missing_country_letter_is_carrier_and_format_specific(call, tail, expected):
    assert audit_scheduled.reported_icao(call, tail) == n_number_to_icao(expected)


@pytest.mark.parametrize(
    ("scheduled", "delay", "taxi", "off", "expected"),
    [
        (2359, -4, 16, 11, date(2026, 2, 1)),
        (2005, 224, 11, 2400, date(2026, 2, 1)),
        (2235, 72, 28, 15, date(2026, 2, 1)),
        (2359, 1460, 5, 24, date(2026, 2, 2)),
        (10, -24, 5, 2351, date(2026, 1, 30)),
        (2350, -5, 10, 2355, date(2026, 1, 31)),
        (2360, 0, 10, 10, None),
        (700, float("nan"), 10, 710, None),
    ],
)
def test_service_day_to_local_takeoff_day(scheduled, delay, taxi, off, expected):
    table = pl.DataFrame(
        {
            "FL_DATE": ["1/31/2026 12:00:00 AM"],
            "CRS_DEP_TIME": [scheduled],
            "DEP_DELAY": [delay],
            "TAXI_OUT": [taxi],
            "WHEELS_OFF": [off],
        }
    )
    assert (
        table.select(audit_scheduled._takeoff_day(set(table.columns))).item()
        == expected
    )


def test_after_midnight_uses_previous_month_and_rejects_next_aircraft(
    tmp_path, monkeypatch, airline
):
    records, _ = airline
    monkeypatch.setattr(
        audit_scheduled,
        "_airports",
        lambda *_: {"KAAA": ("AAA", UTC), "KBBB": ("BBB", UTC)},
    )
    start = datetime(2026, 2, 1, 0, 11, tzinfo=UTC)
    flights = pl.DataFrame(
        {
            "icao": ["a01111", "a01111"],
            "callsign": ["UNRELATED", "AAY7"],
            "takeoff_airport_ident": ["KAAA"] * 2,
            "landing_airport_ident": ["KBBB"] * 2,
            "takeoff_time": [start] * 2,
            "landing_time": [start + timedelta(minutes=90)] * 2,
        }
    )
    for m, day, tail in [(1, "1/31/2026", "123NV"), (2, "2/1/2026", "456NV")]:
        folder = tmp_path / f"year=2026/month={m:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        records.head(1).with_columns(
            FL_DATE=pl.lit(day),
            OP_UNIQUE_CARRIER=pl.lit("G4"),
            OP_CARRIER_FL_NUM=pl.lit(7),
            TAIL_NUM=pl.lit(tail),
            CRS_DEP_TIME=pl.lit("2359"),
            DEP_DELAY=pl.lit("-4.00"),
            TAXI_OUT=pl.lit("16.00"),
            WHEELS_OFF=pl.lit("0011"),
            WHEELS_ON=pl.lit("0141"),
        ).write_csv(folder / "T_ONTIME_REPORTING.csv")
    assert list(audit_scheduled.matched_reports(flights, tmp_path, tmp_path)) == [
        ("a01111", 1, date(2026, 2, 1), n_number_to_icao("N123NV"), 0.0)
    ]
    # Removing the intended report must leave an abstention even though
    # the next aircraft has identical clocks, flight number and airports.
    (tmp_path / "year=2026/month=01/T_ONTIME_REPORTING.csv").unlink()
    assert audit_scheduled.audit(flights, tmp_path, tmp_path).is_empty()


def test_midnight_tolerance_does_not_join_flights_almost_a_day_apart():
    day = date(2026, 2, 1)
    assert list(audit_scheduled._departure_windows(day, 60)) == [
        (day, 60),
        (date(2026, 1, 31), 86460),
    ]
    row = {
        "off": 60,
        "on": 3600,
        "duration": 3600,
        "WHEELS_OFF": 2359,
        "WHEELS_ON": 100,
        "AIR_TIME": 60,
    }
    assert audit_scheduled._error(row) > 86000
    assert audit_scheduled._error({**row, "off": 86460}) == 120
    assert audit_scheduled._error({**row, "WHEELS_OFF": 2400}) == 60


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
