from datetime import UTC, date, datetime

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from scripts.pia.validate_singletons import COLUMNS, validate


def certificate(call):
    return {
        "icao": n_number_to_icao(call),
        "registration_number": call,
        "day": date(2024, 2, 1),
        "certificate_issue_date": date(2024, 1, 20),
        "aircraft_manufacturer": "TEST",
        "aircraft_model": "TYPE",
        "serial_number": call,
        "openairframes_id": call,
    }


def flight(code, call):
    return (
        code,
        call,
        "A1",
        datetime(2024, 3, 2, 2, tzinfo=UTC),
        datetime(2024, 3, 2, 3, tzinfo=UTC),
    )


def rows(*flights):
    return pl.DataFrame(flights, schema=list(COLUMNS), orient="row")


def test_single_flight_validation_checks_all_other_histories():
    register = pl.DataFrame([certificate("N10" + i) for i in "ABCD"])
    query = rows(
        flight(n_number_to_icao("N10A"), " n10a "),
        flight("lost", "N10B"),
        flight("third", "N10C"),
        flight("fourth", "N10D"),
    )
    other = rows(
        flight(n_number_to_icao("N10C"), "ABC123"),
        flight("fifth", "N10D"),
        flight("fifth", "XYZ234"),
    )
    result = validate([query, other], register, set())
    assert result == {
        "ordinary": 6,
        "single_flight": 5,
        "named": 4,
        "certificate": 4,
        "other_broadcaster": 1,
        "ordinary_present": 1,
        "assigned": 2,
        "correct": 1,
        "precision": 0.5,
    }


def test_single_flight_validation_rejects_split_or_contaminated_histories():
    source = rows(flight("a000ab", "N10A"))
    with pytest.raises(ValueError, match="spans"):
        validate([source, rows(flight("A000AB", "N10B"))], pl.DataFrame(), set())
    with pytest.raises(ValueError, match="alias"):
        validate([source], pl.DataFrame(), {"a000ab"})
    assert validate([source], pl.DataFrame(), set())["precision"] is None
