from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.solver import IdentitySolver

START = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None)
REAL = n_number_to_icao("N2")


def day(k):
    return (START + timedelta(days=k)).date()


def leg(icao, k, call, a, b):
    t = START + timedelta(days=k)
    return Flight(icao, t, t + timedelta(hours=1), a, b, callsign=call)


def case(variant="", *, length=4):
    flights = flights_to_flights_df(
        [
            leg(
                "alias", k, call, "A" if k % 2 == 0 else "B", "B" if k % 2 == 0 else "A"
            )
            for k, call in enumerate(
                ["N2", "N3" if variant == "flight" else "N2"] + ["FLY5"] * (length - 2)
            )
        ]
    )
    calls = [("N2", day(0), 100), ("N2", day(1), 95)]
    if variant == "late_broadcast":
        calls.append(("N2", day(40), 100))
    if variant in {"stray", "repeat", "many", "invalid", "undated", "inside", "edge"}:
        calls.append(
            (
                "N3" if variant == "inside" else "N4",
                day(0 if variant == "edge" else 1) if variant != "undated" else None,
                {"many": 11, "invalid": -1}.get(variant, 5),
            )
        )
        if variant == "repeat":
            calls.append(("N4", day(2), 1))
    calls = pl.DataFrame(
        calls, schema=["callsign", "day", "observations"], orient="row"
    )
    successor = day(length + (12 if variant == "soon" else 13))
    reports = [
        ("N3", None if variant == "missing_day" else successor, variant == "route")
    ]
    if variant != "missing":
        reports.extend(
            ("N2", day(k), False)
            for k in range(0 if length >= 10 else 2, length)
            if variant != "gap" or k != 3
        )
    if variant == "late_plan":
        reports.append(("N2", day(40), False))
    plans = pl.DataFrame(
        reports, schema=["registration", "day", "via_route"], orient="row"
    )
    solver = IdentitySolver(
        flights,
        callsign_observations=calls.with_columns(pia_icao=pl.lit("alias")),
        registration_observations=plans.with_columns(pia_icao=pl.lit("alias")),
    )
    if variant != "absent":
        solver.add_batch(
            flights_to_flights_df(
                [
                    leg(REAL, 1 if variant == "overlap" else -1, "N2", "B", "A"),
                    leg(REAL, length, "N2", "A", "B"),
                ]
            )
        )
    return solver


def test_only_the_observed_period_is_supported():
    solver = case()
    result = solver.resolve().row(0, named=True)
    assert result["accepted"] and result["reason"] == "observed_span"
    assert result["predicted_icao"] == REAL
    assert (result["scope_start"], result["scope_end"]) == (day(0), day(3))
    other = solver.resolve(forbidden_mapping={"alias": REAL}).row(0, named=True)
    assert not other["accepted"] and other["scope_end"] is None


@pytest.mark.parametrize(
    "variant",
    [
        "flight",
        "late_broadcast",
        "soon",
        "missing_day",
        "route",
        "missing",
        "gap",
        "late_plan",
        "absent",
        "overlap",
        "stray",
    ],
)
def test_both_direct_sources_and_independent_continuity_are_required(variant):
    result = case(variant).resolve().row(0, named=True)
    assert not result["accepted"]
    assert result["scope_start"] is result["scope_end"] is None


@pytest.mark.parametrize(
    "variant", ["stray", "repeat", "many", "invalid", "undated", "inside", "edge"]
)
def test_only_a_dated_isolated_minority_can_be_set_aside(variant):
    solver = case(variant, length=10)
    if variant == "stray":
        span = solver.spans["alias"]
        assert not span.every_day and span.isolated == {n_number_to_icao("N4")}
    else:
        assert not solver.spans
    # A long series of filings still needs independently strong flight evidence.
    assert not solver.resolve()["accepted"].any()
