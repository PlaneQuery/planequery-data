"""UTC day observations must never turn into an unconditional mapping."""

import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.local import flight_paths, prepare
from pia.registration_days import (
    registration_days,
    registration_reports,
    unresolved_observations,
)
from pia.solver import IdentitySolver, Policy
from scripts.pia.evaluate_local import evaluate

START = datetime(2026, 1, 1, tzinfo=UTC)
ALIAS = "a22222"


def day(offset):
    return START.date() + timedelta(days=offset)


def leg(offset, call="", *, code=ALIAS, hour=12, pia=True, category="A2"):
    t = START + timedelta(days=offset, hours=hour)
    return Flight(
        code,
        t,
        t + timedelta(hours=1),
        "AAA",
        "BBB",
        callsign=call,
        pia=pia,
        category=category,
    )


def records(*observations):
    return pl.DataFrame(
        [(ALIAS, day(d), reg) for d, reg in observations],
        schema=["pia_icao", "day", "registration"],
        orient="row",
    )


def test_conservative_later_call_can_confirm_a_new_certificate():
    code = n_number_to_icao("N10A")
    record = {
        "icao": code,
        "registration_number": "N10A",
        "day": day(1),
        "certificate_issue_date": day(0),
        "aircraft_manufacturer": "TEST",
        "aircraft_model": "TYPE",
        "serial_number": "123",
        "openairframes_id": "UNIQUE",
    }

    def selected(*rows, first=0, named=8, count=10, other=None, published=1):
        legs = [leg(first + 4 * n, "N10A" if n == named else "") for n in range(count)]
        broadcast = None
        if named is None:
            broadcast = pl.DataFrame(
                {"pia_icao": [ALIAS], "day": [day(32)], "callsign": ["N10A"]}
            )
        solver = IdentitySolver(
            flights_to_flights_df(legs),
            callsign_observations=broadcast,
            aircraft_register=pl.DataFrame([{**record, "day": day(published)}, *rows]),
        )
        if other:
            solver.add_batch(flights_to_flights_df([other]))
        result = solver.resolve()
        assert result["accepted"].item()
        assert result["predicted_icao"].item() == code
        strict = solver.resolve(Policy(conservative=True))
        assert strict["accepted"].equals(
            solver.conservative_selection(result)["conservative"]
        )
        return strict["accepted"].item()

    assert selected()
    assert selected({**record, "day": day(20)})
    assert selected(published=14)
    assert not selected(published=15)
    assert not selected(published=-1)
    assert not selected(first=1)
    assert not selected(named=0)
    assert not selected(named=None)
    assert not selected(count=1, named=0)
    assert not selected({**record, "certificate_issue_date": day(-90)})
    assert not selected({**record, "serial_number": "999"})
    assert not selected(
        {**record, "icao": n_number_to_icao("N10B"), "registration_number": "N10B"}
    )
    assert not selected(other=leg(2, "N10A", code="a00001", pia=False))


def test_single_named_flight_needs_a_unique_preexisting_certificate():
    code = n_number_to_icao("N10A")
    record = {
        "icao": code,
        "registration_number": "N10A",
        "day": day(-1),
        "certificate_issue_date": day(-10),
        "aircraft_manufacturer": "TEST",
        "aircraft_model": "TYPE",
        "serial_number": "123",
        "openairframes_id": "UNIQUE",
    }
    flight = leg(0, "N10A")

    def selected(*rows, flights=None, extra=None, other=None):
        solver = IdentitySolver(
            flights_to_flights_df(flights or [flight]),
            callsign_observations=extra,
            aircraft_register=pl.DataFrame(rows or [record]),
        )
        if other:
            solver.add_batch(flights_to_flights_df([other]))
        result = solver.resolve(Policy(conservative=True))
        return result.filter(pl.col("pia_icao") == ALIAS)["accepted"].item()

    assert selected()
    assert not selected({**record, "day": day(0)})
    assert not selected({**record, "certificate_issue_date": day(0)})
    assert not selected({**record, "certificate_issue_date": None})
    assert not selected({**record, "serial_number": ""})
    assert not selected(record, {**record, "serial_number": "456"})
    assert not selected(
        record,
        {**record, "icao": n_number_to_icao("N10B"), "registration_number": "N10B"},
    )
    assert not selected(flights=[flight, flight])
    assert not selected(flights=[leg(0, "N10A", category="A0")])
    assert not selected(flights=[leg(0, "N10A", hour=23)])
    other_claim = pl.DataFrame(
        {"pia_icao": [ALIAS], "day": [day(0)], "callsign": ["N10A"]}
    )
    assert not selected(extra=other_claim.with_columns(callsign=pl.lit("ABC123")))
    assert not selected(extra=other_claim.with_columns(pia_icao=pl.lit("a22223")))
    assert not selected(flights=[leg(0)], extra=other_claim)
    assert not selected(other=leg(1, "N10A", code="a00001", pia=False))
    assert not selected(other=leg(0, "N10A", code=code, pia=False))


def solve(rows, *, other=(), callsigns=None, plans=None):
    pia = flights_to_flights_df(rows)
    ordinary = flights_to_flights_df(list(other))
    solver = IdentitySolver(
        pia, callsign_observations=callsigns, registration_observations=plans
    )
    solver.add_batch(ordinary)
    choices = solver.resolve()
    before = choices.clone()
    result = registration_days(
        pia,
        ordinary.lazy(),
        choices,
        excluded_icaos=set(),
        callsigns=callsigns,
        plans=plans,
    )
    assert choices.equals(before)
    assert set(result["pia_icao"]).isdisjoint(choices.filter("accepted")["pia_icao"])
    return result


def test_mixed_aircraft_keep_raw_dates_separate_from_supported_days():
    rows = [leg(d) for d in (0, 1)] + [leg(d, category="A1") for d in (2, 3)]
    pia = flights_to_flights_df(rows)
    plans = records((0, "N1"), (2, "N2")).with_columns(
        via_route=pl.Series([False, True])
    )
    result = IdentitySolver(pia, registration_observations=plans).resolve()
    claims = unresolved_observations(pia, result, plans=plans, excluded_icaos=set())
    assert claims.rows() == [
        (ALIAS, day(0), "a00001", "flight_plan", "mixed_categories")
    ]
    assert solve(rows, plans=plans).is_empty()


def test_date_specific_evidence_never_extends_to_gaps_or_other_targets():
    rows = [
        leg(0, "N1"),
        leg(0, hour=16),
        leg(1),
        leg(2, " n1 "),
        leg(3),
        leg(5),
        leg(6, "N1A"),
        leg(7),
    ]
    # On day 5 the earlier target is flying at the same time. That does not
    # contradict the observation of a different target on that date.
    result = solve(
        list(reversed(rows)),
        other=[leg(5, code="a00001", pia=False)],
        plans=records((6, "N1A"), (5, "N1A"), (5, "N1A")),
    )
    assert set(result["conflict"]) == {"conflicting_registrations"}
    assert result.drop("conflict").rows() == [
        (ALIAS, day(0), "a00001", "callsign", 2, 2),
        (ALIAS, day(2), "a00001", "callsign", 2, 1),
        (ALIAS, day(5), "a00002", "flight_plan", 2, 1),
        (ALIAS, day(6), "a00002", "callsign+flight_plan", 2, 1),
    ]


@pytest.mark.parametrize("conflict", [0, 1, 2])
def test_conflict_breaks_support_even_on_a_day_without_flights(conflict):
    raw = records((conflict, "N1A")).rename({"registration": "callsign"})
    assert solve([leg(0, "N1"), leg(2, "N1")], callsigns=raw).is_empty()


def test_direct_observations_must_cover_every_competing_target():
    rows = [leg(0, "N1"), leg(1, "N1")]
    assert solve(rows).is_empty()  # Already resolved for the whole window.
    plans = records((2, "N1A")).with_columns(via_route=pl.lit(True))
    assert solve(rows, plans=plans).is_empty()
    with pytest.raises(ValueError, match="day column"):
        solve(rows, plans=records((2, "N1A")).drop("day"))
    with pytest.raises(ValueError, match="Missing observation day"):
        solve(rows, plans=records((2, "N1A")).with_columns(day=pl.lit(None)))


def test_multiple_messages_and_flights_on_one_day_cannot_confirm_each_other():
    assert solve(
        [leg(0), leg(0, hour=16), leg(1, "N1A")],
        plans=records((0, "N1"), (0, "N1")),
    ).is_empty()


def test_no_overnight_extrapolation_or_partial_flight_days():
    rows = [
        leg(0, "N1"),
        leg(1, "N1"),
        leg(2, "N1"),
        leg(2, hour=23.5),
        leg(3, "N1"),
        leg(4, "N1A"),
    ]
    result = solve(rows)
    assert result["day"].to_list() == [day(0), day(1)]
    assert result["support_days"].to_list() == [2, 2]


@pytest.mark.parametrize(
    "variant",
    ["valid", "arrival_gap", "unlabelled", "partial", "overlap", "next_alias", "one"],
)
def test_direct_departures_count_overnight_flights_once_and_check_both_dates(variant):
    rows = [
        leg(0, "N1"),
        leg(1, "N1"),
        leg(4, "" if variant == "unlabelled" else "N1A", hour=23.5),
    ]
    if variant != "one":
        rows.append(leg(6, "N1A", hour=23.5))
    if variant == "partial":
        rows.append(leg(4, "", hour=15))
    if variant == "next_alias":
        rows.extend(
            [
                leg(5, "N1A", hour=0.25, code="a33333"),
                leg(8, "N1A", code="a33333"),
                leg(9, "N1", code="a33333"),
            ]
        )
    ordinary = flights_to_flights_df(
        [leg(5, code="a00002", hour=0.25, pia=False)] if variant == "overlap" else []
    )
    pia = flights_to_flights_df(rows)
    plans = records((4, "N1A"), (5, "N1" if variant == "arrival_gap" else "N1A"))
    solver = IdentitySolver(pia, registration_observations=plans)
    solver.add_batch(ordinary)
    decisions = solver.resolve()
    reports = registration_reports(
        pia, ordinary.lazy(), decisions, excluded_icaos=set(), plans=plans
    )
    assert reports.days.filter(pl.col("pia_icao") == ALIAS)["day"].to_list() == [
        day(0),
        day(1),
    ]
    legs = reports.named_departures.filter(pl.col("pia_icao") == ALIAS)
    expected = [0, 1, 4, 6] if variant == "valid" else [0, 1]
    assert legs["day"].to_list() == list(map(day, expected))
    assert legs["flight_rows"].sum() == len(expected)
    assert set(legs["source"]) == {"flight_callsign"}


def test_a_conflicting_ordinary_history_or_accepted_alias_cannot_support_a_date():
    rows = [leg(0, "N1"), leg(1, "N1"), leg(2, "N1A")]
    assert solve(rows, other=[leg(0, code="a00001", pia=False)]).is_empty()
    assert solve(rows, other=[leg(0, code=" A00001 ", pia=False)]).is_empty()
    assert solve(rows + [leg(0, "N1", code="a33333")]).is_empty()
    assert solve(
        rows, other=[leg(3, code="a00001", pia=False, category="A3")]
    ).is_empty()


def test_competing_date_claims_cannot_share_a_simultaneous_flight():
    rows = [
        leg(d, call, code=i)
        for i in [ALIAS, "a33333"]
        for d, call in enumerate(["N1", "N1", "N1A"])
    ]
    assert solve(rows).is_empty()


def test_timing_conflict_can_only_support_separate_intervals():
    # The first ordinary flight overlaps the alias. The second is on a
    # different day from every alias flight and still splits the interval.
    rows = [leg(d, "N1") for d in (0, 2, 3, 5, 6, 7)]
    other = [leg(d, code="a00001", pia=False) for d in (0, 4)]
    result = solve(rows, other=other)
    assert set(result["conflict"]) == {"registration_overlap"}
    assert result["day"].to_list() == [day(d) for d in (2, 3, 5, 6, 7)]
    assert result["support_days"].to_list() == [2, 2, 3, 3, 3]
    assert result.equals(solve(rows[::-1], other=other[::-1]))


@pytest.mark.parametrize("hour", [1, 12, 18])
def test_ordinary_activity_earlier_or_later_the_same_day_blocks_a_timing_claim(hour):
    other = [
        leg(0, code="a00001", pia=False),
        leg(2, code="a00001", pia=False, hour=hour),
    ]
    assert solve([leg(i, "N1") for i in range(4)], other=other).is_empty()


def test_overnight_ordinary_activity_limits_both_dates_after_a_conflict():
    rows = [leg(d, "N1") for d in range(6)]
    other = [
        leg(0, code="a00001", pia=False),
        leg(2, code="a00001", pia=False, hour=23.5),
    ]
    result = solve(rows, other=other)
    assert result["day"].to_list() == [day(4), day(5)]


def test_another_registered_alias_breaks_timing_support_without_a_direct_overlap():
    other = [leg(0, code="a00001", pia=False)]
    rows = [leg(i, "N1") for i in (0, 1, 3)]
    assert len(solve(rows, other=other)) == 2
    # A known use of the same registration falls between the dates.
    intervening = leg(2, "N1", code="a33333")
    assert solve([*rows, intervening], other=other).is_empty()
    # A competing direct observation from an unresolved alias breaks the
    # sequence even when that alias lacks enough days for its own report.
    conflicting = leg(4, "N1A", code="a33333")
    assert solve([*rows, intervening, conflicting], other=other).is_empty()


def test_timing_record_incompatible_with_the_ordinary_category_stays_unresolved():
    other = [leg(0, code="a00001", pia=False, category="A3")]
    assert solve([leg(i, "N1") for i in range(3)], other=other).is_empty()


def test_an_ineligible_competing_address_can_still_break_timing_support():
    other = [leg(0, code="a00001", pia=False)]
    rows = [leg(i, "N1") for i in (0, 1, 3)]
    # A route match can veto the other address's own date claims, but its
    # broadcast on day two is still evidence of a competing use of N1.
    plan = records((4, "N1A")).with_columns(
        pia_icao=pl.lit("a33333"), via_route=pl.lit(True)
    )
    assert solve(
        [*rows, leg(2, "N1", code="a33333")], other=other, plans=plan
    ).is_empty()


def test_bounded_evaluation_uses_only_dated_evidence_and_preserves_main_results(
    tmp_path,
):
    root, prepared = tmp_path / "raw", tmp_path / "prepared"
    path = root / "year=2026/month=01/day=01/data.parquet"
    path.parent.mkdir(parents=True)
    flights_to_flights_df([leg(i) for i in range(4)]).write_parquet(path)
    prepare(flight_paths(root, None, None), prepared, set())
    plan = tmp_path / "plans.parquet"
    records((0, "N1"), (1, "N1"), (2, "N1A"), (3, "N1A")).write_parquet(plan)
    output = tmp_path / "current"
    metrics = evaluate(
        prepared, output, plans=plan, as_of=day(2), dated_registrations=True
    )
    assert pl.read_csv(output / "accepted.csv").is_empty()
    supported = pl.read_csv(output / "registration_days.csv", try_parse_dates=True)
    assert supported["day"].to_list() == [day(0), day(1)]
    summary = json.loads((output / "registration_days.json").read_text())
    assert summary["catalogue_addresses"] == 0
    assert summary["catalogue_by_conflict"] == {}
    assert summary["outside_catalogue_address_days"] == 2
    assert summary["as_of"] == str(day(2))
    assert evaluate(prepared, tmp_path / "plain", plans=plan, as_of=day(2)) == metrics
    evaluate(prepared, output, check_plans=plan, dated_registrations=True)
    assert pl.read_csv(output / "registration_days.csv").is_empty()
