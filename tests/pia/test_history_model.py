import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from flights.flight_type import Flight, flights_to_flights_df
from pia.altimetry import Altitudes
from pia.equipment import Profile
from pia.history import History, Leg
from pia.history_model import (
    _COLUMNS,
    _EXTENDED,
    Assessment,
    HistoryModel,
    ModelPair,
    features,
)
from pia.history_review import (
    HistoryReview,
    competing_history,
    confirmed_history,
    incomplete_history,
    isolated_change,
    separate_sites,
    short_rotorcraft_history,
    sparse_pair,
    uncertain_without_model,
    weak_shuttle,
)
from pia.resolver import resolve_pia_mappings
from pia.signature_model import _COLUMNS as SIGNATURE_COLUMNS
from pia.signature_model import ChangeScores, Measurements, SignatureModel
from pia.signatures import FIELDS, summarize
from pia.solver import Decision, IdentitySolver, Policy
from scripts.pia.train_history import (
    _blocks,
    _trips,
    examples,
    signature_examples,
    train,
)


def leg(code, hour, origin, arrival):
    departure = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None) + timedelta(
        hours=hour
    )
    return Flight(
        code,
        departure,
        departure + timedelta(hours=1),
        origin,
        arrival,
        pia=code.startswith("pia"),
        ladd=True,
    )


def solver_with_rivals():
    solver = IdentitySolver(flights_to_flights_df([leg("pia", 4, "B", "C")]))
    for target in ["r", "s", "t"]:
        solver.add_batch(flights_to_flights_df([leg(target, 2, "A", "B")]))
    return solver


def test_unassisted_schedule_must_explain_more_gaps_than_it_creates():
    base = solver_with_rivals().evidence["pia"][0]
    evidence = replace(
        base,
        pia_flights=12,
        real_flights=30,
        switches=5,
        matches=4,
        breaks=1,
        shared_routes=2,
        away_switch_airports=0,
    )
    decision = Decision("r", "history", 24, 13)
    uncertain = uncertain_without_model
    assert uncertain(evidence, decision, Policy())
    assert not uncertain(replace(evidence, breaks=2), decision, Policy())
    assert not uncertain(replace(evidence, shared_routes=3), decision, Policy())
    assert not uncertain(evidence, replace(decision, profile_adjustment=2), Policy())

    local = replace(evidence, breaks=0, matches=5)
    assert not uncertain(local, replace(decision, margin=12), Policy())
    assert uncertain(local, replace(decision, margin=11), Policy())
    assert not uncertain(
        replace(local, away_switch_airports=1), replace(decision, margin=11), Policy()
    )


class FixedScores:
    def __init__(self, *scores):
        self.scores = scores

    def feature_name(self):
        return list(_COLUMNS)

    def num_model_per_iteration(self):
        return 1

    def predict(self, x, *, raw_score, num_threads):
        assert raw_score and len(x) == len(self.scores)
        return self.scores


class ExtendedScores(FixedScores):
    def feature_name(self):
        return list(_EXTENDED)


class InstrumentScores:
    def __init__(self, value):
        self.value = value
        self.recent = None

    def scores(self, rows):
        return np.full(len(rows), self.value)

    def change_scores(self, pairs):
        if self.recent is None:
            return {}
        return {(e.pia, e.real): self.recent for e in pairs}


def test_conservative_selection_withholds_a_shuttle_with_a_supported_rival():
    solver = solver_with_rivals()
    decision = solver.resolve().with_columns(
        accepted=pl.lit(True),
        predicted_icao=pl.lit("s"),
        reason=pl.lit("history"),
        matches=pl.lit(6),
        switches=pl.lit(6),
    )
    rival, pair, _ = solver.evidence["pia"]
    solver.evidence["pia"][0] = replace(
        rival, shared_routes=2, matches=1, switches=1, pia_flights=40, real_flights=80
    )
    pair = replace(pair, matches=6, switches=6, shared_routes=1, away_switch_airports=1)
    solver.evidence["pia"][1] = pair
    solver.history_model = HistoryModel(FixedScores(4, 1, 0), InstrumentScores(1))
    guarded = solver.conservative_selection(decision)
    assert not guarded["conservative"].item()
    assert guarded["conservative_exclusion"].item() == "competing_history"
    assert guarded["predicted_icao"].item() == "s"
    assert guarded["accepted"].item()

    solver.evidence["pia"][1] = replace(pair, away_switch_airports=2)
    assert solver.conservative_selection(decision)["conservative"].item()
    solver.evidence["pia"][1] = pair
    solver.history_model = HistoryModel(FixedScores(1, 0), InstrumentScores(1))
    blocked = solver.conservative_selection(decision, forbidden_mapping={"pia": "r"})
    assert blocked["conservative"].item()
    solver.history_model = HistoryModel(FixedScores(4, 1, 0), InstrumentScores(0))
    assert solver.conservative_selection(decision)["conservative"].item()


def test_rival_without_an_airport_connection_needs_a_clear_model_lead():
    solver = solver_with_rivals()
    rival, pair, _ = solver.evidence["pia"]
    pair = replace(pair, matches=6, switches=6, away_switch_airports=0)
    rival = replace(rival, matches=0, switches=1, shared_routes=2)
    best = Assessment(rival, score=5, margin=4, signature=2)
    assert competing_history(pair, best)
    assert not competing_history(pair, best._replace(margin=1))
    assert not competing_history(pair, best._replace(margin=None))
    no_routes = replace(rival, shared_routes=0)
    assert not competing_history(pair, best._replace(evidence=no_routes))


def test_unexplained_gap_at_shared_base_needs_a_second_ranking():
    pair, rival, _ = solver_with_rivals().evidence["pia"]
    pair = replace(
        pair,
        matches=5,
        switches=7,
        same_base=True,
        shared_airports=7,
        shared_routes=4,
        fast=1,
        relative_gap=2,
        ladd=False,
    )
    winner = Assessment(pair, score=2, margin=3, signature=1)
    assert not incomplete_history(pair, winner)
    assert incomplete_history(pair, winner._replace(margin=2))
    assert incomplete_history(pair, winner._replace(score=1.5))
    assert incomplete_history(pair, winner._replace(evidence=rival))
    assert incomplete_history(pair, None)
    for exception in (
        {"matches": 7},
        {"relative_gap": 1.99},
        {"same_base": False},
        {"ladd": True},
    ):
        assert not incomplete_history(replace(pair, **exception), None)


def test_repeated_shuttle_requires_a_clear_model_win():
    solver = solver_with_rivals()
    pair, rival, _ = solver.evidence["pia"]
    pair = replace(
        pair,
        matches=6,
        switches=8,
        shared_airports=3,
        shared_routes=2,
        away_switch_airports=1,
        fast=1,
    )
    best = Assessment(pair, score=2, margin=3, signature=0)
    assert not incomplete_history(pair, best)
    assert not incomplete_history(pair, best._replace(margin=None))
    assert incomplete_history(pair, None)
    assert incomplete_history(pair, best._replace(evidence=rival))
    assert incomplete_history(pair, best._replace(score=1))
    assert incomplete_history(pair, best._replace(margin=2))
    for change in (
        {"switches": 6},
        {"shared_airports": 6},
        {"away_switch_airports": 2},
        {"shared_routes": 3},
        {"fast": 3},
        {"matches": 3, "shared_airports": 2},
    ):
        assert not incomplete_history(replace(pair, **change), None)

    decision = solver.resolve().with_columns(
        accepted=pl.lit(True),
        predicted_icao=pl.lit("r"),
        reason=pl.lit("history"),
        matches=pl.lit(6),
        switches=pl.lit(8),
    )
    solver.evidence["pia"][0] = pair
    withheld = solver.conservative_selection(decision)
    assert withheld["conservative_exclusion"].item() == "incomplete_history"
    assert withheld["accepted"].item() and not withheld["conservative"].item()
    assert withheld["predicted_icao"].item() == "r"
    corroborated = decision.with_columns(shared_callsigns=pl.lit(1))
    assert solver.conservative_selection(corroborated)["conservative"].item()
    # A history ranker can supply this confirmation without the
    # optional daily equipment measurements.
    solver.history_model = HistoryModel(FixedScores(5, 1, 0))
    assert solver.conservative_selection(decision)["conservative"].item()


def test_missing_leg_and_one_distant_match_need_model_support():
    pair = solver_with_rivals().evidence["pia"][0]
    pair = replace(pair, switches=2, matches=1, nearby=0, fast=0, shortest_hours=7)
    winner = Assessment(pair, score=2, margin=3, signature=1)
    assert not incomplete_history(pair, winner)
    assert incomplete_history(pair, winner._replace(score=1))
    assert incomplete_history(pair, winner._replace(margin=2))
    assert not incomplete_history(replace(pair, switches=1), None)
    assert not incomplete_history(replace(pair, fast=1), None)
    assert not incomplete_history(replace(pair, nearby=1), None)


def test_busy_base_counts_include_aircraft_that_cannot_be_candidates():
    def table(code, n=10, category="A1", origin="B"):
        rows = [leg(code, k * 24, origin, "C") for k in range(n)]
        for row in rows:
            row.category = category
        return flights_to_flights_df(rows)

    solver = IdentitySolver(table("pia"))
    solver.add_batch(table("first"))
    solver.add_batch(
        pl.concat(
            [
                table("second"),
                table("brief", 9),
                table("jet", category="A2"),
                table("remote", origin="D"),
            ]
        )
    )
    assert solver.index.base_users == {("B", "A1"): 2, ("B", "A2"): 1, ("D", "A1"): 1}
    assert not solver.evidence.get("pia")


def test_single_slow_connection_at_a_busy_base_needs_more_support():
    candidate, rival, _ = solver_with_rivals().evidence["pia"]
    pair = replace(
        candidate,
        pia_flights=20,
        real_flights=30,
        same_base=True,
        matches=1,
        switches=1,
        fast=0,
        away_switch_airports=0,
        relative_gap=0.5,
    )
    ok = Assessment(pair, score=2.5, margin=3.5, signature=2)
    weak = ok._replace(score=1)
    assert isolated_change(pair, winner=weak, base_users=100)
    assert not isolated_change(pair, winner=weak, base_users=99)
    assert not isolated_change(pair, winner=ok, base_users=100)
    assert isolated_change(pair, winner=ok, base_users=200)
    assert isolated_change(pair, winner=ok._replace(evidence=rival), base_users=100)
    strong = ok._replace(score=5, margin=None)
    assert not isolated_change(pair, winner=strong, base_users=1000)
    assert not isolated_change(pair, base_users=1000)
    for change in [
        {"fast": 1},
        {"same_base": False},
        {"away_switch_airports": 1},
        {"switches": 2},
    ]:
        assert not isolated_change(replace(pair, **change), winner=weak, base_users=500)


def test_a_single_match_can_be_ambiguous_even_with_a_short_wait():
    candidate, rival, _ = solver_with_rivals().evidence["pia"]
    meeting = replace(
        candidate,
        pia_flights=20,
        real_flights=20,
        switches=1,
        matches=1,
        ladd=False,
        same_base=False,
        shared_airports=1,
        nearby=0,
        fast=1,
        relative_gap=0.2,
    )
    assert isolated_change(meeting)
    for extra in (
        {"same_base": True},
        {"nearby": 1},
        {"shared_airports": 2},
        {"ladd": True},
        {"real_flights": 9},
    ):
        assert not isolated_change(replace(meeting, **extra))
    base = replace(meeting, same_base=True, shortest_hours=24, fast=0)
    close = Assessment(base, score=1.5, margin=1, signature=0)
    assert isolated_change(base, winner=close)
    assert not isolated_change(replace(base, shortest_hours=23), winner=close)
    for other in (
        close._replace(margin=None),
        close._replace(score=2),
        close._replace(margin=3),
        close._replace(evidence=rival),
    ):
        assert not isolated_change(base, winner=other)
    late = replace(base, relative_gap=2)
    assert isolated_change(late, profile_adjustment=-1)
    assert not isolated_change(late, profile_adjustment=0)
    assert not isolated_change(replace(late, nearby=1), profile_adjustment=-1)


def test_remote_sparse_changes_are_inconclusive_even_with_a_strong_model():
    pair = replace(
        solver_with_rivals().evidence["pia"][0],
        pia_flights=14,
        real_flights=13,
        switches=2,
        matches=1,
        shared_routes=1,
        shortest_hours=7 * 24,
        nearby=0,
        fast=0,
    )

    def reject(**changes):
        e = replace(pair, **changes)
        return incomplete_history(e, Assessment(e, score=4, margin=7, signature=3))

    assert reject()
    assert reject(pia_flights=8, shared_routes=3, matches=3, switches=6)
    assert reject(real_flights=9, shared_routes=2)
    assert not reject(real_flights=10, shared_routes=2)
    assert not reject(shortest_hours=6 * 24)
    assert not reject(matches=2, switches=3)
    assert not reject(switches=1, matches=0)
    short = {"shortest_hours": 3, "fast": 1, "shared_routes": 2}
    assert reject(pia_flights=2, longest_hours=7 * 24, **short)
    assert reject(real_flights=2, longest_hours=7 * 24, **short)
    assert not reject(pia_flights=3, longest_hours=7 * 24, **short)
    assert not reject(pia_flights=2, longest_hours=6 * 24, **short)
    assert not reject(pia_flights=2, longest_hours=7 * 24, matches=2, **short)


def test_short_helicopter_history_needs_measurements_and_a_reliable_connection():
    solver = solver_with_rivals()
    pair, rival, _ = solver.evidence["pia"]
    pair = replace(pair, pia_flights=19, real_flights=35, fast=0, ladd=False)
    winner = Assessment(pair, score=2, margin=3, signature=1)
    assert short_rotorcraft_history(pair, winner)
    assert not short_rotorcraft_history(replace(pair, pia_flights=20), None)
    assert not short_rotorcraft_history(replace(pair, away_switch_airports=2), None)
    for other in (replace(pair, fast=1), replace(pair, ladd=True)):
        best = winner._replace(evidence=other)
        assert not short_rotorcraft_history(other, best)
        assert short_rotorcraft_history(other, None)
        assert short_rotorcraft_history(other, best._replace(signature=0))
        assert short_rotorcraft_history(other, best._replace(evidence=rival))
        assert short_rotorcraft_history(other, best._replace(margin=2))

    decision = solver.resolve().with_columns(
        accepted=pl.lit(True), predicted_icao=pl.lit("r"), reason=pl.lit("history")
    )
    solver.index.aliases["pia"].category = "A7"
    strict = solver._conservative_selection(decision, {}, {"pia": winner})
    assert strict["conservative_exclusion"].item() == "isolated_change"
    assert strict["accepted"].item() and not strict["conservative"].item()
    # Another airport removes the first objection. The helicopter still
    # needs stronger confirmation because one history is short.
    winner = winner._replace(evidence=replace(pair, shared_airports=2))
    strict = solver._conservative_selection(decision, {}, {"pia": winner})
    assert strict["conservative_exclusion"].item() == "short_rotorcraft_history"
    assert strict["accepted"].item() and not strict["conservative"].item()
    assert strict["predicted_icao"].item() == "r"


def test_slow_helicopter_transitions_need_an_independent_lead():
    def check(evidence, assessment):
        return incomplete_history(evidence, assessment, rotorcraft=True)

    solver = solver_with_rivals()
    pair, rival, _ = solver.evidence["pia"]
    pair = replace(
        pair,
        pia_flights=24,
        real_flights=40,
        matches=4,
        switches=5,
        shared_routes=7,
        away_switch_airports=1,
        shortest_hours=5,
    )
    winner = Assessment(pair, score=3, margin=4, signature=2)
    assert not check(pair, winner)
    assert check(pair, winner._replace(evidence=rival))
    assert check(pair, winner._replace(score=1))
    assert check(pair, winner._replace(margin=2))
    assert check(pair, None)
    assert not check(replace(pair, shortest_hours=4), None)
    assert not check(replace(pair, switches=4), None)

    # A model-only match on shared routes need not be among the
    # ordinary candidates returned by the airport index.
    decision = solver.resolve().with_columns(
        accepted=pl.lit(True),
        predicted_icao=pl.lit("r"),
        reason=pl.lit("model_history"),
        matches=pl.lit(0),
        switches=pl.lit(1),
    )
    isolated = replace(pair, matches=0, switches=1, away_switch_airports=0)
    best = winner._replace(evidence=isolated)
    solver.evidence["pia"].clear()
    solver.index.aliases["pia"].category = "A7"

    def checked(assessment):
        return solver._conservative_selection(decision, {}, {"pia": assessment})

    result = checked(best)
    assert result["conservative_exclusion"].item() == "incomplete_history"
    assert not result["conservative"].item()
    assert result["accepted"].item()
    assert checked(best._replace(margin=6))["conservative"].item()
    assert checked(best._replace(margin=None))["conservative"].item()
    solver.index.aliases["pia"].category = "A1"
    assert checked(best)["conservative"].item()


def test_conservative_selection_checks_equipment_on_the_selected_pair():
    solver = solver_with_rivals()
    decision = solver.resolve().with_columns(
        accepted=pl.lit(True),
        predicted_icao=pl.lit("s"),
        reason=pl.lit("history"),
        matches=pl.lit(5),
        switches=pl.lit(5),
    )
    pair = replace(
        solver.evidence["pia"][1],
        same_base=True,
        matches=5,
        switches=5,
        breaks=0,
        away_switch_airports=0,
        shared_callsigns=0,
    )
    assert pair.real == "s"
    solver.evidence["pia"][1] = pair
    assert solver.conservative_selection(decision)["conservative"].item()

    class Signals(InstrumentScores):
        def scores(self, rows):
            return np.array([self.value if e.real == "s" else 3 for e in rows])

    signals = Signals(-2)
    solver.history_model = HistoryModel(ExtendedScores(10, 4, 3), signals)
    checked = solver.conservative_selection(decision)
    assert checked["accepted"].item()
    assert not checked["conservative"].item()
    assert checked["conservative_exclusion"].item() == "inconsistent_equipment"
    for extra in (
        {"matches": 3},
        {"shared_callsigns": 1},
        {"away_switch_airports": 1},
        {"breaks": 1},
        {"same_base": False},
    ):
        solver.evidence["pia"][1] = replace(pair, **extra)
        assert solver.conservative_selection(decision)["conservative"].item()
    solver.evidence["pia"][1] = pair
    signals.value = 0
    assert solver.conservative_selection(decision)["conservative"].item()


def test_slower_history_can_have_a_strong_equipment_rival():
    solver = solver_with_rivals()
    first, second, _ = solver.evidence["pia"]
    common = {
        "fast": 0,
        "nearby": 0,
        "shared_routes": 2,
        "shared_airports": 4,
        "pia_flights": 30,
        "real_flights": 40,
        "same_base": True,
    }
    chosen = replace(first, shortest_hours=60, **common)
    rival = replace(second, shortest_hours=50 * 24, **common)
    solver.evidence["pia"][:2] = [chosen, rival]
    decision = solver.resolve().with_columns(
        accepted=pl.lit(True),
        predicted_icao=pl.lit("r"),
        reason=pl.lit("history"),
        shared_callsigns=pl.lit(0),
    )
    review = HistoryReview(solver)
    assert not review.competing_equipment([chosen], {})

    class Signals(InstrumentScores):
        def scores(self, rows):
            return np.array([self.value if e.real == "s" else 3.1 for e in rows])

    signals = Signals(3.2)
    solver.history_model = HistoryModel(FixedScores(6, -4, -10), signals)
    assert review.competing_equipment([chosen], {}) == {"pia"}
    checked = solver.conservative_selection(decision)
    assert checked["accepted"].item()
    assert checked["predicted_icao"].item() == "r"
    assert checked["conservative_exclusion"].item() == "competing_equipment"
    assert not checked["conservative"].item()
    assert not review.competing_equipment([chosen], {"pia": "s"})
    for stronger in (replace(chosen, fast=1), replace(chosen, matches=4, switches=4)):
        assert not review.competing_equipment([stronger], {})
    for change in (
        {"matches": 0},
        {"switches": 2},
        {"shared_routes": 0},
        {"implausible_switch": True},
    ):
        solver.evidence["pia"][1] = replace(rival, **change)
        assert not review.competing_equipment([chosen], {})
    solver.evidence["pia"][1] = rival
    signals.value = 3
    assert not review.competing_equipment([chosen], {})


def test_home_returns_need_a_clear_model_win_or_measured_agreement():
    def returns(code, offset):
        return flights_to_flights_df(
            [leg(code, offset + 24 * day, "A", "A") for day in range(10)]
        )

    solver = IdentitySolver(returns("pia", 1))
    solver.add_batch(returns("r", 10))
    solver.add_batch(returns("s", 14))
    decision = solver.resolve().with_columns(
        accepted=pl.lit(True),
        predicted_icao=pl.lit("r"),
        reason=pl.lit("history"),
    )
    pair, rival = solver.evidence["pia"]
    assert pair.matches == pair.switches == 19
    solver.history_model = HistoryModel(FixedScores(2, 1))
    best = Assessment(pair, score=2, margin=3, signature=0)

    def check(winner):
        winners = {"pia": winner} if winner else {}
        return solver._conservative_selection(decision, {}, winners)

    assert check(best)["conservative"].item()
    assert check(best._replace(margin=None))["conservative"].item()
    for weak in (None, best._replace(margin=2), best._replace(evidence=rival)):
        result = check(weak)
        assert not result["conservative"].item()
        assert result["conservative_exclusion"].item() == "uncertain_returns"
        assert result["accepted"].item()
        assert result["predicted_icao"].item() == "r"

    # Use different offsets for the proposed address and the model rival.
    observations = pl.DataFrame(
        {
            "icao": ["pia"] * 5 + ["r"] * 10 + ["s"] * 10,
            "day": [
                date(2025, 1, 1) + timedelta(days=d)
                for n in (5, 10, 10)
                for d in range(n)
            ],
            "offset_ft": [20.0] * 5 + [12.0] * 10 + [100.0] * 10,
        }
    )
    solver.altitudes = Altitudes(observations)
    assert check(best._replace(evidence=rival))["conservative"].item()
    solver.altitudes = Altitudes(observations.filter(pl.col("icao") != "r"))
    assert not check(best._replace(evidence=rival))["conservative"].item()

    # Slow returns with missing connections away from home are a
    # separate risk when the model would choose a different aircraft.
    incomplete = replace(pair, matches=14, breaks=6, away_switch_airports=3)
    solver.evidence["pia"][0] = incomplete
    challenger = best._replace(evidence=rival)
    assert not check(challenger)["conservative"].item()
    assert check(best._replace(evidence=incomplete))["conservative"].item()
    solver.evidence["pia"][0] = replace(incomplete, fast=1)
    assert check(challenger)["conservative"].item()
    solver.evidence["pia"][0] = incomplete
    solver.altitudes = Altitudes(observations)
    assert check(challenger)["conservative"].item()


def _base_history(code, departures, *, arrivals=None, per_day=1):
    legs = []
    for k, lon in enumerate(departures):
        start = (k // per_day) * 86_400_000 + k * 3_600_000
        end_lon = arrivals[k] if arrivals else 1.0
        legs.append(
            Leg(
                code,
                start,
                start + 60_000,
                "HOME",
                "HOME",
                10,
                lon,
                10,
                end_lon,
                "",
                "A7",
                False,
            )
        )
    return History(legs)


def test_separate_sites_need_repeated_concentrated_and_disjoint_endpoints():
    one = [1.0] * 5
    two = [1.01] * 5
    a = _base_history("a", one)
    assert separate_sites(a, _base_history("b", two))
    assert separate_sites(a, _base_history("b", one, arrivals=two))
    # Even a single observed shared departure contradicts separation.
    assert not separate_sites(a, _base_history("b", [*two[:4], 1.001]))
    assert not separate_sites(a, _base_history("b", [*two[:4], None]))
    assert not separate_sites(a, _base_history("b", [*two[:4], float("nan")]))
    assert not separate_sites(a, _base_history("b", two[:4]))
    assert not separate_sites(a, _base_history("b", two, per_day=3))
    # Two outliers make a five-flight sample too diffuse to use.
    assert not separate_sites(a, _base_history("b", [*two[:3], 1.1, 1.2]))
    assert separate_sites(a, _base_history("b", [*two[:4], 1.1]))
    assert not separate_sites(
        _base_history("a", [179.999] * 5), _base_history("b", [-179.999] * 5)
    )


def test_separate_sites_screen_only_unassisted_returns_to_a_common_base():
    def flights(code, start, lon):
        return flights_to_flights_df(
            [leg(code, start + 48 * k, "HOME", "HOME") for k in range(6)]
        ).with_columns(
            first_lat=pl.lit(10.0),
            first_lon=pl.lit(lon),
            last_lat=pl.lit(10.0),
            last_lon=pl.lit(1.0),
        )

    solver = IdentitySolver(flights("pia", 0, 1.0))
    solver.add_batch(flights("s", 24, 1.01))
    assert "s" not in solver.anchor_histories
    decision = solver.resolve().with_columns(
        accepted=pl.lit(True),
        predicted_icao=pl.lit("s"),
        reason=pl.lit("history"),
        switches=pl.lit(11),
        matches=pl.lit(11),
    )
    (pair,) = solver.evidence["pia"]
    assert pair.matches == pair.switches == 11
    checked = solver.conservative_selection(decision)
    assert checked["conservative_exclusion"].item() == "separate_sites"
    assert checked["accepted"].item()
    for extra in ({"shared_callsigns": 1}, {"breaks": 1}, {"away_switch_airports": 1}):
        solver.evidence["pia"][0] = replace(pair, **extra)
        assert solver.conservative_selection(decision)["conservative"].item()


@pytest.mark.parametrize(
    ("minutes", "withhold"),
    [
        ((40, 40, 40), True),
        ((80, 80, 80), True),
        ((40, 40, 60), False),
        ((40, 40, 90), False),
        ((52, 52, 52), False),
        ((60, 60, 60), False),
    ],
)
def test_local_speed_screen_needs_consistent_differences(minutes, withhold):
    def circuit(code, days, durations):
        # Each leg is shorter than 150 km. The long-leg estimates are
        # unavailable, but each directed route occurs several times.
        ports = {"A": (0.0, 0.0), "B": (0.0, 0.9), "C": (0.8, 0.4)}
        rows = []
        for day in days:
            for k, ((a, b), duration) in enumerate(
                zip([("A", "B"), ("B", "C"), ("C", "A")], durations, strict=True)
            ):
                f = leg(code, day * 24 + 3 * k, a, b)
                rows.append(
                    replace(
                        f,
                        landing_time=f.takeoff_time + timedelta(minutes=duration),
                        first_lat=ports[a][0],
                        first_lon=ports[a][1],
                        last_lat=ports[b][0],
                        last_lon=ports[b][1],
                    )
                )
        return flights_to_flights_df(rows)

    solver = IdentitySolver(circuit("pia", [0, 1, 2, 8, 9, 10], (60, 60, 60)))
    solver.add_batch(circuit("s", [3, 4, 5, 6, 7], minutes))
    result = solver.resolve()
    assert result["accepted"].item()
    checked = solver.conservative_selection(result)
    assert checked["conservative"].item() != withhold
    if withhold:
        assert checked["conservative_exclusion"].item() == "different_route_speeds"
        assert not solver.resolve(Policy(conservative=True))["accepted"].item()
        solver.targets["pia"] = {"s"}
        assert solver.conservative_selection(result)["conservative"].item()


def test_two_remote_contacts_can_lose_support_to_a_better_schedule():
    solver = solver_with_rivals()
    decision = solver.resolve().with_columns(
        accepted=pl.lit(True),
        predicted_icao=pl.lit("s"),
        reason=pl.lit("model_history"),
        switches=pl.lit(2),
        matches=pl.lit(2),
    )
    pair = replace(
        solver.evidence["pia"][1],
        switches=2,
        matches=2,
        same_base=False,
        shared_routes=1,
        fast=0,
        nearby=0,
        shared_callsigns=0,
        breaks=0,
        away_switch_airports=0,
    )
    rival = replace(solver.evidence["pia"][0], switches=4, matches=4, shared_routes=1)
    solver.evidence["pia"] = [pair, rival]
    checked = solver.conservative_selection(decision)
    assert checked["conservative_exclusion"].item() == "competing_returns"
    assert solver.conservative_selection(
        decision, forbidden_mapping={"pia": rival.real}
    )["conservative"].item()
    for extra in (
        {"fast": 1},
        {"nearby": 1},
        {"shared_routes": 2},
        {"same_base": True},
        {"away_switch_airports": 1},
        {"breaks": 1},
    ):
        solver.evidence["pia"] = [replace(pair, **extra), rival]
        assert solver.conservative_selection(decision)["conservative"].item()
    for extra in ({"matches": 3}, {"shared_routes": 0}, {"implausible_switch": True}):
        solver.evidence["pia"] = [pair, replace(rival, **extra)]
        assert solver.conservative_selection(decision)["conservative"].item()


def test_profile_and_policy_runs_reuse_only_the_complete_ranking():
    class CountCalls(FixedScores):
        def __init__(self):
            self.sizes = []

        def predict(self, x, **kwargs):
            self.sizes.append(len(x))
            return [8, *([1] * (len(x) - 1))]

    solver = solver_with_rivals()
    booster = CountCalls()
    solver.history_model = HistoryModel(booster)
    assert "r" in solver.profile_candidates()
    original = solver.resolve()
    solver.resolve(Policy(minimum_score=50))
    assert booster.sizes == [3]
    solver.resolve(forbidden_mapping={"pia": "r"})
    assert solver.resolve().equals(original)
    assert booster.sizes == [3, 2]
    solver.add_batch(flights_to_flights_df([leg("extra", 2, "A", "B")]))
    solver.resolve()
    assert booster.sizes == [3, 2, 4]
    replacement = CountCalls()
    solver.history_model = HistoryModel(replacement)
    solver.resolve()
    assert replacement.sizes == [4]


def test_new_routes_compete_only_in_the_extended_search():
    def route(address, offset):
        return flights_to_flights_df(
            [
                leg(address, offset + 2 * j, a, b)
                for j, (a, b) in enumerate([("A", "B"), ("B", "C"), ("C", "D")])
            ]
        )

    solver = IdentitySolver(
        route("pia", 0), history_model=HistoryModel(ExtendedScores(6))
    )
    solver.add_batch(route("r", 24))
    assert not solver.evidence
    assert not solver.resolve()["accepted"].item()
    solver.history_model = HistoryModel(ExtendedScores(6), InstrumentScores(2))
    decision = solver.resolve().row(0, named=True)
    assert decision["accepted"] and decision["predicted_icao"] == "r"
    assert decision["matches"] == 0 and decision["shared_routes"] == 3
    assert not solver.resolve(forbidden_mapping={"pia": "r"})["accepted"].item()
    solver.add_batch(route("s", 48))
    solver.history_model = HistoryModel(ExtendedScores(6, 5), InstrumentScores(2))
    assert not solver.resolve()["accepted"].item()
    solver.history_model = None
    assert solver.resolve()["reason"].item() == "no_candidate"


def _one_change(calls, *, gap=12, latitude=36.4, ladd=True, alias_latitude=None):
    def rows(code, start, names):
        return flights_to_flights_df(
            [
                replace(
                    leg(code, start + 5 * k, f"S{k % 6}", f"S{(k + 1) % 6}"),
                    callsign=names[k % len(names)],
                    first_lat=36.0,
                    last_lat=(
                        alias_latitude
                        if code == "pia" and alias_latitude is not None
                        else latitude
                    ),
                    ladd=ladd,
                    first_lon=-90.0,
                    last_lon=-90.0,
                    category="A2",
                )
                for k in range(120)
            ]
        )

    solver = IdentitySolver(
        rows("pia", 596 + gap, [""]),
        history_model=HistoryModel(ExtendedScores(9), InstrumentScores(5)),
    )
    solver.add_batch(rows("a00001", 0, calls))
    return solver


@pytest.mark.parametrize("minimum", [13, 100])
def test_one_change_between_busy_fleet_schedules_needs_a_plausible_boundary(minimum):
    policy = Policy(minimum_score=minimum)
    calls = ["ABC42"]
    for solver in (
        _one_change(calls),
        _one_change(calls, gap=240, latitude=36.0),
    ):
        assert solver.model_changes["pia", "a00001"] == "fleet_gap"
        assert not solver.resolve(policy)["accepted"].item()
    for solver in (
        _one_change(["N1"]),
        _one_change(calls, latitude=36.01),
        _one_change(calls, gap=1),
    ):
        assert solver.resolve(policy)["accepted"].item()


def test_repeated_contrary_names_on_ordinary_address_do_not_supply_an_anchor():
    for policy in (Policy(), Policy(minimum_score=100)):
        conflict = _one_change(["N2", "N3"])
        assert conflict.model_changes["pia", "a00001"] == "conflicting_anchor"
        assert not conflict.resolve(policy)["accepted"].item()
        for calls in (["N2"], ["N2", "N3", "N1"], ["N2"] * 119 + ["N3"]):
            assert _one_change(calls).resolve(policy)["accepted"].item()


def test_dominant_foreign_registration_blocks_history_without_promoting_a_rival():
    for policy in (Policy(), Policy(minimum_score=100)):
        conflict = _one_change(["N1"] * 40 + ["N2"] * 80)
        assert not conflict.resolve(policy)["accepted"].item()
        for calls in (["N1"] * 80 + ["N2"] * 40, ["N1", "N2"], ["N2"]):
            assert _one_change(calls).resolve(policy)["accepted"].item()


def test_repeated_registration_one_bit_from_an_ordinary_address():
    # N1AA is one bit from N1. One transmission does not establish the error.
    for policy in (Policy(), Policy(minimum_score=100)):
        conflict = _one_change(["N1AA"])
        assert not conflict.resolve(policy)["accepted"].item()
        for calls in (["N1AA"] + [""] * 119, ["N1", "N1AA"], ["N1AB"]):
            assert _one_change(calls).resolve(policy)["accepted"].item()


def test_speed_disagreement_across_a_distant_unflagged_change():
    def solver(**changes):
        settings = {"gap": 96, "latitude": 38, "alias_latitude": 38.5, "ladd": False}
        return _one_change(["N1"], **(settings | changes))

    mismatch = solver()
    assert mismatch.model_changes["pia", "a00001"] == "inconsistent_speed"
    assert not mismatch.resolve()["accepted"].item()
    assert not mismatch.resolve(Policy(minimum_score=100))["accepted"].item()
    for changes in ({"gap": 24}, {"alias_latitude": 38}, {"ladd": True}):
        assert solver(**changes).resolve()["accepted"].item()


def test_short_history_without_a_quick_turn_needs_extra_lead_as_well_as_score():
    solver = solver_with_rivals()
    e = replace(
        solver.evidence["pia"][0],
        pia_flights=8,
        real_flights=15,
        shared_routes=1,
        fast=0,
        ladd=False,
    )
    review = HistoryReview(solver)
    trial = Assessment(e, 6, 3.5, 3)
    assert review.reason(trial, Policy(), 2) is None
    assert review.reason(trial._replace(margin=5), Policy(), 2) == "model_history"
    for improvement in ({"ladd": True}, {"fast": 1}, {"shared_routes": 3}):
        altered = trial._replace(evidence=replace(e, **improvement))
        assert review.reason(altered, Policy(), 2) == "model_history"


def test_many_missed_stops_need_independent_evidence_for_local_alternation():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        ladd=False,
        fast=2,
        switches=10,
        matches=7,
        shared_routes=4,
    )
    d = Decision(e.real, "history", 22, 9, 10, 7, 6, 4, profile_adjustment=2)
    rival = Assessment(replace(e, real="s"), 1, 3, 2)
    assert not confirmed_history(d, 20, rival, Policy(), evidence=e)
    assert not confirmed_history(d, 20, Assessment(e, -1, 6, -2), Policy(), evidence=e)
    assert confirmed_history(d, 20, Assessment(e, -1, 6, 2), Policy(), evidence=e)


def _regional_route(code, *, offset=0.01, broken=False, series=False):
    flights = []
    for k in range(20):
        index = (k * (3 if broken else 1)) % 10
        start = k * 6 + (0 if code == "pia" else 144)
        destination = "OTHER" if k == 19 else f"S{(index + 1) % 10}"
        flights.append(
            replace(
                leg(code, start, f"S{index}", destination),
                first_lat=36.0,
                last_lat=38.0 if k != 19 else 36.0 + offset,
                first_lon=-90.0,
                last_lon=-90.0,
                callsign=f"AAA{100 + k}" if series else "",
            )
        )
    return flights_to_flights_df(flights)


@pytest.mark.parametrize(
    "offset,broken_a,broken_b,series,accepted",
    [
        (0.01, False, False, False, True),
        (0.05, False, False, False, False),
        (0.60, True, False, False, False),
        (0.60, True, True, False, True),
        (1.00, True, True, False, False),
        (0.01, True, True, True, False),
    ],
)
def test_endpoint_check_corroborates_one_change_only_with_support_on_both_sides(
    offset, broken_a, broken_b, series, accepted
):
    solver = IdentitySolver(
        _regional_route("pia", offset=offset, broken=broken_a),
        history_model=HistoryModel(ExtendedScores(0.1), InstrumentScores(2)),
    )
    solver.add_batch(_regional_route("r", broken=broken_b, series=series))
    decision = solver.resolve().row(0, named=True)
    assert decision["accepted"] == accepted
    if accepted:
        assert decision["reason"] == "regional_change"
        assert decision["matches"] == 0
        assert decision["score"] == pytest.approx(1.4)
        assert not solver.resolve(Policy(minimum_model_score=3))["accepted"].item()
        assert not solver.resolve(forbidden_mapping={"pia": "r"})["accepted"].item()


def test_endpoint_check_cannot_supply_the_instrument_or_runner_up_evidence():
    solver = IdentitySolver(
        _regional_route("pia"),
        history_model=HistoryModel(ExtendedScores(0.6), InstrumentScores(1.1)),
    )
    solver.add_batch(_regional_route("r"))
    assert not solver.resolve()["accepted"].item()
    solver.add_batch(_regional_route("s"))
    solver.history_model = HistoryModel(ExtendedScores(0.1, -2.8), InstrumentScores(2))
    assert not solver.resolve()["accepted"].item()


def test_missing_return_needs_stable_calls_and_matching_measurements_near_change():
    def repeated(code, start, shift, call):
        flights = []
        for k in range(40):
            index = (shift + 3 * k) % 10
            item = leg(code, (k + start) * 24, f"S{index}", f"S{(index + 1) % 10}")
            flights.append(
                replace(
                    item,
                    first_lat=36.0,
                    last_lat=37.0 if k == 39 else 39.5,
                    first_lon=-90.0,
                    last_lon=-90.0,
                    callsign=call,
                )
            )
        return flights_to_flights_df(flights).with_columns(
            pl.lit("A1").alias("category")
        )

    signal = InstrumentScores(0.3)
    model = HistoryModel(ExtendedScores(0.2), signal)
    profiles = dict.fromkeys(
        ("a00001", "pia"), Profile(1, 2, 2, False, False, 260, 23000)
    )

    def solve(*, call="N1", shift=7, start=40, gear=profiles, **kwargs):
        solver = IdentitySolver(
            repeated("pia", start, shift, "ABC123"), history_model=model
        )
        solver.add_batch(repeated("a00001", 0, 0, call))
        return solver.resolve(profiles=gear, **kwargs).row(0, named=True)

    assert not solve()["accepted"]
    signal.recent = ChangeScores(3, 0.8, True)
    assert not solve()["accepted"]
    signal.recent = ChangeScores(2, 2, False)
    assert not solve()["accepted"]
    signal.recent = ChangeScores(2, 2, True)
    result = solve()
    assert result["reason"] == "repeated_endpoint"
    assert result["matches"] == 0 and result["accepted"]
    assert not solve(call="N2")["accepted"]
    assert not solve(shift=3)["accepted"]
    assert not solve(start=44)["accepted"]
    assert not solve(gear={})["accepted"]
    assert not solve(policy=Policy(minimum_model_score=3))["accepted"]
    assert not solve(forbidden_mapping={"pia": "a00001"})["accepted"]


def _leisure_flights(code, start, days=25, distance=2.0):
    flights = []
    for k in range(12):
        airport = f"S{k % 4}"
        origin, destination = ("BASE", airport) if k % 2 == 0 else (airport, "BASE")
        flights.append(
            replace(
                leg(code, start + k * days * 24, origin, destination),
                first_lat=36.0 if origin == "BASE" else 36.0 + distance,
                last_lat=36.0 if destination == "BASE" else 36.0 + distance,
                first_lon=-90.0,
                last_lon=-90.0,
                ladd=False,
            )
        )
    return flights_to_flights_df(flights)


def test_infrequent_fliers_need_a_long_history_and_two_equipment_checks():
    observations = _leisure_flights("pia", 290 * 24)
    profile = Profile(1, 2, 2, False, False, 150, 8500)
    profiles = {"pia": profile, "r": profile}

    def solve(*, days=25, distance=2.0, signal=2.5, equipment=profiles):
        solver = IdentitySolver(
            observations,
            history_model=HistoryModel(ExtendedScores(-1.8), InstrumentScores(signal)),
        )
        solver.add_batch(_leisure_flights("r", (275 - days * 11) * 24, days, distance))
        return solver.resolve(Policy(minimum_score=60), equipment).row(0, named=True)

    assert solve()["reason"] == "home_change"
    assert not solve(days=20)["accepted"]
    assert not solve(distance=2.4)["accepted"]
    assert not solve(signal=1.9)["accepted"]
    assert not solve(equipment={})["accepted"]


def _performance(**changes):
    data = {name: [0.0, 0.0] for name in FIELDS}
    data.update(
        days=[8, 22],
        p95_gs=[165, 166],
        p95_gs_low=[150, 151],
        p95_gs_high=[170, 174],
        peak_ground_speed_kt=[169, 170],
        peak_ground_speed_kt_high=[180, 177],
        p95_alt=[7000, 6500],
    )
    data.update(changes)
    return Measurements(pl.DataFrame({"icao": ["pia", "r"], **data}))


@pytest.mark.parametrize("fast", [False, True])
def test_consistent_performance_can_confirm_a_slow_cadence_home_change(fast):
    def flights(code, offset):
        return _leisure_flights(code, offset * 24, days=34, distance=0.4).with_columns(
            pl.lit("A1").alias("category")
        )

    profile = Profile(0, 2, 2, False, False, 175, 7200)
    gear = {"pia": profile, "r": profile}
    signal = InstrumentScores(0)
    model = HistoryModel(ExtendedScores(-0.5), signal)
    solver = IdentitySolver(flights("pia", 379), history_model=model)
    solver.add_batch(flights("r", 0))
    policy = Policy(minimum_score=60)
    defaults = (
        {"p95_gs_high": [380, 384], "p95_alt_high": [17500, 18000]} if fast else {}
    )

    def resolve(**changes):
        signal.measurements = _performance(**(defaults | changes))
        return solver.resolve(policy, gear).row(0, named=True)

    assert resolve()["accepted"] == fast
    signal.recent = ChangeScores(2.5, 1.2, True)
    assert resolve()["reason"] == "measured_change"
    assert not solver.resolve(policy)["accepted"].item()
    assert not solver.resolve(policy, gear, forbidden_mapping={"pia": "r"})[
        "accepted"
    ].item()
    assert not resolve(days=[4, 22])["accepted"]
    assert not resolve(nac_v=[2, None])["accepted"]
    assert not resolve(p95_gs_high=[344, 389])["accepted"]
    if fast:
        assert not resolve(p95_alt_high=[32000, 32100])["accepted"]
    else:
        assert not resolve(p95_gs_low=[119, 138])["accepted"]
    signal.measurements = Measurements(
        pl.DataFrame({"icao": ["pia"], **{name: [1] for name in FIELDS}})
    )
    assert not solver.resolve(policy, gear)["accepted"].item()


def test_route_similarity_does_not_explain_a_distant_change():
    def route(code, start):
        return flights_to_flights_df(
            [
                replace(
                    leg(code, start + 2 * n, a, b),
                    first_lat=35.0,
                    first_lon=-90.0,
                    last_lat=45.0,
                    last_lon=-90.0,
                )
                for n, (a, b) in enumerate([("A", "B"), ("B", "C"), ("C", "D")])
            ]
        )

    solver = IdentitySolver(
        route("pia", 0),
        history_model=HistoryModel(ExtendedScores(10), InstrumentScores(3)),
    )
    solver.add_batch(route("r", 12))
    assert solver.model_changes["pia", "r"] == "distant_gap"
    assert not solver.resolve()["accepted"].item()


@pytest.mark.parametrize("days, expected", [(1, False), (10, True)])
def test_bracketed_trip_can_have_one_close_connection(days, expected):
    def located(code, hour, a, b, first, last):
        return replace(
            leg(code, hour, a, b),
            first_lat=first,
            last_lat=last,
            first_lon=-90.0,
            last_lon=-90.0,
        )

    solver = IdentitySolver(
        flights_to_flights_df([located("pia", days * 24, "B", "C", 35.0, 45.0)]),
        history_model=HistoryModel(ExtendedScores(8), InstrumentScores(3)),
    )
    solver.add_batch(
        flights_to_flights_df(
            [
                located("r", 0, "A", "B", 39.0, 35.0),
                located("r", 400, "A", "B", 39.0, 35.0),
            ]
        )
    )
    assert (solver.model_changes.get(("pia", "r")) == "distant_gap") == expected
    assert solver.resolve()["accepted"].item() != expected


def test_shared_number_cannot_override_an_alternative_on_a_short_alias():
    def numbered(code, start):
        return replace(leg(code, start, "A", "A"), callsign="XYZ100")

    solver = IdentitySolver(flights_to_flights_df([numbered("pia", 2)]))
    solver.add_batch(flights_to_flights_df([numbered("r", 0), numbered("s", 4)]))
    evidence = {e.real: e for e in solver.evidence["pia"]}

    def reviewed(winner):
        choice = Decision("r", "history", 21, 8, shared_callsigns=1)
        assessment = Assessment(evidence[winner], 3, 1)
        HistoryReview(solver).review({"pia": choice}, {"pia": assessment}, Policy())
        return choice.reason

    assert reviewed("r") == "history"
    assert reviewed("s") == "uncertain_history"
    # The one-bit scheduled-service check already verified the route,
    # the intervening gap and both nearby endpoints.
    solver.evidence["pia"] = [replace(evidence["r"], scheduled_handoff=True)]
    assert reviewed("s") == "history"


def test_single_away_stop_only_confirms_a_winning_history():
    def build(*, visits=1, hours=1, offset=0.0):
        def rows(code, n, start):
            result = []
            for k in range(n):
                origin, destination = ("BASE", "OTHER")
                if code == "pia" and k == n - 1:
                    destination = "STOP"
                if code == "r" and k < visits:
                    origin = "STOP"
                result.append(
                    replace(
                        leg(code, start + 6 * k, origin, destination),
                        first_lat=36.0 + offset,
                        last_lat=36.0 if destination == "STOP" else 41.0,
                        first_lon=-90.0,
                        last_lon=-90.0,
                        category="A2",
                    )
                )
            return flights_to_flights_df(result)

        solver = IdentitySolver(
            rows("pia", 10, 0), history_model=HistoryModel(ExtendedScores(-5))
        )
        solver.add_batch(rows("r", 100, 55 + hours))
        return solver

    solver = build()
    assert solver.model_changes == {("pia", "r"): "single_stop"}

    def reviewed(instance, **changes):
        choice = replace(Decision("r", "history", 19, 5), **changes)
        HistoryReview(instance).review({"pia": choice}, {}, Policy())
        return choice.accepted

    assert reviewed(solver)
    assert not reviewed(solver, score=16)
    assert not reviewed(solver, margin=3)
    assert not reviewed(solver, joint=True)
    assert not reviewed(solver, profile_adjustment=-0.5)
    assert not reviewed(build(hours=3))
    assert not reviewed(build(visits=2))
    assert not reviewed(build(offset=0.01))


def _scheduled_flights(code, indices, prefix="SCH"):
    flights = []
    for k in indices:
        flights.append(
            replace(
                leg(code, k * 8, f"S{k % 80}", f"S{(k + 1) % 80}"),
                first_lat=35.0 + 2 * (k % 2),
                last_lat=35.0 + 2 * ((k + 1) % 2),
                first_lon=-90.0,
                last_lon=-90.0,
                callsign=f"{prefix}{1000 + k % 240}",
                ladd=False,
            )
        )
    return flights_to_flights_df(flights)


def test_scheduled_block_needs_measurements_on_both_sides_of_an_empty_gap():
    profile = Profile(1, 2, 2, True, True, 420, 32500)
    profiles = {"pia": profile, "r": profile}
    rows = [
        (
            "pia" if 120 <= k < 240 else "r",
            date(2025, 1, 1) + timedelta(days=k),
            45 if k % 2 else -45,
        )
        for k in range(360)
    ]
    offsets = pl.DataFrame(rows, schema=["icao", "day", "offset_ft"], orient="row")
    solver = IdentitySolver(
        _scheduled_flights("pia", range(360, 720)),
        history_model=HistoryModel(ExtendedScores(-2.2), InstrumentScores(3.5)),
    )
    solver.add_batch(_scheduled_flights("r", [*range(360), *range(720, 1080)]))
    policy = Policy(minimum_score=200)
    assert not solver.resolve(policy, profiles)["accepted"].item()
    solver.altitudes = Altitudes(offsets)
    assert solver.resolve(policy, profiles)["reason"].item() == "scheduled_block"
    assert not solver.resolve(policy)["accepted"].item()
    assert not solver.resolve(policy, profiles, forbidden_mapping={"pia": "r"})[
        "accepted"
    ].item()
    for altered in (
        offsets.slice(115),
        offsets.with_columns(offset_ft=pl.lit(0)),
        offsets.with_columns(
            offset_ft=pl.col("offset_ft")
            + (pl.col("icao") == "pia").cast(pl.Int64) * 20
        ),
        pl.concat([offsets, offsets.slice(180, 1).with_columns(icao=pl.lit("r"))]),
    ):
        solver.altitudes = Altitudes(altered)
        assert not solver.resolve(policy, profiles)["accepted"].item()


def test_a_shared_timetable_does_not_establish_a_change_between_operators():
    solver = IdentitySolver(
        _scheduled_flights("pia", range(360, 720)),
        history_model=HistoryModel(ExtendedScores(-2.2), InstrumentScores(3.5)),
    )
    solver.add_batch(
        _scheduled_flights("r", [*range(360), *range(720, 1080)], prefix="BBB")
    )
    assert not solver.model_changes


def test_measured_training_weights_are_balanced_per_case_and_missing_is_neutral(
    tmp_path,
):
    evidence = solver_with_rivals().evidence["pia"][0]
    pairs = [
        ModelPair(replace(evidence, pia=str(i), real=str(j)), ())
        for i in (100, 101, 102)
        for j in range(25)
    ]
    codes = [str(i) for i in range(25)] + ["100", "101"]
    frame = pl.DataFrame(
        {"icao": codes, **{k: np.arange(1, len(codes) + 1) for k in FIELDS}}
    )
    measurements = Measurements(frame)
    positive = np.array([p.evidence.real == "0" for p in pairs])
    x, y, w = signature_examples(pairs, positive, measurements, 8931)
    assert y.sum() == 2
    assert len(w) == 34
    assert w[y].sum() == pytest.approx(w[~y].sum())
    model = SignatureModel.fit(x, y, w)
    path = tmp_path / "gear.txt"
    model.save_model(str(path))
    classifier = SignatureModel.load(path, frame)
    assert classifier.scores([pairs[-1].evidence]).item() == 0
    assert np.allclose(
        measurements.matrix(np.array([0]), np.array([6])),
        measurements.matrix(np.array([6]), np.array([0])),
    )
    with pytest.raises(ValueError, match="one nonempty"):
        Measurements(pl.concat([frame, frame]))


def test_change_scores_check_recent_days_in_both_directions_and_exclude_overlap():
    class Scores(FixedScores):
        def feature_name(self):
            return SIGNATURE_COLUMNS

        def predict(self, x, **kwargs):
            return x[:, SIGNATURE_COLUMNS.index("smaller")]

    def reports(code, start, count, setting=1):
        return pl.DataFrame(
            {
                "icao": code,
                "day": [
                    date(2025, 1, 1) + timedelta(days=start + i) for i in range(count)
                ],
                **{name: 1.0 for name in FIELDS[1:]},
                "nac_v": setting,
            }
        )

    data = pl.concat(
        [
            reports("early", 0, 20, 0),
            reports("early", 20, 10),
            reports("late", 30, 7),
            reports("overlap", 29, 6),
            reports("sparse", 31, 4),
            reports("remote", 60, 7),
            reports("different", 31, 10, 2),
        ]
    ).reverse()
    e = solver_with_rivals().evidence["pia"][0]
    pairs = [
        replace(e, pia="early", real=code)
        for code in ["late", "overlap", "sparse", "remote", "different", "missing"]
    ] + [replace(e, pia="late", real="early")]
    model = SignatureModel(Scores(), Measurements(summarize(data)))
    assert not model.change_scores(pairs)
    assert model.score_without_days(pairs[1], set(), minimum_days=5) is None
    calls = []

    def daily(codes):
        calls.append(codes)
        return data

    model.daily = daily
    assert model.change_scores(pairs) == {
        ("early", "late"): ChangeScores(5, 7, True),
        ("late", "early"): ChangeScores(5, 7, True),
        ("early", "different"): ChangeScores(5, 10, False),
    }
    assert calls == [set(data["icao"]) | {"missing"}]
    assert model.change_scores(pairs[:2]) == {
        ("early", "late"): ChangeScores(5, 7, True)
    }
    assert len(calls) == 1
    assert not model.change_scores([pairs[1], replace(e, pia="early", real="unseen")])
    assert calls[1] == {"early", "unseen"}
    # The one overlapping day must leave both profiles. Never reuse the
    # stored whole-history counts when either remaining side is sparse.
    omit = {(date(2025, 1, 30) - date(1970, 1, 1)).days}
    assert model.score_without_days(pairs[1], omit, minimum_days=5) == 5
    assert model.score_without_days(pairs[1], omit, minimum_days=6) is None
    assert model.score_without_days(pairs[1], set(), minimum_days=6) == 6
    model.daily = lambda codes: data.clear()
    assert not model.change_scores(pairs)
    assert model.score_without_days(pairs[1], omit, minimum_days=5) is None


def test_features_exclude_identity_and_callsign_information():
    original = solver_with_rivals().evidence["pia"][0]
    other = replace(
        original,
        pia="b",
        real="c",
        shared_callsigns=4,
        persistent_callsign="TEST44",
        recent_callsign=True,
    )
    assert features(original) == features(other)
    assert len(features(original)) == len(_COLUMNS)


@pytest.mark.parametrize(
    "scores,top,gap",
    [
        ((1, 4, 2), "s", 2),
        ((6, 5, 7), "t", 1),
        ((6, 6, 2), "r", 0),
    ],
)
def test_rivals_compete_across_batches(scores, top, gap):
    solver = solver_with_rivals()
    result = HistoryModel(FixedScores(*scores)).assess(solver.evidence, {})["pia"]
    assert result.evidence.real == top
    assert result.margin == gap
    assert result.score == max(scores)


def test_best_rival_still_competes_when_stale_or_inadmissible():
    solver = solver_with_rivals()
    solver.history_model = HistoryModel(FixedScores(6, 5, 1))
    policy = Policy(minimum_score=60)
    assert not solver.resolve(policy)["accepted"].item()
    rivals = solver.evidence["pia"]
    rivals[1] = replace(rivals[1], stale_timing=True)
    assert not solver.resolve(policy)["accepted"].item()
    solver.history_model = HistoryModel(FixedScores(1, 5, 2))
    assert not solver.resolve(policy)["accepted"].item()
    rivals[1] = replace(rivals[1], stale_timing=False, matches=0)
    assert not solver.resolve(policy)["accepted"].item()


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize(
    "changes",
    [
        {"switches": 2, "matches": 1, "nearby": 0, "shortest_hours": 500},
        {"switches": 3, "matches": 3, "nearby": 1, "shortest_hours": 6},
    ],
)
def test_weak_helicopter_switches_cannot_win_or_promote_a_rival(joint, changes):
    solver = solver_with_rivals()
    solver.index.aliases["pia"].category = "A7"
    rivals = solver.evidence["pia"]
    suspect = replace(
        rivals[0],
        **changes,
        shared_routes=12,
        shared_airports=10,
        away_switch_airports=0,
        breaks=0,
        relative_gap=12,
        longest_hours=800,
    )
    rivals[0] = suspect
    assert solver._unreliable_history(suspect)
    assert not solver._unreliable_history(replace(suspect, shared_callsigns=1))
    assert not solver._unreliable_history(replace(suspect, nearby=suspect.matches))
    assert not solver._unreliable_history(replace(suspect, relative_gap=1))
    # A strong aerial match outside the base rules out a hub-only coincidence.
    if suspect.matches > 1:
        assert not solver._unreliable_history(replace(suspect, away_switch_airports=1))
        assert not solver._unreliable_history(replace(suspect, breaks=1))
    solver.history_model = HistoryModel(FixedScores(15, 8, 1))
    permissive = Policy(minimum_score=0, minimum_margin=0, joint=joint)
    assert not solver.resolve(permissive)["accepted"].item()
    assert not solver.resolve(Policy(minimum_score=100, joint=joint))["accepted"].item()
    solver.index.aliases["pia"].category = "A1"
    assert solver.resolve(Policy(minimum_score=100, joint=joint))["accepted"].item()


def test_model_respects_forbidden_addresses_and_profiles_on_each_call():
    solver = solver_with_rivals()
    policy = Policy(minimum_score=60)
    solver.history_model = HistoryModel(FixedScores(7, 2, 1))
    assert "r" in solver.profile_candidates(100)
    row = solver.resolve(policy).row(0, named=True)
    assert row["reason"] == "model_history"
    assert row["predicted_icao"] == "r"
    assert row["score"] == 7 and row["margin"] == 5
    profile = Profile(1, 1, 1, True, True, 505, 40_000)
    profiles = {"pia": profile, "r": replace(profile, sda=2, nac_v=2)}
    assert not solver.resolve(policy, profiles)["accepted"].item()
    solver.history_model = HistoryModel(FixedScores(2, 1))
    assert not solver.resolve(policy, forbidden_mapping={"pia": "r"})["accepted"].item()
    solver.history_model = None
    assert not solver.resolve(policy)["accepted"].item()


def test_sparse_winner_needs_absolute_support_even_with_a_large_lead():
    solver = solver_with_rivals()
    policy = Policy(minimum_score=60)
    solver.history_model = HistoryModel(FixedScores(2.5, -5, -10))
    assert not solver.resolve(policy)["accepted"].item()
    solver.history_model = HistoryModel(FixedScores(3.5, -5, -10))
    assert solver.resolve(policy)["accepted"].item()


def test_history_confirmation_respects_ties_and_distinct_addresses():
    solver = solver_with_rivals()
    e = solver.evidence["pia"][0]
    d = Decision(e.real, "history", 14, 5, 2, 2, 2, 1)
    a = Assessment(e, 2, 3)
    assert confirmed_history(d, 3, a, Policy())
    assert not confirmed_history(d, 3, a._replace(score=0.5), Policy())
    assert not confirmed_history(d, 3, a._replace(margin=0), Policy())
    other = a._replace(evidence=replace(e, real="another"), score=10)
    assert not confirmed_history(d, 3, other, Policy())


@pytest.mark.parametrize(
    ("start", "dest", "category", "competes"),
    [
        (2, "A", "A2", True),
        (0.5, "A", "A2", False),
        (10, "A", "A2", False),
        (2, "B", "A2", False),
        (2, "A", "A1", False),
    ],
)
def test_fast_alternative_needs_continuity_category_and_a_route(
    start, dest, category, competes
):
    a = replace(leg("pia_a", 0, "A", "B"), category="A2")
    b = replace(leg("pia_b", start, "B", dest), category=category)
    expected = {"pia_a", "pia_b"} if competes else set()
    for rows in [[a, b], [b, a]]:
        solver = IdentitySolver(flights_to_flights_df(rows))
        assert solver.index.rapid_alternatives == expected


@pytest.mark.parametrize(
    ("hour", "destination", "near"),
    [(2, "C", True), (6, "C", False), (16, "A", True), (25, "A", False)],
)
def test_short_connection_needs_a_route_for_a_longer_turn(hour, destination, near):
    a = leg("pia_a", 0, "A", "B")
    b = leg("pia_b", hour, "B", destination)
    idx = IdentitySolver(flights_to_flights_df([b, a])).index
    assert set(idx.short_connections) == ({"pia_a", "pia_b"} if near else set())
    assert not idx.rapid_alternatives


@pytest.mark.parametrize(
    "hour,latitude,competes",
    [(30, 45.005, True), (30, 45.02, False), (49, 45.005, False)],
)
def test_overnight_alternative_requires_close_positions(hour, latitude, competes):
    a = replace(leg("pia_a", 0, "A", "B"), last_lat=45, last_lon=-70)
    b = replace(leg("pia_b", hour, "B", "A"), first_lat=latitude, first_lon=-70)
    solver = IdentitySolver(flights_to_flights_df([a, b]))
    expected = {"pia_a", "pia_b"} if competes else set()
    assert set(solver.index.short_connections) == expected
    assert not solver.index.rapid_alternatives


def test_competing_fleet_schedule_needs_more_than_matching_equipment():
    solver = IdentitySolver(
        flights_to_flights_df([leg("pia_a", 0, "A", "B"), leg("pia_b", 2, "B", "C")])
    )
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        pia="pia_a",
        ladd=False,
        switches=2,
        matches=2,
        fast=0,
        pia_flights=6,
        real_flights=200,
        shared_routes=3,
        breaks=0,
    )
    assert HistoryReview(solver).competing_alias(e, Assessment(e, 3, 9, 4), Policy())
    assert not HistoryReview(solver).competing_alias(
        e, Assessment(e, 4, 9, 4), Policy()
    )
    for changes in ({"fast": 1}, {"breaks": 1}, {"ladd": True}):
        assert not HistoryReview(solver).competing_alias(
            replace(e, **changes), None, Policy()
        )
    assert HistoryReview(solver).competing_alias(
        replace(e, pia_flights=3, breaks=1), None, Policy()
    )


def test_intervening_leg_on_either_address_breaks_a_short_connection():
    first = leg("pia_a", 0, "A", "B")
    last = leg("pia_b", 4, "B", "C")
    for address in ("pia_a", "pia_b"):
        intervening = leg(address, 2, "D", "E")
        rows = flights_to_flights_df([first, last, intervening])
        assert not IdentitySolver(rows).index.short_connections


def test_single_close_switch_with_competition_and_contrary_measurements():
    solver = IdentitySolver(
        flights_to_flights_df([leg("pia_a", 0, "A", "B"), leg("pia_b", 2, "B", "C")])
    )
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        pia="pia_a",
        switches=2,
        matches=1,
        pia_flights=3,
        shortest_hours=1,
        nearby=1,
        fast=1,
        shared_airports=3,
        ladd=True,
    )
    a = Assessment(e, 4, 4, -1)
    assert HistoryReview(solver).competing_alias(e, a, Policy())
    for other in (
        a._replace(signature=0),
        a._replace(margin=6),
        a._replace(evidence=replace(e, real="rival")),
    ):
        assert not HistoryReview(solver).competing_alias(e, other, Policy())


def test_rapid_alternative_can_explain_multiple_local_switches():
    solver = IdentitySolver(
        flights_to_flights_df([leg("pia_a", 0, "A", "B"), leg("pia_b", 2, "B", "A")])
    )
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        pia="pia_a",
        ladd=False,
        pia_flights=8,
        switches=6,
        matches=5,
        fast=1,
        nearby=1,
        shared_routes=2,
        breaks=3,
    )
    assert HistoryReview(solver).competing_alias(e, None, Policy())
    assert not HistoryReview(solver).competing_alias(e, Assessment(e, 4, 6), Policy())
    for change in ({"matches": 6}, {"pia_flights": 12}, {"ladd": True}):
        assert not HistoryReview(solver).competing_alias(
            replace(e, **change), None, Policy()
        )


def test_short_connection_to_a_different_route_requires_a_clear_model_lead():
    solver = IdentitySolver(
        flights_to_flights_df([leg("pia_a", 0, "A", "B"), leg("pia_b", 2, "B", "C")])
    )
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        pia="pia_a",
        switches=2,
        matches=1,
        pia_flights=4,
        nearby=0,
        fast=0,
        shared_airports=3,
        away_switch_airports=0,
    )
    for score, lead in [(5, 3.5), (3, 5)]:
        assert HistoryReview(solver).competing_alias(
            e, Assessment(e, score, lead), Policy()
        )
    assert not HistoryReview(solver).competing_alias(e, Assessment(e, 5, 5), Policy())
    for change in ({"nearby": 1}, {"fast": 1}, {"matches": 2}):
        assert not HistoryReview(solver).competing_alias(
            replace(e, **change), None, Policy()
        )


def test_airport_circuits_are_not_independent_matches_at_a_shared_base():
    solver = IdentitySolver(
        flights_to_flights_df(
            [
                leg("pia_a", 0, "A", "A"),
                leg("pia_a", 2, "A", "A"),
                leg("pia_b", 4, "A", "B"),
            ]
        )
    )
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        pia="pia_a",
        switches=2,
        matches=2,
        pia_flights=2,
        shared_airports=2,
    )
    assert HistoryReview(solver).competing_alias(e, Assessment(e, 3, 5), Policy())
    assert not HistoryReview(solver).competing_alias(e, Assessment(e, 4, 5), Policy())


def test_interleaved_aliases_need_stronger_independent_evidence():
    aliases = flights_to_flights_df(
        [leg("pia_a", 0, "A", "B"), leg("pia_b", 2, "B", "A")]
    )
    solver = IdentitySolver(aliases)
    solver.add_batch(flights_to_flights_df([leg("r", 24, "A", "B")]))
    example = replace(
        solver.evidence["pia_b"][0], switches=2, matches=1, breaks=0, nearby=0
    )
    assessment = Assessment(example, 7, 6)
    assert HistoryReview(solver).reason(assessment, Policy(), 1.5) is None
    for change in (
        {"breaks": 1},
        {"nearby": 1},
        {"pia_flights": 10, "real_flights": 10},
    ):
        a = assessment._replace(evidence=replace(example, **change))
        assert HistoryReview(solver).reason(a, Policy(), 1.5) == "model_history"
    # Several switches at one base must not promote another weak result.
    weak = replace(
        example, switches=4, matches=4, fast=0, shared_routes=1, pia_flights=10
    )
    solver.evidence["pia_b"] = [weak]
    choices = {
        "pia_b": Decision("r", "history", 20, 12, 4, 4, 2, 1, profile_adjustment=2)
    }
    HistoryReview(solver).review(choices, {}, Policy())
    assert choices["pia_b"].reason == "competing_alias"
    assert not HistoryReview(solver).competing_alias(
        replace(weak, shared_routes=3), None, Policy()
    )
    assert not HistoryReview(solver).competing_alias(
        weak, Assessment(weak, 3, 4), Policy()
    )


def test_short_unflagged_shuttle_needs_independent_ranking():
    solver = solver_with_rivals()
    e = replace(
        solver.evidence["pia"][0],
        ladd=False,
        pia_flights=6,
        real_flights=80,
        switches=6,
        matches=6,
        shared_airports=3,
        shared_routes=2,
        fast=1,
        away_switch_airports=1,
    )
    d = Decision(e.real, "history", 21, 7, 6, 6, 3, 2, profile_adjustment=3)
    policy = Policy()
    a = Assessment(e, policy.minimum_model_score + 1, policy.minimum_model_margin, 3)

    def confirmed(winner):
        return confirmed_history(d, e.pia_flights, winner, policy, evidence=e)

    assert confirmed(a)
    assert confirmed(a._replace(margin=None))
    assert not confirmed(a._replace(evidence=replace(e, real="rival")))
    assert not confirmed(a._replace(margin=a.margin - 0.1))
    weaker = a._replace(score=a.score - 0.1)
    assert not confirmed(weaker)
    assert HistoryReview(solver).reason(weaker, policy, 3) is None
    for changes in (
        {"ladd": True},
        {"pia_flights": 10},
        {"shared_routes": 3},
        {"shared_callsigns": 1},
        {"fast": 2},
        {"away_switch_airports": 2},
    ):
        other = replace(e, **changes)
        assert not weak_shuttle(other, weaker._replace(evidence=other), policy)


def test_long_shuttle_cannot_win_on_a_negative_model_score():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        ladd=False,
        pia_flights=12,
        real_flights=20,
        switches=10,
        matches=10,
        shared_routes=1,
        shared_airports=2,
        fast=0,
        away_switch_airports=1,
    )
    policy = Policy(minimum_model_score=2.5)
    winner = Assessment(e, 2.5, 2, 3)
    assert not weak_shuttle(e, winner, policy)
    assert weak_shuttle(e, winner._replace(score=2.4), policy)
    assert weak_shuttle(e, None, policy)
    for change in ({"shared_airports": 3}, {"shared_routes": 2}, {"ladd": True}):
        assert not weak_shuttle(replace(e, **change), None, policy)


def test_quick_turn_on_one_route_needs_a_stronger_score_on_short_histories():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        ladd=True,
        pia_flights=4,
        real_flights=20,
        fast=1,
        switches=1,
        matches=1,
        shared_routes=1,
        shared_airports=2,
    )
    policy = Policy()
    winner = Assessment(e, 2.9, 6, 2)
    assert sparse_pair(e, winner, policy)
    assert not sparse_pair(e, winner._replace(score=3), policy)
    assert not sparse_pair(replace(e, shared_callsigns=1), winner, policy)
    assert not sparse_pair(replace(e, pia_flights=5), winner, policy)
    assert not sparse_pair(replace(e, shared_airports=3), winner, policy)


def test_shared_route_can_use_strong_measurements_and_a_wider_lead():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        pia_flights=4,
        real_flights=10,
        switches=1,
        matches=1,
        shared_routes=1,
        shared_airports=2,
        fast=1,
        away_switch_airports=1,
        shared_callsigns=0,
        ladd=False,
    )
    winner = Assessment(e, 2, 5, 3)
    for check in (sparse_pair, weak_shuttle):
        policy = Policy()
        assert not check(e, winner, policy)
        assert check(e, winner, Policy(minimum_model_margin=6))
        assert check(e, winner, Policy(minimum_model_score=2.1))
        for arg in (
            {"margin": None},
            {"margin": 4.99},
            {"signature": 2.99},
            {"score": 1.99},
            {"evidence": replace(e, real="another")},
        ):
            assert check(e, winner._replace(**arg), policy)
        other = replace(e, shared_routes=0)
        assert check(other, winner._replace(evidence=other), policy)


def test_sparse_anonymous_fragment_needs_independent_measurements_or_stronger_score():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        pia_flights=3,
        real_flights=12,
        switches=2,
        matches=2,
        shared_airports=2,
        shared_routes=1,
    )
    a = Assessment(e, 3, 6)
    d = Decision(e.real, "history", 21, 12, 2, 2, 2, 1)

    def confirmed(decision=d, assessment=a):
        return confirmed_history(decision, 3, assessment, Policy(), evidence=e)

    assert not confirmed()
    assert confirmed(replace(d, profile_adjustment=1.5))
    assert confirmed(assessment=a._replace(signature=1))
    assert confirmed(assessment=a._replace(score=3.5))


def test_one_shared_field_needs_a_clear_lead_even_after_a_quick_turn():
    solver = solver_with_rivals()
    e = replace(
        solver.evidence["pia"][0],
        pia_flights=25,
        real_flights=10,
        same_base=True,
        nearby=1,
    )
    assert e.fast and e.shared_airports == e.switches == 1
    d = Decision(e.real, "history", 21, 7, 1, 1, 1, 0, profile_adjustment=2)
    a = Assessment(e, 4, 2, 3)
    policy = Policy()
    assert not confirmed_history(d, 25, a, policy, evidence=e)
    assert HistoryReview(solver).reason(a, policy, 2) is None
    for lead in (policy.minimum_model_margin, None):
        assert confirmed_history(d, 25, a._replace(margin=lead), policy, evidence=e)
    for changes in ({"switches": 2}, {"shared_airports": 2}, {"shared_callsigns": 1}):
        other = replace(e, **changes)
        assert not sparse_pair(other, a._replace(evidence=other), policy)


@pytest.mark.parametrize("ladd,extra", [(True, 1.5), (False, 3)])
def test_single_base_contact_with_only_two_legs_needs_a_strong_score(ladd, extra):
    solver = solver_with_rivals()
    policy = Policy()
    for n, m in ((2, 11), (9, 2)):
        e = replace(solver.evidence["pia"][0], pia_flights=n, real_flights=m, ladd=ladd)
        a = Assessment(e, policy.minimum_model_score + extra, 8, 3)
        assert not sparse_pair(e, a, policy)
        weaker = a._replace(score=a.score - 0.1)
        assert sparse_pair(e, weaker, policy)
        away = replace(e, away_switch_airports=1)
        assert not sparse_pair(away, weaker._replace(evidence=away), policy)


@pytest.mark.parametrize(
    "legs,speed,signature",
    [(2, 0.03, 3.5), (200, 0.2, 0.5)],
)
def test_short_pair_needs_more_than_a_lead_over_poor_alternatives(
    legs, speed, signature
):
    solver = solver_with_rivals()
    e = replace(
        solver.evidence["pia"][0],
        pia_flights=3,
        real_flights=legs,
        fast=0,
        switches=2,
        matches=2,
        shared_routes=1,
        breaks=1,
        speed_difference=speed,
    )
    a = Assessment(e, 4, 8, signature)
    d = Decision(e.real, "history", 18, 7, 2, 2, 3, 1, profile_adjustment=2)
    assert not confirmed_history(d, 3, a, Policy(), evidence=e)
    assert HistoryReview(solver).reason(a, Policy(), 2) is None
    assert not sparse_pair(e, a._replace(score=5), Policy())
    for changes in ({"fast": 1}, {"pia_flights": 6}, {"shared_callsigns": 1}):
        assert not sparse_pair(replace(e, **changes), a, Policy())
    if legs >= 5:
        assert not sparse_pair(e, a._replace(signature=1), Policy())
        rival = a._replace(evidence=replace(e, real="another"), signature=5)
        assert sparse_pair(e, rival, Policy())


def test_lone_airport_match_and_conflicting_equipment_require_a_positive_signature():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        switches=1,
        matches=1,
        pia_flights=10,
        real_flights=100,
        shared_routes=2,
        shared_airports=5,
        away_switch_airports=1,
    )
    d = Decision(e.real, "history", 17, 13, 1, 1, 5, 2, profile_adjustment=-3)
    a = Assessment(e, 3, 5)
    assert not confirmed_history(d, 10, a, Policy(), evidence=e)
    assert confirmed_history(d, 10, a._replace(signature=2), Policy(), evidence=e)
    assert confirmed_history(
        replace(d, profile_adjustment=0), 10, a, Policy(), evidence=e
    )


def test_fast_changes_with_different_speeds_need_a_close_contact_to_override_a_rival():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        switches=4,
        matches=4,
        fast=1,
        nearby=0,
        speed_difference=0.21,
        away_switch_airports=1,
    )
    d = Decision(e.real, "history", 19, 6, 4, 4, 3, 2, profile_adjustment=2.5)
    rival = Assessment(replace(e, real="s"), 2, 4)
    assert not confirmed_history(d, 8, rival, Policy(), evidence=e)
    assert confirmed_history(d, 8, rival, Policy(), evidence=replace(e, nearby=1))
    assert confirmed_history(
        d, 8, rival, Policy(), evidence=replace(e, speed_difference=0.1)
    )


def test_repeated_home_switches_alone_cannot_overrule_a_rival():
    solver = solver_with_rivals()
    e = replace(solver.evidence["pia"][0], fast=0, breaks=0, away_switch_airports=0)
    rival = Assessment(replace(e, real="s"), 4, 5)
    d = Decision(e.real, "history", 20, 12, 6, 6, 3, 2, profile_adjustment=2)
    assert not confirmed_history(d, 14, rival, Policy(), evidence=e)
    for change in ({"fast": 1}, {"breaks": 1}, {"away_switch_airports": 1}):
        assert confirmed_history(d, 14, rival, Policy(), evidence=replace(e, **change))


def test_repeated_home_switches_need_support_when_the_model_score_is_negative():
    solver = solver_with_rivals()
    e = replace(solver.evidence["pia"][0], fast=0, breaks=0, away_switch_airports=0)
    low = Assessment(e, -3, 2)
    d = Decision(e.real, "history", 20, 12, 4, 4, 5, 3, profile_adjustment=2)
    assert not confirmed_history(d, 20, low, Policy(), evidence=e)
    for change in ({"matches": 6, "switches": 6}, {"shared_routes": 5}):
        assert confirmed_history(replace(d, **change), 20, low, Policy(), evidence=e)


def test_one_quick_turn_at_home_cannot_explain_a_poor_fit_for_every_aircraft():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        fast=1,
        breaks=0,
        away_switch_airports=0,
    )
    low = Assessment(e, -4, 1, -2)
    rival = Assessment(replace(e, real="s"), -2, 3, 4)
    d = Decision(e.real, "history", 20, 10, 6, 6, 4, 3, profile_adjustment=2)
    for a in (low, rival):
        assert not confirmed_history(d, 8, a, Policy(), evidence=e)
        for change in ({"fast": 2}, {"breaks": 1}, {"away_switch_airports": 1}):
            assert confirmed_history(d, 8, a, Policy(), evidence=replace(e, **change))
    assert confirmed_history(d, 8, low._replace(signature=2), Policy(), evidence=e)


def test_speed_disagreement_and_a_missing_switch_block_a_weak_model_override():
    solver = solver_with_rivals()
    e = replace(solver.evidence["pia"][0], fast=1, speed_difference=0.25)
    low = Assessment(e, -4, 1)
    d = Decision(e.real, "history", 14, 5, 8, 7, 4, 2, profile_adjustment=2)
    assert not confirmed_history(d, 8, low, Policy(), evidence=e)
    assert confirmed_history(
        d, 8, low, Policy(), evidence=replace(e, speed_difference=0.04)
    )


def test_incomplete_local_alternation_needs_a_broader_route_network():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        pia_flights=8,
        real_flights=100,
        switches=7,
        matches=5,
        shared_routes=2,
        ladd=False,
        speed_difference=0.05,
        fast=2,
    )
    d = Decision(e.real, "history", 19, 7, 7, 5, 3, 2, profile_adjustment=2)
    low = Assessment(e, -3, 6)
    assert not confirmed_history(d, 8, low, Policy(), evidence=e)
    assert confirmed_history(d, 8, low._replace(score=2), Policy(), evidence=e)
    broader = replace(e, shared_routes=4)
    assert confirmed_history(
        replace(d, shared_routes=4),
        8,
        low._replace(evidence=broader),
        Policy(),
        evidence=broader,
    )


def test_ladd_does_not_confirm_incomplete_switches_at_home():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        ladd=True,
        fast=2,
        switches=12,
        matches=11,
        shared_routes=2,
        speed_difference=0.04,
        away_switch_airports=0,
    )
    d = Decision(e.real, "history", 29, 9, 12, 11, 3, 2, profile_adjustment=2)
    rival = Assessment(replace(e, real="rival"), 2, 4, 3)
    assert not confirmed_history(d, 80, rival, Policy(), evidence=e)
    assert confirmed_history(
        d, 80, rival, Policy(), evidence=replace(e, away_switch_airports=1)
    )
    assert confirmed_history(d, 80, rival._replace(evidence=e), Policy(), evidence=e)


def test_a_rival_with_positive_measurements_can_challenge_perfect_base_returns():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        ladd=True,
        same_base=True,
        switches=10,
        matches=10,
        fast=1,
        breaks=0,
        shared_routes=5,
        shared_callsigns=0,
        away_switch_airports=0,
        speed_difference=0.02,
    )
    d = Decision(e.real, "history", 29, 9, 10, 10, 6, 5, profile_adjustment=2)
    other = replace(e, real="rival", switches=2, matches=1)
    rival = Assessment(other, 2, 4, 3)
    assert not confirmed_history(d, 80, rival, Policy(), evidence=e)
    for weak in (
        rival._replace(margin=1),
        rival._replace(score=-1),
        rival._replace(signature=0),
        rival._replace(evidence=replace(other, matches=0)),
    ):
        assert confirmed_history(d, 80, weak, Policy(), evidence=e)
    assert confirmed_history(
        d, 80, rival, Policy(), evidence=replace(e, away_switch_airports=1)
    )


def test_weak_ranking_with_conflicting_daily_measurements_and_one_route():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        fast=2,
        switches=4,
        matches=4,
        shared_routes=1,
        away_switch_airports=1,
    )
    d = Decision(e.real, "history", 19, 9, 4, 4, 3, 1, profile_adjustment=2)
    winner = Assessment(e, -1, 4, -2)
    assert not confirmed_history(d, 30, winner, Policy(), evidence=e)
    assert confirmed_history(d, 30, winner._replace(signature=0), Policy(), evidence=e)
    assert confirmed_history(d, 30, winner._replace(score=1), Policy(), evidence=e)


def test_lone_home_contact_needs_clear_separation_or_another_signal():
    e = replace(
        solver_with_rivals().evidence["pia"][0],
        pia_flights=80,
        real_flights=120,
        shared_routes=7,
        nearby=0,
        fast=0,
        away_switch_airports=0,
    )
    d = Decision(e.real, "history", 20, 8, 1, 1, 9, 7, profile_adjustment=2)
    a = Assessment(e, 2.5, 1.5, 0.5)
    assert not confirmed_history(d, 80, a, Policy(), evidence=e)
    for signal in (
        a._replace(signature=1),
        a._replace(margin=3),
        a._replace(margin=None),
        a._replace(evidence=replace(e, nearby=1)),
        a._replace(evidence=replace(e, away_switch_airports=1)),
    ):
        assert confirmed_history(d, 80, signal, Policy(), evidence=signal.evidence)


def test_short_circuits_need_multiple_repairs_a_quick_turn_and_an_away_stop():
    solver = solver_with_rivals()
    e = replace(
        solver.evidence["pia"][0],
        switches=6,
        matches=4,
        fast=4,
        breaks=3,
        shared_routes=0,
        shortest_hours=0.1,
        longest_hours=48,
        speed_difference=0.03,
        away_switch_airports=1,
    )
    d = Decision(e.real, "history", 16, 8, 6, 4, 3, 0, profile_adjustment=1.5)
    a = Assessment(e, -0.5, 4)
    assert confirmed_history(d, 5, a, Policy())
    assert not confirmed_history(d, 5, a._replace(margin=1), Policy())
    assert not confirmed_history(replace(d, profile_adjustment=0), 5, a, Policy())
    for change in (
        {"fast": 3},
        {"breaks": 2},
        {"away_switch_airports": 0},
        {"shortest_hours": 1},
        {"longest_hours": 200},
        {"speed_difference": 0.2},
    ):
        weaker = a._replace(evidence=replace(e, **change))
        assert not confirmed_history(d, 5, weaker, Policy())


@pytest.mark.parametrize("ladd", [True, False])
def test_sparse_gap_requires_two_matches_an_away_stop_and_independent_support(ladd):
    solver = solver_with_rivals()
    e = replace(
        solver.evidence["pia"][0],
        switches=2,
        matches=2,
        breaks=1,
        nearby=1,
        away_switch_airports=1,
        pia_flights=7,
        real_flights=20,
        ladd=ladd,
    )
    a = Assessment(e, 2.75, 2.75, 2.5)
    assert HistoryReview(solver).reason(a, Policy(), 1.5) == "away_repair"
    assert HistoryReview(solver).reason(a, Policy(), 0) is None
    assert HistoryReview(solver).reason(a, Policy(minimum_model_margin=5), 1.5) is None
    for change in (
        {"matches": 1},
        {"breaks": 0},
        {"away_switch_airports": 0},
        {"nearby": 0},
        {"pia_flights": 4},
        {"longest_hours": 400},
        {"speed_difference": 0.15},
    ):
        other = a._replace(evidence=replace(e, **change))
        assert HistoryReview(solver).reason(other, Policy(), 2) is None
    for weak in (a._replace(signature=0), a._replace(margin=2), a._replace(score=2.4)):
        assert HistoryReview(solver).reason(weak, Policy(), 2) is None


def test_review_cannot_retain_a_pair_of_unconfirmed_histories():
    alias = flights_to_flights_df([leg("one", 4, "B", "C"), leg("two", 8, "C", "A")])
    solver = IdentitySolver(alias)
    d = Decision("r", "history", 14, 5, 2, 2, 2, 1)
    choices = {"one": d, "two": replace(d)}
    HistoryReview(solver).review(choices, {}, Policy())
    assert all(not item.accepted for item in choices.values())
    for enabled in (False, True):
        for order in (["one", "two"], ["two", "one"]):
            decisions = {
                i: Decision("r", "registration")
                if i == "one"
                else replace(d, reason="history")
                for i in order
            }
            HistoryReview(solver).review(
                decisions, {}, Policy(use_registered_histories=enabled)
            )
            assert decisions["two"].accepted == enabled


def test_poor_near_tie_with_a_missing_contact_needs_another_source():
    solver = IdentitySolver(
        flights_to_flights_df([leg("pia", 24 * k, "B", "C") for k in range(6)])
    )
    solver.add_batch(flights_to_flights_df([leg("r", -2, "A", "B")]))
    e = replace(solver.evidence["pia"][0], speed_difference=0, fast=1)
    solver.evidence["pia"] = [e]
    result = Decision("r", "history", 19, 8, 5, 4, 5, 4, profile_adjustment=2)
    weak = Assessment(e, -2, 0.1)

    def review(model=weak, decision=result):
        choices = {"pia": replace(decision)}
        HistoryReview(solver).review(choices, {"pia": model}, Policy())
        return choices["pia"].accepted

    assert not review()
    assert review(weak._replace(score=2))
    assert review(weak._replace(margin=1))
    assert review(decision=replace(result, matches=5))
    offsets = pl.DataFrame(
        {
            "icao": ["pia"] * 5 + ["r"] * 10,
            "day": [date(2025, 1, 1) + timedelta(days=k) for k in range(15)],
            "offset_ft": [-70] * 5 + [-80] * 10,
        }
    )
    solver.altitudes = Altitudes(offsets)
    assert review()
    solver.altitudes = Altitudes(offsets.slice(1))
    assert not review()


def test_model_cannot_resolve_collisions_or_displace_registration():
    flights = [
        leg("pia_a", 4, "B", "C"),
        leg("pia_b", 4, "B", "D"),
        leg("a00001", 2, "A", "B"),
    ]
    opts = {
        "history_model": HistoryModel(FixedScores(5, 5)),
        "policy": Policy(minimum_score=60),
    }
    _, result, _ = resolve_pia_mappings(flights, **opts)
    assert result["reason"].to_list() == ["alias_overlap", "alias_overlap"]
    plans = pl.DataFrame({"pia_icao": ["pia_a"], "registration": ["N1"]})
    _, result, _ = resolve_pia_mappings(
        flights, registration_observations=plans, **opts
    )
    assert result["reason"].to_list() == ["registration", "alias_overlap"]


def test_reject_incompatible_or_nonfinite_outputs():
    booster = FixedScores(0, 1, float("nan"))
    with pytest.raises(ValueError, match="Nonfinite"):
        HistoryModel(booster).assess(solver_with_rivals().evidence, {})
    booster.feature_name = lambda: list(reversed(_COLUMNS))
    with pytest.raises(ValueError, match="Incompatible"):
        HistoryModel(booster)
    with pytest.raises(ValueError):
        Policy(minimum_model_margin=float("inf"))
    with pytest.raises(ValueError):
        Policy(minimum_model_score=-1)


def test_fit_roundtrip_and_empty_candidates(tmp_path):
    matrix = np.random.default_rng(74).normal(size=(500, len(_COLUMNS))).astype("f")
    model = HistoryModel.fit(matrix, matrix[:, 1] > 0)
    path = tmp_path / "model.txt"
    model.save(path)
    loaded = HistoryModel.load(path)
    assert not loaded.assess({}, {})
    evidence = solver_with_rivals().evidence
    assert loaded.assess(evidence, {}) == model.assess(evidence, {})
    with pytest.raises(ValueError, match="positive and negative"):
        HistoryModel.fit(matrix, np.zeros(500))


def test_bundled_models_accept_current_measurement_and_history_features():
    root = Path(__file__).resolve().parents[2] / "models" / "pia"
    frame = pl.DataFrame(
        {
            "icao": ["pia", "r"],
            **{name: [5.0, 7.0] for name in FIELDS},
        }
    )
    measurements = SignatureModel.load(root / "history.signatures.txt", frame)
    model = HistoryModel.load(root / "history.txt", measurements)
    assert model.extended
    solver = IdentitySolver(
        flights_to_flights_df([leg("pia", 4, "B", "C")]),
        history_model=model,
    )
    solver.add_batch(flights_to_flights_df([leg("r", 2, "A", "B")]))
    winner = solver._model_winners({})["pia"]
    assert winner.evidence.real == "r"
    assert np.isfinite([winner.score, winner.signature]).all()
    assert solver._model_winners({"pia": "r"}) == {}


@pytest.mark.parametrize("split", [_trips, _blocks])
def test_training_masks_leave_disjoint_legs_and_strip_callsigns(split):
    flights = [
        replace(leg(f"real{n}", 1000 * n + k * 4, "A", "B"), callsign="TEST44")
        for n in (2, 10, 19, 20, 21, 25, 40, 45, 58)
        for k in range(n)
    ]
    original = flights_to_flights_df(flights)
    masked, truth = split(original, 824)
    assert masked["takeoff_time"].n_unique() == len(masked)
    assert set(masked["takeoff_time"]) <= set(original["takeoff_time"])
    assert len(truth) == 9 == truth["pia_icao"].n_unique()
    assert set(masked.filter("pia")["icao"]) == set(truth["pia_icao"])
    assert set(masked.filter(~pl.col("pia"))["icao"]) == set(truth["real"])
    assert set(masked.filter("pia")["callsign"]) == {""}
    assert not masked.filter("pia")["ladd"].any()


def test_training_selection_rejects_duplicates(tmp_path):
    selection = tmp_path / "ids.parquet"
    pl.DataFrame({"icao": ["a", "a"]}).write_parquet(selection)
    with pytest.raises(ValueError, match="distinct"):
        train(tmp_path, selection, tmp_path / "model.txt")


def test_training_excludes_held_aircraft_from_both_roles(tmp_path, monkeypatch):
    from scripts.pia.masked_benchmark import selection_digest

    (tmp_path / "manifest.json").write_text("{}")
    parts = tmp_path / "parts"
    parts.mkdir()
    codes = ["a00001", "a00002", "a00003", "a00004"]
    flights_to_flights_df(
        [
            leg(code, 24 * day + 2 * n, "AAA", "AAA")
            for n, code in enumerate(codes)
            for day in range(30)
        ]
    ).write_parquet(parts / "part=0.parquet")
    selection = tmp_path / "ids.parquet"
    exclude = tmp_path / "held.parquet"
    output = tmp_path / "model.txt"
    pl.DataFrame({"icao": codes[:2]}).write_parquet(selection)
    pl.DataFrame({"icao": ["A00002", "a00003"]}).write_parquet(exclude)
    observed = set()
    add = IdentitySolver.add_batch

    def monitor(self, frame):
        observed.update(frame["icao"])
        add(self, frame)

    monkeypatch.setattr(IdentitySolver, "add_batch", monitor)
    train(tmp_path, selection, output, exclude=[exclude], rounds=1)
    assert observed == {"a00001", "a00004"}
    metadata = json.loads((tmp_path / "model.txt.json").read_text())
    assert metadata["selection_size"] == 2
    assert metadata["aircraft"] == 1
    assert metadata["training_sha256"] == selection_digest(codes[:1])
    assert metadata["exclusion_sha256"] == selection_digest(codes[1:3])
    with pytest.raises(ValueError, match="removed every training aircraft"):
        train(tmp_path, selection, output, exclude=[selection])
    with pytest.raises(ValueError, match="Cannot mask a held-out aircraft"):
        examples(
            tmp_path,
            codes[:2],
            1234,
            trips=False,
            extended=True,
            excluded=frozenset(codes[1:3]),
        )


def test_full_fit_can_reproduce_masks_with_recurring_categories(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    parts = tmp_path / "parts"
    parts.mkdir()
    flights_to_flights_df(
        [
            replace(
                leg("a00001", day * 24, "AAA", "AAA"),
                category="A2" if day % 3 else "A1",
            )
            for day in range(100)
        ]
    ).write_parquet(parts / "part=0.parquet")
    args = tmp_path, ["a00001"], 1234
    default = examples(*args, trips=False, extended=True)
    masked, truth, records = examples(
        *args, trips=False, extended=True, include_mixed_categories=True
    )
    assert default[0].equals(masked) and default[1].equals(truth)
    assert default[2] == []
    assert len(records) == 1 and records[0].evidence.real == "a00001"
    solver = IdentitySolver(masked.filter("pia"))
    solver.add_batch(masked.filter(~pl.col("pia")))
    assert solver.resolve()["reason"].item() == "mixed_categories"


def test_training_cutoff_applies_to_hidden_flights_and_competing_aircraft(
    tmp_path, monkeypatch
):
    (tmp_path / "manifest.json").write_text("{}")
    parts = tmp_path / "parts"
    parts.mkdir()
    flights_to_flights_df(
        [
            leg(code, hour, "AAA", "BBB")
            for code in ("a00001", "a00002")
            for hour in (1, 4, 23.5, 25)
        ]
    ).write_parquet(parts / "part=0.parquet")
    seen = []
    add = IdentitySolver.add_batch

    def monitor(self, frame):
        seen.extend(frame["landing_time"].dt.date())
        add(self, frame)

    monkeypatch.setattr(IdentitySolver, "add_batch", monitor)
    day = date(2025, 1, 1)
    masked, _, _ = examples(
        tmp_path, ["a00001"], 1234, trips=False, extended=False, as_of=day
    )
    assert len(masked) == 2
    assert masked["landing_time"].dt.date().to_list() == [day, day]
    assert seen == [day] * 3  # One known flight and two competing flights.
    selection = tmp_path / "ids.parquet"
    pl.DataFrame({"icao": ["a00001"]}).write_parquet(selection)
    with pytest.raises(ValueError, match="two flights by the cutoff"):
        train(
            tmp_path, selection, tmp_path / "model.txt", as_of=day - timedelta(days=1)
        )
