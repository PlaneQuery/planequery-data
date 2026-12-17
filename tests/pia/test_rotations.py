"""Rotation evidence must stop after one additional address change."""

from datetime import UTC, datetime, timedelta
from itertools import pairwise

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.equipment import Profile
from pia.history import combined_history, compare
from pia.solver import IdentitySolver, Policy
from scripts.pia.validate_rotations import mask_rotations, score_rotations

START = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None)


def route(icao, start, airports="ABCABCA", callsign=""):
    return [
        Flight(
            icao,
            START + timedelta(hours=start + i * 2),
            START + timedelta(hours=start + i * 2 + 1),
            origin,
            destination,
            pia=icao.startswith("pia"),
            ladd=not icao.startswith("pia"),
            callsign=callsign,
        )
        for i, (origin, destination) in enumerate(pairwise(airports))
    ]


def make_solver(
    *,
    flights=None,
    ordinary=None,
    plans=(("pia_filed", "N1"),),
    via_route=False,
    callsign="",
):
    if flights is None:
        flights = route("pia_new", 14)
    if ordinary is None:
        ordinary = route("a00001", 0, "XA")
    registered = route("pia_filed", 2, callsign=callsign)
    solver = IdentitySolver(
        flights_to_flights_df(registered + flights),
        registration_observations=pl.DataFrame(
            plans,
            schema={"pia_icao": pl.String, "registration": pl.String},
            orient="row",
        ).with_columns(pl.lit(via_route).alias("via_route")),
    )
    solver.add_batch(flights_to_flights_df(ordinary))
    return solver


def predictions(solver, *args, **kwargs):
    result = solver.resolve(*args, **kwargs).filter("accepted")
    return dict(result.select("pia_icao", "predicted_icao").iter_rows())


def test_registered_alias_supplies_new_history_without_changing_earlier_answer():
    solver = make_solver()
    direct = {"pia_filed": "a00001"}
    assert predictions(solver, Policy(use_registered_histories=False)) == direct
    assert predictions(solver) == {**direct, "pia_new": "a00001"}
    assert predictions(solver, forbidden_mapping={"pia_new": "a00001"}) == direct
    row = solver.resolve().filter(pl.col("pia_icao") == "pia_new").row(0, named=True)
    assert row["reason"] == "history" and row["supporting_alias"] == "pia_filed"
    assert row["margin"] >= 4 and row["score"] >= 17
    assert row["registration_source"] is None and row["shared_routes"] == 3
    assert score_rotations(solver, {"pia_new": "a00001"})["added_correct"] == 1


def numbered_route(code, start, numbers):
    flights = route(code, start, "ABC" * (len(numbers) // 3) + "A")
    for flight, number in zip(flights, numbers, strict=True):
        flight.callsign = f"FLX{number:03}"
    return flights


def test_repeating_flight_numbers_need_frequent_changes_or_enough_variety():
    # A daily service can reuse the same small set of flight numbers.
    frequent = numbered_route("pia_a", 0, list(range(6)) * 4)
    occasional = numbered_route("pia_b", 0, [i // 4 for i in range(24)])
    fixed = numbered_route("pia_c", 0, [1] * 24)
    sparse = numbered_route("pia_d", 0, [1, 2, 3])
    solver = IdentitySolver(
        flights_to_flights_df(frequent + occasional + fixed + sparse)
    )
    a, b, c, d = (solver.index.aliases[f"pia_{key}"] for key in "abcd")
    assert a.changing_designators == {"FLX"}
    assert not b.changing_designators
    assert not c.changing_designators
    assert not d.changing_designators


@pytest.mark.parametrize(
    ("start", "corroborated", "accepted"),
    [
        (36, False, True),  # 23 hours after the previous arrival
        (37, False, False),  # 24 hours
        (74, False, False),
        (74, True, True),  # A second matching change on the combined timeline
    ],
)
def test_one_handoff_under_changing_flight_numbers(start, corroborated, accepted):
    first = numbered_route("pia_filed", 2, range(6))
    second = numbered_route("pia_new", start, range(6))
    ordinary = route("a00001", 0, "XA")
    if corroborated:
        ordinary += route("a00001", start + 12, "AX")
    solver = IdentitySolver(
        flights_to_flights_df(first + second),
        registration_observations=pl.DataFrame(
            {"pia_icao": ["pia_filed"], "registration": ["N1"]}
        ),
    )
    solver.add_batch(flights_to_flights_df(ordinary))
    row = solver.resolve().filter(pl.col("pia_icao") == "pia_new").row(0, named=True)
    assert row["accepted"] == accepted
    assert row["shared_callsigns"] == 0
    if accepted:
        assert row["supporting_alias"] == "pia_filed"
        assert row["switches"] == row["matches"] == (2 if corroborated else 1)


def test_a_long_fixed_history_does_not_reinstate_an_alias_flight_number():
    original = route("pia_old", 0, "ABC" * 20 + "A")
    changing = numbered_route("pia_filed", 120, range(6))
    later = numbered_route("pia_new", 132, range(6))
    solver = IdentitySolver(
        flights_to_flights_df(original + changing + later),
        callsign_observations=pl.DataFrame(
            {"pia_icao": ["pia_filed", "pia_new"], "callsign": ["JET98", "JET98"]}
        ),
    )
    aliases = solver.index.aliases
    child, parent = aliases["pia_new"], aliases["pia_filed"]
    # A separate shared callsign is still evidence in the direct comparison.
    assert compare(child, parent).shared_callsigns == 1
    combined = combined_history(aliases["pia_old"], [parent])
    assert combined.changing_designators == {"FLX"}
    # Only the flight rows supply callsigns on the pooled timeline.
    assert compare(child, combined).shared_callsigns == 0


@pytest.mark.parametrize(
    "options",
    [
        {"via_route": True},
        {"plans": (), "callsign": "N1"},
        {"ordinary": []},
        {"ordinary": route("a00001", 2, "XA")},
        {"ordinary": route("a00001", 0, "XA") + route("a00001", 14)},
        {"plans": (("pia_filed", "N1"), ("pia_filed", "N2"))},
        {"flights": route("pia_new", 10)},
        {"flights": route("pia_new", 14, "BCABCAB")},
        {"flights": route("pia_new", 14, "ABABABA")},
        {"flights": route("pia_new", 14 + 91 * 24)},
        # An ordinary leg intervenes between two apparently adjacent aliases.
        {"ordinary": route("a00001", 13, "AA")},
    ],
)
def test_filed_history_needs_registration_routes_and_adjacent_switch(options):
    assert "pia_new" not in predictions(make_solver(**options))


def test_filed_history_rejects_conflicting_equipment_and_forbidden_anchor():
    solver = make_solver()
    profiles = {
        "pia_filed": Profile(1, 1, 1, True, True, 400, 40000),
        "pia_new": Profile(0, 0, 0, False, False, 100, 8000),
    }
    assert "pia_new" not in predictions(solver, profiles=profiles)
    assert "pia_new" not in predictions(
        solver, forbidden_mapping={"pia_filed": "a00001"}
    )


def test_filed_history_does_not_chain_through_a_history_prediction():
    first = route("pia_new", 14, "ABCDEFDA")
    last = route("pia_last", 30, "ADEFDA")
    accepted = predictions(make_solver(flights=first + last))
    assert accepted == {"pia_filed": "a00001", "pia_new": "a00001"}


def test_filed_history_does_not_choose_between_equal_competitors():
    solver = make_solver(
        flights=route("pia_new", 14) + route("pia_other", 2),
        ordinary=route("a00001", 0, "XA") + route("a00002", 0, "XA"),
        plans=(("pia_filed", "N1"), ("pia_other", "N1A")),
    )
    assert predictions(solver) == {"pia_filed": "a00001", "pia_other": "a00002"}


@pytest.mark.parametrize(
    ("rival_route", "reason", "effect"),
    [("BA", "history", "corrected_wrong"), ("ABCA", "ambiguous", "withdrew_wrong")],
)
def test_filed_history_must_compete_with_strong_ordinary_candidate(
    rival_route, reason, effect
):
    solver = make_solver(
        ordinary=route("a00001", 0, "XA") + route("a00002", 4, rival_route)
    )
    baseline = predictions(solver, Policy(use_registered_histories=False))
    assert baseline["pia_new"] == "a00002"
    result = solver.resolve().filter(pl.col("pia_icao") == "pia_new").row(0, named=True)
    assert result["predicted_icao"] == "a00001"
    assert result["supporting_alias"] == "pia_filed"
    assert result["reason"] == reason
    assert result["accepted"] == (result["margin"] >= Policy().minimum_margin)
    assert score_rotations(solver, {"pia_new": "a00001"})[effect] == 1


def test_filed_history_collision_leaves_both_new_aliases_unassigned():
    solver = make_solver(flights=route("pia_new", 14) + route("pia_other", 14))
    assert predictions(solver) == {"pia_filed": "a00001"}
    rejected = solver.resolve().filter(~pl.col("accepted"))
    assert set(rejected["reason"]) == {"alias_overlap", "ambiguous"}
    assert rejected["joint"].all() and rejected["margin"].to_list() == [0, 0]


@pytest.mark.parametrize("source", ["broadcast", "history", "matched_plan"])
def test_secondary_history_requires_registration_or_strong_independent_evidence(source):
    # Ordinary and registered blocks have three matching switches at XYZ.
    # The last block uses ABC only and is invisible to the ordinary one.
    ordinary = route("a00001", 0, "XYZX") + route("a00001", 12, "XYZX")
    first = route("pia_first", 6, "XYZX") + route("pia_first", 18, "XABCABCA")
    if source == "broadcast":
        first[0].callsign = "N1"
    via_route = pl.DataFrame(
        {"pia_icao": ["pia_first"], "registration": ["N1"], "via_route": [True]}
    )
    solver = IdentitySolver(
        flights_to_flights_df(first + route("pia_last", 34)),
        registration_observations=via_route if source == "matched_plan" else None,
    )
    solver.add_batch(flights_to_flights_df(ordinary))
    unlinked = {"pia_first": "a00001"}
    linked = {**unlinked, "pia_last": "a00001"}
    assert predictions(solver, Policy(use_registered_histories=False)) == (
        linked if source == "history" else unlinked
    )
    assert predictions(solver, Policy(use_history_anchors=False)) == (
        linked if source == "broadcast" else unlinked
    )
    assert predictions(solver) == (unlinked if source == "matched_plan" else linked)


def test_rotation_mask_hides_both_aliases_and_uses_only_ordinary_callsign():
    rows = route("a00001", 0, callsign="N1") + route("a00002", 0, callsign="N1A")
    for f in rows:
        f.registration = f.callsign
        f.owner = "identity"
    masked, plans, truth = mask_rotations(flights_to_flights_df(rows))
    assert set(truth.values()) == {"a00001", "a00002"}
    assert not set(truth).intersection(plans["pia_icao"])
    assert {n_number_to_icao(c) for c in plans["registration"]} == set(truth.values())
    aliases = masked.filter("pia")
    assert aliases.height == 8 and not aliases["ladd"].any()
    assert aliases["icao"].n_unique() == 4
    assert masked.height == len(rows)
    for column in ("registration", "owner", "callsign"):
        assert aliases[column].unique().to_list() == [""]
    # A callsign visible only on a hidden block cannot seed a synthetic filing.
    rows = route("a00001", 0, callsign="N1")
    for f in rows[-2:]:
        f.callsign = ""
    with pytest.raises(ValueError, match="No ordinary blocks"):
        mask_rotations(flights_to_flights_df(rows))


def rotating_histories(*, rival=False, follow_up=False):
    ordinary = route("a00001", 0, "ABCABCABCA")
    aliases = route("pia_middle", 20, "ABCADFGDFG")
    aliases += route("pia_new", 40, "GDFGDFGHIJ" if follow_up else "GDFGDFG")
    if follow_up:
        aliases += route("pia_last", 62, "JHIJHIJ")
    solver = IdentitySolver(flights_to_flights_df(aliases))
    if rival:
        # A lower-scoring but clear ordinary match at the second change.
        flights = route("a00002", 32, "DFG")
        for flight in flights:
            flight.ladd = False
        ordinary += flights
    solver.add_batch(flights_to_flights_df(ordinary))
    return solver


def test_unfiled_rotations_require_independent_support_on_both_changes():
    solver = rotating_histories(follow_up=True)
    first = {"pia_middle": "a00001"}
    assert predictions(solver, Policy(use_history_anchors=False)) == first
    assert predictions(solver) == {**first, "pia_new": "a00001"}
    assert not predictions(solver, forbidden_mapping=first)
    assert predictions(solver, forbidden_mapping={"pia_new": "a00001"}) == first
    assert predictions(solver, Policy(minimum_score=19)) == first
    d = solver.resolve().filter(pl.col("pia_icao") == "pia_new").row(0, named=True)
    assert d["supporting_alias"] == "pia_middle"
    assert d["reason"] == "history" and d["score"] >= 21


@pytest.mark.parametrize("start", [40, 74])
def test_joint_reassignment_rebuilds_the_entire_supporting_timeline(start):
    ordinary = route("a00001", 0, "ABCABCABCA", callsign="OPR1")
    ordinary += route("a00002", 0, "AYZAYZAYZA", callsign="OPR1")
    # Two clear matches initially support a third through the middle alias.
    prior = route("pia_prior", -40, "ABCABCADFGDFGDFGDFGA")
    aliases = route("pia_middle", 20, "ABCADFGDFG") + route("pia_new", start, "GDFGDFG")
    # The registered alias forces its ambiguous neighbour onto a00001.
    # This displaces the earlier alias while leaving the middle one intact.
    aliases += route("pia_rival", -20, "ABCAYZA", callsign="OPR1")
    aliases += route("pia_registered", -20, "AYZAYZA", callsign="N1A")

    def build(rows):
        solver = IdentitySolver(flights_to_flights_df(rows))
        solver.add_batch(flights_to_flights_df(ordinary))
        return solver

    solver = build(aliases + prior)
    independent = solver.resolve(Policy(joint=False)).filter("accepted")
    assert {"pia_prior", "pia_middle", "pia_new"} <= set(independent["pia_icao"])
    result = solver.resolve()
    accepted = set(result.filter("accepted")["pia_icao"])
    assert {"pia_rival", "pia_middle"} <= accepted
    assert "pia_prior" not in accepted
    assert ("pia_new" in accepted) == (start == 40)
    # Even a surviving match must have its score and margin recomputed.
    new = pl.col("pia_icao") == "pia_new"
    assert result.filter(new).equals(build(aliases).resolve().filter(new))
    assert solver.resolve(Policy(joint=False)).filter("accepted").equals(independent)


def test_an_inferred_parent_cannot_displace_a_strong_ordinary_match():
    solver = rotating_histories(rival=True)
    result = predictions(solver, Policy(use_history_anchors=False))
    assert result == {"pia_middle": "a00001", "pia_new": "a00002"}
    assert predictions(solver) == result


def test_incompatible_equipment_at_either_change_excludes_unfiled_rotation():
    solver = rotating_histories()
    a = Profile(1, 1, 1, True, True, 410, 40000)
    b = Profile(1, 0, 1, False, False, 380, 40000)
    for key in ("a00001", "pia_new"):
        observed = {key: b, "pia_middle": a}
        assert "pia_new" not in predictions(solver, profiles=observed)


def test_rotation_benchmark_can_withhold_both_registrations():
    results = score_rotations(
        rotating_histories(), {"pia_new": "a00001"}, hide_filing=True
    )
    assert results["without_history_anchors"]["assigned"] == 0
    assert results["with_history_anchors"] == {
        "assigned": 1,
        "correct": 1,
        "wrong": 0,
        "wrong_if_absent": 0,
    }
