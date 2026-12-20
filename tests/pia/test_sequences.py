"""Joint chronological evidence for many changes in a single schedule."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise

import polars as pl
import pytest

from pia.history import History, Leg
from pia.sequences import _connected, _Meeting, _regular_airports, _weak_contacts
from pia.solver import IdentitySolver, Policy


def schedule(*, rival=False, plans=None, extra=None):
    # First six trips each have one alias with good independent evidence.
    # Next six split the three intervening legs across three addresses.
    # The middle leg has no direct airport match to the ordinary aircraft.
    rows = []
    for k in range(12):
        first, middle, last, arrival = ["ABCDEF"[(k + n) % 6] for n in range(4)]
        route = ["H", first, middle, "H" if k < 6 else last, arrival, "H"]
        for j, (a, b) in enumerate(pairwise(route)):
            time = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None) + timedelta(
                days=k * 2, hours=2 * j
            )
            pia = j in (1, 2, 3)
            if not pia:
                label = "a00001"
            elif k < 6:
                label = f"outer{k}"
            else:
                label = f"short{k}{j}"
            rows.append(
                {
                    "icao": label,
                    "category": "A3",
                    "ladd": not pia,
                    "pia": pia,
                    "takeoff_time": time,
                    "landing_time": time + timedelta(hours=1),
                    "takeoff_airport_ident": a,
                    "landing_airport_ident": b,
                }
            )
    if extra:
        rows.append({**rows[32], **extra})
    d = pl.DataFrame(rows)
    solver = IdentitySolver(d.filter("pia"), registration_observations=plans)
    ordinary = d.filter(~pl.col("pia"))
    solver.add_batch(ordinary)
    if rival:
        solver.add_batch(ordinary.with_columns(icao=pl.lit("a00002")))
    return solver


def test_chained_switches_recover_the_middle_without_an_individual_candidate():
    solver = schedule()
    before = solver.resolve(Policy(use_sequences=False))
    assert before.filter("accepted").height == 6
    assert (
        before.filter(pl.col("pia_icao") == "short62")["reason"].item()
        == "no_candidate"
    )
    answer = solver.resolve()
    assert answer["accepted"].all()
    assert answer["predicted_icao"].unique().to_list() == ["a00001"]
    added = answer.filter(pl.col("reason") == "sequence")
    assert added.height == 18
    assert added["joint"].all()
    assert added["margin"].min() >= Policy().minimum_sequence_margin
    assert added["matches"].to_list() == [2] * 18
    assert before.filter("accepted").equals(
        answer.filter(pl.col("reason") == "history")
    )
    assert solver.resolve(Policy(joint=False)).equals(before)
    assert solver.resolve(Policy(use_history_anchors=False)).equals(before)
    assert solver.resolve(Policy(minimum_sequence_margin=100)).equals(before)


def test_equal_quality_schedules_must_abstain_even_with_no_margin_requirement():
    solver = schedule(rival=True)
    result = solver.resolve(Policy(minimum_sequence_margin=0))
    assert not result["accepted"].any()


def test_forbidden_history_breaks_both_sides_of_a_short_sequence():
    solver = schedule()
    result = solver.resolve(forbidden_mapping={"short62": "a00001"})
    assert not result.filter(pl.col("pia_icao").str.starts_with("short6"))[
        "accepted"
    ].any()
    assert solver.resolve().filter("accepted").height == 24


def test_recurring_competitor_blocks_isolated_contact_and_unrelated_sequence():
    solver = schedule()
    # Supply a candidate from a different batch. Five perfect changes at
    # the base and three repeated routes are substantial competition even
    # when long waits leave its score below the standalone cutoff.
    template = solver.evidence["outer0"][0]
    rival = replace(
        template,
        real="a00002",
        switches=5,
        matches=5,
        shared_routes=3,
        shared_airports=5,
        same_base=True,
        away_switch_airports=0,
        nearby=0,
        fast=0,
        close=0,
        recency=0.5,
        shortest_hours=60,
        longest_hours=240,
        breaks=0,
        route_footprint=0.1,
        footprint=0.5,
    )
    distant = replace(
        template,
        switches=1,
        matches=1,
        shared_routes=1,
        away_switch_airports=1,
        nearby=0,
        fast=0,
        close=0,
        recency=0.5,
        shortest_hours=48,
        longest_hours=48,
        breaks=0,
    )
    solver.evidence["outer0"] = [rival, distant]
    solver.evidence["short62"] = [replace(rival, pia="short62")]
    result = solver.resolve()
    lone = result.filter(pl.col("pia_icao") == "outer0").row(0, named=True)
    assert lone["score"] > Policy().minimum_score and not lone["accepted"]
    assert lone["reason"] == "competing_history"
    # Both sides of the split trip lose their support as well.
    assert not result.filter(pl.col("pia_icao").str.starts_with("short6"))[
        "accepted"
    ].any()
    removed = solver.resolve(
        forbidden_mapping={"outer0": "a00002", "short62": "a00002"}
    )
    assert removed["accepted"].all()
    # An impossible alternative cannot prevent the coherent group fit.
    solver.evidence["short62"] = [
        replace(rival, pia="short62", implausible_switch=True)
    ]
    solver.evidence["outer0"] = [rival, replace(distant, nearby=1)]
    assert solver.resolve()["accepted"].all()


def test_registration_conflict_cannot_be_bypassed_by_joint_inference():
    plans = pl.DataFrame(
        {"pia_icao": ["short62", "short62"], "registration": ["N1", "N2"]}
    )
    result = schedule(plans=plans).resolve()
    row = result.filter(pl.col("pia_icao") == "short62")
    assert row["reason"].item() == "conflicting_registrations"
    assert not row["accepted"].item()


def test_previously_accepted_flight_blocks_colliding_optional_legs():
    solver = schedule(
        extra={"icao": "filed"},
        plans=pl.DataFrame({"pia_icao": ["filed"], "registration": ["N1"]}),
    )
    answer = solver.resolve()
    assert (
        answer.filter(pl.col("pia_icao") == "filed")["reason"].item() == "registration"
    )
    assert not answer.filter(pl.col("pia_icao") == "short62")["accepted"].item()


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_invalid_sequence_margin(value):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        Policy(minimum_sequence_margin=value)


def _leg(address, start, origin, destination):
    hour = 3_600_000
    return Leg(
        address,
        start * hour,
        (start + 1) * hour,
        origin,
        destination,
        None,
        None,
        None,
        None,
        "",
        "A2",
        False,
    )


def test_both_frequent_ends_of_a_shuttle_are_home_airports():
    root = History([_leg("r", 0, "H", "X"), _leg("r", 6, "X", "H")])
    merged = root.flights + [_leg("a", 2, "X", "Q"), _leg("b", 4, "Q", "X")]
    assert root.base == "H"
    assert _regular_airports(root, merged) == {"H", "X"}


def test_side_trips_do_not_turn_a_shuttle_terminal_into_an_away_stop():
    # Ten of twenty flights use X. The other five trips go elsewhere.
    legs = []
    for k in range(10):
        stop = "X" if k % 2 else f"A{k}"
        legs.extend([_leg("r", 4 * k, "H", stop), _leg("r", 4 * k + 2, stop, "H")])
    root = History(legs)
    assert _regular_airports(root, legs) == {"H", "X"}
    assert _regular_airports(root, legs[:-1]) == {"H"}


def _pair(wait, *, peer=True, stop="X", longitude=0):
    before = _leg("a", 0, "H", stop)._replace(
        first_lat=0, first_lon=-5, last_lat=0, last_lon=0
    )
    after = _leg("b" if peer else "r", 1 + wait, stop, "Z")._replace(
        first_lat=0, first_lon=longitude, last_lat=0, last_lon=5
    )
    return _Meeting(before, after, peer)


def test_only_two_contacts_and_a_rapid_turnaround_at_a_distance():
    anchor = History([_leg("r", 0, "H", "X"), _leg("r", 10, "X", "H")])
    first = _pair(2, peer=False)
    rapid = _pair(1 / 60, peer=False, longitude=0.01)
    assert _weak_contacts(anchor, [first, rapid], {"H"}, 10)
    nearby = _pair(1 / 60, peer=False, longitude=0.001)
    assert not _weak_contacts(anchor, [first, nearby], {"H"}, 10)
    local = rapid._replace(arrival=rapid.arrival._replace(first_lon=0.1))
    assert not _weak_contacts(anchor, [first, local], {"H"}, 10)
    assert not _weak_contacts(anchor, [first, rapid, nearby], {"H"}, 10)


def test_distant_overnight_contact_requires_a_prompt_or_direct_meeting():
    anchor = History([_leg("r", 12 * k, "H", "X") for k in range(100)])
    distant = _pair(36, longitude=0.04)
    assert _weak_contacts(anchor, [distant, _pair(8)], {"H"}, 10)
    assert not _weak_contacts(anchor, [distant, _pair(4)], {"H"}, 10)
    assert not _weak_contacts(anchor, [distant, _pair(8, peer=False)], {"H"}, 10)
    occasional = History([_leg("r", 48 * k, "H", "X") for k in range(100)])
    assert not _weak_contacts(occasional, [distant, _pair(8)], {"H"}, 10)


def test_slow_indirect_contacts_on_a_busy_shuttle_need_stronger_support():
    anchor = History([_leg("r", k * 12, "H", "X") for k in range(100)])
    late = _pair(96)
    assert _weak_contacts(anchor, [late, _pair(3)], {"H"}, 6)
    assert not _weak_contacts(anchor, [late, _pair(3)], {"H"}, 8)
    assert not _weak_contacts(anchor, [late, _pair(3, stop="A")], {"H"}, 6)
    assert not _weak_contacts(anchor, [late, _pair(3, peer=False)], {"H"}, 6)
    assert not _weak_contacts(anchor, [_pair(12), _pair(3)], {"H"}, 6)


def test_an_isolated_round_trip_needs_prompt_contacts_and_a_decisive_member():
    root = History([_leg("r", 0, "H", "H"), _leg("r", 25, "H", "H")])
    short = {
        "a": History([_leg("a", 2, "H", "Z")]),
        "b": History([_leg("b", 22, "Z", "H")]),
    }
    slow = {
        "a": History([_leg("a", 10, "H", "Z")]),
        "b": History([_leg("b", 14, "Z", "H")]),
    }
    assert _connected(root, short, {}, {"a": 5, "b": 2}) == {"a", "b"}
    assert not _connected(root, short, {}, {"a": 2, "b": 2})
    assert not _connected(root, slow, {}, {"a": 8, "b": 10})
    assert _connected(root, slow, {"a": "r"}, {"b": 3}) == {"a", "b"}


def test_single_trip_that_fits_another_day_needs_stronger_evidence():
    trip = {
        "a": History([_leg("a", 2, "H", "Z")]),
        "b": History([_leg("b", 5, "Z", "H")]),
    }
    ordinary = [_leg("r", t, "H", "H") for t in (0, 7, 24)]
    # The same trip could be inserted one day later between two
    # circuits with the same one-hour waits at both ends.
    repeated = History([*ordinary, _leg("r", 31, "H", "H")])
    assert not _connected(repeated, trip, {}, {"a": 5, "b": 3})
    assert _connected(repeated, trip, {}, {"a": 8, "b": 3}) == {"a", "b"}
    # Moving the last circuit two hours earlier removes the alternative.
    earlier = History([*ordinary, _leg("r", 29, "H", "H")])
    assert _connected(earlier, trip, {}, {"a": 5, "b": 3}) == {"a", "b"}


def test_another_day_requires_comparable_terminal_positions_and_waits():
    def local(code, start, origin, end):
        return _leg(code, start, origin, end)._replace(
            first_lat=38.0, first_lon=-90.0, last_lat=38.0, last_lon=-90.0
        )

    trip = {
        "a": History([local("a", 26, "H", "Z")]),
        "b": History([local("b", 29, "Z", "H")]),
    }
    home = [local("r", t, "H", "H") for t in (7, 24, 31)]

    def connected(first):
        return _connected(History([first, *home]), trip, {}, {"a": 4, "b": 3})

    first = local("r", 0, "H", "H")
    assert not connected(first)
    # The earlier day either misses the ramp, needs a longer wait,
    # or starts at a different airport.
    assert connected(first._replace(last_lat=38.2)) == {"a", "b"}
    assert connected(local("r", -1, "H", "H")) == {"a", "b"}
    assert connected(first._replace(destination="Q")) == {"a", "b"}


def test_separate_visits_under_the_same_aliases_are_not_one_isolated_trip():
    trip = {
        "a": History([_leg("a", t, "H", "Z") for t in (2, 26)]),
        "b": History([_leg("b", t, "Z", "H") for t in (5, 29)]),
    }
    anchor = History([_leg("r", t, "H", "H") for t in (0, 7, 24, 31, 48, 55)])
    assert _connected(anchor, trip, {}, {"a": 5, "b": 3}) == {"a", "b"}


def test_local_circuits_need_two_prompt_contacts_for_an_unfamiliar_trip():
    home = [_leg("r", t, "H", "H") for t in (0, 25, 30, 37)]
    trip = {
        "a": History([_leg("a", 2, "H", "Z")]),
        "b": History([_leg("b", 5, "Z", "H")]),
    }
    assert not _connected(History(home), trip, {})
    known = History([*home, _leg("r", 42, "H", "Z"), _leg("r", 47, "Z", "H")])
    assert _connected(known, trip, {}) == {"a", "b"}
    trip["b"] = History([_leg("b", 18, "Z", "H")])
    assert _connected(History(home), trip, {}) == {"a", "b"}


def test_an_indirect_contact_needs_a_short_wait_or_nearby_position():
    root = History(
        [
            _leg("r", 0, "H", "X"),
            _leg("r", 400, "H", "H"),
            _leg("r", 435, "H", "H"),
        ]
    )
    arriving = _leg("a", 2, "X", "Z")._replace(last_lat=45.0, last_lon=0.0)
    leaving = _leg("b", 20, "Z", "H")._replace(first_lat=45.05, first_lon=0.0)
    trip = {"a": History([arriving]), "b": History([leaving])}
    assert _connected(root, trip, {}) == {"a"}
    trip["b"] = History([leaving._replace(first_lat=45.01)])
    assert _connected(root, trip, {}) == {"a", "b"}
    trip["b"] = History([_leg("b", 9, "Z", "H")])
    assert _connected(root, trip, {}) == {"a", "b"}


def test_quick_home_contacts_on_different_trips_do_not_confirm_either_one():
    root = History(
        [
            _leg("r", 0, "N", "H"),
            _leg("r", 74, "H", "P"),
            _leg("r", 78, "P", "H"),
            _leg("r", 126, "H", "Q"),
        ]
    )
    # The first trip comes back quickly. The second leaves quickly.
    visits = {
        "a": History([_leg("a", 68, "H", "X"), _leg("a", 80, "H", "Y")]),
        "b": History([_leg("b", 71, "X", "H"), _leg("b", 83, "Y", "H")]),
    }
    assert not _connected(root, visits, {})
    faster = History([_leg("r", 65, "N", "H"), *root.flights[1:]])
    assert _connected(faster, visits, {}) == {"a", "b"}


def test_quick_solo_trip_cannot_confirm_a_later_change_between_aliases():
    root = History([_leg("r", k, "H", "H") for k in (0, 8, 100)])
    first = [_leg("a", 2, "H", "X"), _leg("a", 5, "X", "H")]
    visits = {
        "a": History([*first, _leg("a", 40, "Y", "H")]),
        "b": History([_leg("b", 38, "H", "Y")]),
    }
    assert not _connected(root, visits, {})
    # Assigning part of the quick trip to b puts the change inside it.
    visits["a"] = History([first[1], _leg("a", 40, "Y", "H")])
    visits["b"] = History([_leg("b", 2, "H", "X"), _leg("b", 38, "H", "Y")])
    assert _connected(root, visits, {}) == {"a", "b"}


@pytest.mark.parametrize("start", [56, 58])
def test_isolated_circuits_cannot_borrow_a_contact_from_another_visit(start):
    root = History([_leg("r", k, "H", "H") for k in (0, 60, 68)])
    visits = {
        "a": History(
            [
                *(_leg("a", t, "H", "H") for t in range(start, 60, 2)),
                _leg("a", 62, "H", "Y"),
            ]
        ),
        "b": History([_leg("b", 65, "Y", "H")]),
    }
    assert not _connected(root, visits, {})
    earlier = History([_leg("r", 34, "H", "H"), *root.flights[1:]])
    assert _connected(earlier, visits, {}) == {"a", "b"}


@pytest.mark.parametrize(
    ("local", "late", "expected"),
    [
        (False, False, {"a", "b"}),
        (True, False, set()),
        (False, True, set()),
    ],
)
def test_home_visits_cannot_cherry_pick_just_the_close_together_trips(
    local, late, expected
):
    stop = "H" if local else "Z"
    root = History(
        [
            _leg("r", 0, stop, "H"),
            _leg("r", 90, "H", stop),
            _leg("r", 95, stop, "H"),
            _leg("r", 200, "H", stop),
            _leg("r", 205, stop, "H"),
            _leg("r", 700 if late else 300, "H", stop),
        ]
    )
    visits = {
        key: History([_leg(key, time + offset, x, y) for time in (40, 140, 240)])
        for key, offset, x, y in (("a", 0, "H", "M"), ("b", 2, "M", "H"))
    }
    assert _connected(root, visits, {}, {"a": 5, "b": 5}) == expected
