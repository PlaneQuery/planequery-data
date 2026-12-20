"""A shared service at a busy airport is insufficient by itself."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from random import Random

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.altimetry import Altitudes
from pia.equipment import Profile
from pia.excursions import boundary_heights, bracketed_trips, sequence_trips
from pia.history import History, Leg, compare
from pia.history_model import Assessment
from pia.solver import Decision, IdentitySolver, Policy
from scripts.pia import validate_excursions

HOUR = 3_600_000
DAY = 24 * HOUR
LONGITUDE = {"H": 0, "X": 20, "Y": -14, "W": 20.5, "Z": 5}
PROFILE = Profile(1, 2, 2, True, True, 500, 41000)


def circuit_solver(change=""):
    start = datetime(2024, 4, 1, tzinfo=UTC)
    real = n_number_to_icao("N301")
    assert real

    def flight(code, hour, origin, destination):
        return Flight(
            code,
            start + timedelta(hours=hour),
            start + timedelta(hours=hour + 0.5),
            origin,
            destination,
            callsign="N301" if code == real else "ABC444",
            first_lat=0,
            last_lat=0,
            first_lon=LONGITUDE[origin],
            last_lon=LONGITUDE[destination],
            first_baro_altitude_ft=150,
            category="A1",
            pia=code != real,
        )

    hidden = [
        flight("alias", 0.75, "H", "H"),
        flight("alias", 24, "H", "X"),
        flight("alias", 48, "X", "W"),
        flight("alias", 72, "W", "Y"),
        flight("alias", 96, "Y", "H"),
    ]
    old = [flight(real, k * 24, *("HX" if k % 2 == 0 else "XH")) for k in range(-20, 0)]
    old.extend(
        [
            flight(real, 0, "H", "H"),
            flight(real, 2, "H", "H"),
            flight(real, 120, "H", "Y" if change != "route" else "X"),
        ]
    )
    if change == "location":
        old[-2] = replace(old[-2], first_lon=0.001)
    if change == "elevation":
        old[-2] = replace(old[-2], first_baro_altitude_ft=125)
    if change == "position":
        hidden[0] = replace(hidden[0], last_lon=None)
    if change == "height":
        hidden[0] = replace(hidden[0], first_baro_altitude_ft=None)
    if change == "flight":
        old[-2] = flight(real, 9, "H", "H")
    if change == "name":
        old[0] = replace(old[0], callsign="N302")
    if change == "path":
        hidden[2] = replace(hidden[2], first_lon=LONGITUDE["Z"])
    if change == "near":
        hidden = [replace(f, first_lon=0.1, last_lon=0.1) for f in hidden[1:]]
        hidden.insert(0, flight("alias", 0.75, "H", "H"))
        hidden[1] = replace(hidden[1], first_lon=0)
        hidden[-1] = replace(hidden[-1], last_lon=0)
    if change == "single_trip":
        hidden[2] = replace(hidden[2], last_lon=1)
        hidden[3] = replace(hidden[3], first_lon=1, last_lon=2)
        hidden[-1] = replace(hidden[-1], first_lon=2)
    solver = IdentitySolver(
        flights_to_flights_df(hidden),
        altitude_observations=pl.DataFrame(
            schema={"icao": pl.String, "day": pl.Date, "offset_ft": pl.Float64}
        ),
    )
    solver.add_batch(flights_to_flights_df(old))
    if change == "competitor":
        solver.add_batch(
            flights_to_flights_df([flight("other", 3, "H", "X")]).with_columns(
                pia=False
            )
        )
    return solver, real


def test_circuits_are_verified_on_a_later_trip_before_acceptance():
    solver, real = circuit_solver()
    policy = Policy(minimum_score=100)
    assert real in solver.profile_candidates(100)
    result = solver.resolve(policy, {real: PROFILE}).row(0, named=True)
    assert result["accepted"] and result["predicted_icao"] == real
    assert result["reason"] == "local_circuits"
    assert result["matches"] == result["switches"] == 4
    assert not solver.resolve(
        policy, {real: PROFILE}, forbidden_mapping={"alias": real}
    )["accepted"].item()
    conflict = replace(PROFILE, sda=0, nic_baro=0)
    assert not solver.resolve(policy, {real: PROFILE, "alias": conflict})[
        "accepted"
    ].item()


@pytest.mark.parametrize(
    "change",
    [
        "location",
        "elevation",
        "position",
        "height",
        "flight",
        "name",
        "route",
        "path",
        "near",
        "single_trip",
        "competitor",
    ],
)
def test_circuits_reject_coincidental_or_incomplete_matches(change):
    solver, real = circuit_solver(change)
    assert not solver.resolve(Policy(minimum_score=100), {real: PROFILE})[
        "accepted"
    ].item()


def leg(code, day, origin, destination, number=1):
    length = abs(LONGITUDE[destination] - LONGITUDE[origin]) * 111
    return Leg(
        code,
        int(day * DAY),
        int(day * DAY + length * HOUR / 750),
        origin,
        destination,
        0,
        LONGITUDE[origin],
        0,
        LONGITUDE[destination],
        f"ABC{number}",
        "A3",
        False,
    )


def scenario(*, truncated=False):
    regular = [leg("jet", k, *("HX" if k % 2 else "XH")) for k in range(1, 101)]
    known = {
        f"peer{k}": History([leg(f"peer{k}", k, *("HX" if k % 2 else "XH"), k)])
        for k in range(101, 121)
    }
    outbound = leg("out", 110.25, "H", "X", 140)
    inbound = leg("back", 110.6, "W" if truncated else "X", "H", 170)
    return {
        "anchors": {"jet": History(regular)},
        "aliases": known | {"out": History([outbound]), "back": History([inbound])},
        "accepted": dict.fromkeys(known, "jet"),
        "sequences": set(known),
        "eligible": {"out", "back"},
        "forbidden": {},
        "profiles": dict.fromkeys(("out", "back", "jet"), PROFILE),
        "heights": {},
    }


def bracketed_scenario(*, bias=90, extra=None, offset=0, single_route=False):
    regular = [
        leg("jet", day, *("HX" if day % 2 == 0 else "XH"))._replace(ladd=True)
        for day in [*range(18), *range(56, 74)]
    ]
    if extra is not None:
        regular.append(leg("jet", extra, "H", "Y"))
        regular.sort(key=lambda f: f.start)
    aliases = {}
    for name, start, length in [("first", 20, 8), ("last", 40, 8), ("middle", 30, 4)]:
        aliases[name] = History(
            [
                leg(name, day, *("HX" if day % 2 == 0 else "XH"), day + 100)
                for day in range(start, start + length)
            ]
        )
    if single_route:
        aliases["last"] = History(
            [
                leg("last", day, *("HY" if day % 2 == 0 else "YH"), day + 100)
                for day in range(40, 48)
            ]
        )
    anchors = {"jet": History(regular)}
    observations = [
        (i, f.start // DAY, bias + (offset if i == "first" else 0))
        for i, h in (aliases | anchors).items()
        for f in h.flights
    ]
    return {
        "aliases": aliases,
        "anchors": anchors,
        "established": {"first": "jet", "last": "jet"},
        "accepted": {"first": "jet", "last": "jet"},
        "eligible": {"middle"},
        "forbidden": {},
        "profiles": dict.fromkeys(aliases.keys() | anchors.keys(), PROFILE),
        "altitudes": Altitudes(
            pl.DataFrame(
                observations, schema=["icao", "day", "offset_ft"], orient="row"
            )
        ),
    }


def test_trip_requires_two_established_periods_and_an_unoccupied_interval():
    args = bracketed_scenario()
    evidence, witness = bracketed_trips(**args)["middle"]
    assert evidence.real == "jet" and witness == "first"
    args["forbidden"] = {"middle": "jet"}
    assert not bracketed_trips(**args)
    args["forbidden"] = {}
    del args["established"]["last"]
    assert not bracketed_trips(**args)
    for issue in ({"extra": 31}, {"bias": 5}, {"offset": 90}, {"single_route": True}):
        assert not bracketed_trips(**bracketed_scenario(**issue))


def test_requires_two_confirming_sequences_and_whole_trip():
    args = scenario()
    assert sequence_trips(**args) == {"out": "jet", "back": "jet"}
    args["forbidden"] = {"out": "jet"}
    assert not sequence_trips(**args)
    args["forbidden"] = {}
    args["sequences"].remove("peer111")
    assert not sequence_trips(**args)


def outbound_scenario():
    args = scenario()
    regular = args["anchors"]["jet"].flights
    # After 100 ordinary legs the aircraft returns home from a new
    # airport. The candidate supplies an outbound journey via a third stop.
    args["anchors"]["jet"] = History(
        [f._replace(ladd=True) for f in regular] + [leg("jet", 171, "Y", "H")]
    )
    args["aliases"] = {
        i: History([f._replace(start=f.start + 80 * DAY, end=f.end + 80 * DAY)])
        for i in args["accepted"]
        for f in args["aliases"][i].flights
    }
    args["aliases"]["out"] = History(
        [leg("out", 100.6, "H", "Z", 140), leg("out", 100.75, "Z", "Y", 141)]
    )
    args["eligible"] = {"out"}
    return args


def test_outbound_trip_requires_the_only_matching_gap_and_a_direct_return():
    args = outbound_scenario()
    assert not sequence_trips(**args)
    args["leaders"] = {"out": "jet"}
    assert sequence_trips(**args) == {"out": "jet"}
    for changes in [
        {"leaders": {"out": "other"}},
        {"profiles": {}},
        {"forbidden": {"out": "jet"}},
        {"sequences": args["sequences"] - {"peer102"}},
    ]:
        assert not sequence_trips(**(args | changes))
    args["aliases"]["other"] = History([leg("other", 132, "H", "X", 500)])
    assert not sequence_trips(**args)
    del args["aliases"]["other"]
    regular = args["anchors"]["jet"].flights
    for last in (leg("jet", 171, "Y", "Z"), leg("jet", 192, "Y", "H")):
        args["anchors"]["jet"] = History(regular[:-1] + [last])
        assert not sequence_trips(**args)
    args["anchors"]["jet"] = History(regular + [leg("jet", 178, "H", "Y")])
    assert not sequence_trips(**args)


def test_outbound_trip_needs_independent_equipment_and_a_clear_model_margin():
    args = outbound_scenario()
    solver = IdentitySolver(pl.DataFrame())
    solver.index.aliases.update(args["aliases"])
    solver.anchor_histories.update(args["anchors"])
    e = compare(args["aliases"]["out"], args["anchors"]["jet"])
    assert e and e.breaks and e.away_switch_airports
    result = Assessment(e, 4, 5, 1)

    def solve(assessment):
        decisions = {i: Decision("jet", "sequence") for i in args["accepted"]}
        decisions["out"] = Decision("other", "ambiguous")
        solver._use_sequence_trips(
            decisions, Policy(), args["profiles"], {}, {"out": assessment}
        )
        return decisions["out"]

    assert solve(result).reason == "sequence_trip"
    assert not solve(result._replace(signature=0)).accepted
    assert not solve(result._replace(margin=2)).accepted
    assert not solve(result._replace(score=1)).accepted


def test_two_known_stops_can_support_a_trip_without_equipment():
    args = scenario()
    args["profiles"] = {}
    args["aliases"]["mid"] = History([leg("mid", 110.4, "X", "Z", 200)])
    args["aliases"]["more"] = History([leg("more", 110.6, "Z", "Y", 205)])
    args["aliases"]["back"] = History([leg("back", 110.8, "Y", "H", 210)])
    args["eligible"].update(("mid", "more"))
    assert not sequence_trips(**args)
    prior = [leg("jet", k, *("HY" if k % 2 else "YH")) for k in range(121, 125)]
    args["anchors"]["jet"] = History(args["anchors"]["jet"].flights + prior)
    assert sequence_trips(**args) == dict.fromkeys(
        ("out", "mid", "more", "back"), "jet"
    )
    # Never piece together a convenient subset around an extra flight.
    args["aliases"]["extra"] = History([leg("extra", 110.4, "H", "Y", 300)])
    assert not sequence_trips(**args)


@pytest.mark.parametrize(
    "change", ["same_number", "wrong_category", "overlap", "slow", "missing"]
)
def test_rejects_unrelated_or_unobserved_returns(change):
    args = scenario()
    leg1 = args["aliases"]["back"].flights[0]
    if change == "same_number":
        leg1 = leg1._replace(callsign="ABC140")
    elif change == "wrong_category":
        leg1 = leg1._replace(category="A2")
    elif change == "overlap":
        leg1 = leg1._replace(start=int(110.3 * DAY))
    elif change == "slow":
        leg1 = leg1._replace(end=leg1.end + 3 * HOUR)
    else:
        leg1 = leg1._replace(first_lat=None)
    args["aliases"]["back"] = History([leg1])
    assert not sequence_trips(**args)


def test_conflicts_and_weak_equipment_block_the_entire_proposal():
    args = scenario()
    del args["profiles"]["out"]
    assert not sequence_trips(**args)
    args["profiles"]["out"] = PROFILE
    args["eligible"].remove("back")
    assert not sequence_trips(**args)
    args["eligible"].add("back")
    args["aliases"]["rival"] = History([leg("rival", 118, "X", "H", 201)])
    args["accepted"]["rival"] = "another"
    assert not sequence_trips(**args)


def test_one_missing_connection_needs_both_high_reports():
    args = scenario(truncated=True)
    assert not sequence_trips(**args)
    first, last = [args["aliases"][code].flights[0] for code in ("out", "back")]
    args["heights"][first[:3]] = (None, 20000)
    args["heights"][last[:3]] = (2500, None)
    assert not sequence_trips(**args)
    args["heights"][last[:3]] = (14000, None)
    assert len(sequence_trips(**args)) == 2


def test_time_keys_and_ambiguous_altitudes():
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    df = pl.DataFrame(
        {
            "icao": ["air", "air"],
            "takeoff_time": [epoch] * 2,
            "landing_time": [epoch + timedelta(hours=1)] * 2,
            "first_baro_altitude_ft": [12300, 12500],
            "last_baro_altitude_ft": [22000, 22000],
        }
    )
    assert not boundary_heights(df.drop("first_baro_altitude_ft"))
    key = "air", 0, HOUR
    assert boundary_heights(df.head(1))[key] == (12300, 22000)
    assert boundary_heights(df)[key] == (None, None)


def test_final_stage_does_not_override_an_unverified_competing_history():
    args = scenario()
    solver = IdentitySolver(pl.DataFrame())
    solver.index.aliases.update(args["aliases"])
    solver.anchor_histories.update(args["anchors"])
    decisions = {i: Decision("jet", "sequence") for i in args["accepted"]}
    decisions["out"] = Decision()
    decisions["back"] = Decision("other", "uncertain_history")
    solver._use_sequence_trips(decisions, Policy(), args["profiles"], {})
    assert not decisions["out"].accepted
    decisions["back"] = Decision()
    solver._use_sequence_trips(decisions, Policy(), args["profiles"], {})
    assert decisions["out"].reason == decisions["back"].reason == "sequence_trip"
    assert decisions["out"].matches == 2


def test_stress_test_separates_rival_trips_from_the_ground_truth(monkeypatch):
    def jet(name, away):
        return History(
            [
                leg(name, day, *("H" + away if day % 2 else away + "H"))
                for day in range(1, 501)
            ]
        )

    anchor = jet("a", "X")
    rival = jet("b", "Y")

    def accept_everything(anchors, aliases, accepted, known, eligible, *args):
        assert set(accepted) == known
        assert known.isdisjoint(eligible)
        assert set(aliases) == known | eligible
        hidden = [
            f
            for h in aliases.values()
            for f in h.flights
            if "X" in (f.origin, f.destination)
        ]
        assert len(anchors["a"].flights) + len(hidden) == len(anchor.flights)
        assert all("Y" not in aliases[i].airports for i in known)
        return dict.fromkeys(eligible, "a")

    monkeypatch.setattr(validate_excursions, "sequence_trips", accept_everything)
    counts = validate_excursions.trial(anchor, rival, 0, Random(42))
    assert counts["correct"] == counts["own_aliases"] > 0
    assert counts["wrong"] == counts["rival_aliases"] > 0
    assert counts["correct"] + counts["wrong"] == counts["accepted"]
