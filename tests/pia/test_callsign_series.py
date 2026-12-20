from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from pia.anchors import Witnesses
from pia.callsign_series import callsign_series
from pia.equipment import Profile
from pia.history import HistoryIndex, histories, prepare_history
from pia.solver import IdentitySolver, Policy

REAL = "a00001"
PROFILES = dict.fromkeys(
    ("p0", "p1", "p2", "p3"), Profile(1, 2, 1, True, True, 400, 37000)
)


def build(*, numbers=3, conflict=None, direct=True):
    records = []
    for k, code in enumerate((REAL, *PROFILES)):
        for step, (a, b) in enumerate(pairwise("HAHBHCHDHEHFH")):
            day = (k - (1 if k == 3 and conflict == "overlap" else 0)) * 16 + step
            start = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None) + timedelta(
                days=day
            )
            call = f"ABC{step % numbers + 1}"
            if code == REAL and numbers > 1:
                call = call if conflict == "ordinary" else "N1"
            if code == "p0" and conflict == "sparse" and step >= 6:
                call = "ABC1"
            if code == "p2" and conflict == "away":
                a, b = "X", "Y"
            records.append(
                {
                    "icao": code,
                    "takeoff_time": start,
                    "landing_time": start + timedelta(hours=1),
                    "takeoff_airport_ident": a,
                    "landing_airport_ident": b,
                    "callsign": call,
                    "category": "A2",
                }
            )
    if conflict == "broadcast":
        records.append(dict(records[-1], icao="other"))
    if numbers == 1 and conflict != "reassigned":
        records.append(
            dict(
                records[0],
                takeoff_time=records[-1]["takeoff_time"] + timedelta(days=1),
                landing_time=records[-1]["landing_time"] + timedelta(days=1),
            )
        )
    frame = pl.DataFrame(records)
    obs = pl.DataFrame(
        {"pia_icao": ["p1"], "registration": ["N1"], "via_route": [not direct]}
    )
    solver = IdentitySolver(
        frame.filter(pl.col("icao") != REAL), registration_observations=obs
    )
    solver.add_batch(frame.filter(pl.col("icao") == REAL))
    return solver


def solve(solver, *, forbidden=None, profiles=PROFILES, **kwargs):
    return solver.resolve(
        Policy(minimum_score=1000, **kwargs), profiles, forbidden_mapping=forbidden
    ).filter("accepted")


def synchronized(*, delay=0, separation=100, conflict=False, adjacent=True, lower=True):
    flights, cruise, intermediate, plans = [], [], [], []

    def leg(code, day, a, b, call):
        start = day * 86_400_000
        flights.append((code, start, start + 3600000, a, b, call, "A2"))

    for k in range(2):
        reg = f"N{k + 1}"
        real, hidden, registered = n_number_to_icao(reg), f"p{k}", f"p{2 + k}"
        plans.append((registered, reg))
        offset = separation * k
        for t in range(8):
            leg(real, 10 * t + k, *("AH" if t % 2 else "HA"), reg)
            if t < 7 or not k:
                cruise.append((real, 10 * t + k, offset))
            else:
                intermediate.append((real, 10 * t + k, offset))
        leg(real, 230 + k, "H", "B", reg)
        start = 90 + k * (delay + 1)
        for t, (a, b) in enumerate(pairwise("HAH")):
            leg(hidden, start + t * 120, a, b, f"ABC{20 + k}")
        # Consecutive numbers are issued in the opposite order the next time.
        for d in range(3):
            number = 51 - k if adjacent else 51 - 3 * k
            leg(registered, 400 + d + k, "Z", "Z", f"ABC{number}")
        if not k:
            cruise.extend([(hidden, start, 5), (hidden, start + 120, -3)])
        else:
            intermediate.append((hidden, start, 2 if conflict else offset + 4))

    def offsets(rows):
        return pl.DataFrame(rows, schema=["icao", "day", "offset_ft"], orient="row")

    columns = [
        "icao",
        "takeoff_time",
        "landing_time",
        "takeoff_airport_ident",
        "landing_airport_ident",
        "callsign",
        "category",
    ]
    frame = pl.DataFrame(flights, schema=columns, orient="row").with_columns(
        pl.col("takeoff_time", "landing_time").cast(pl.Datetime("ms"))
    )
    ordinary = pl.col("icao").str.starts_with("a")
    solver = IdentitySolver(
        frame.filter(~ordinary),
        registration_observations=pl.DataFrame(
            plans, schema=["pia_icao", "registration"], orient="row"
        ),
        altitude_observations=offsets(cruise),
        lower_altitude_observations=offsets(intermediate) if lower else None,
    )
    solver.add_batch(frame.filter(ordinary))
    return solver


def test_synchronous_changes_need_separated_measurements_in_matching_bands():
    profiles = PROFILES | {n_number_to_icao(f"N{k}"): PROFILES["p0"] for k in (1, 2)}

    def resolved(*, forbidden=None, **params):
        result = solve(synchronized(**params), profiles=profiles, forbidden=forbidden)
        return dict(result.select("pia_icao", "predicted_icao").rows())

    direct = {"p2": REAL, "p3": n_number_to_icao("N2")}
    assert resolved() == direct | {"p0": REAL, "p1": direct["p3"]}
    assert resolved(forbidden={"p1": direct["p3"]}) == direct
    assert resolved(lower=False) == direct
    assert resolved(conflict=True) == direct
    assert resolved(separation=35) == direct
    assert resolved(delay=5) == direct
    assert resolved(adjacent=False) == direct


def paired_solver(*, home_only=False, other_user=False, sparse=False):
    # Two successive aliases take turns with the same ordinary address.
    # The first also has an explicit registration.
    records = []
    for alias in ("p0", "p1"):
        for k, away in enumerate("ABC"):
            if home_only and alias == "p1":
                legs = [
                    (REAL, "H", away),
                    (REAL, away, "H"),
                    (alias, "H", away),
                    (alias, away, "H"),
                ]
            else:
                legs = [(REAL, "H", away), (alias, away, "H")]
            for code, origin, arrival in legs:
                call = "N1" if code == REAL else "ABC42"
                if sparse and code == "p1" and k == 2:
                    call = ""
                start = datetime(2025, 1, 1, tzinfo=UTC).replace(
                    tzinfo=None
                ) + timedelta(hours=18 * len(records))
                records.append(
                    {
                        "icao": code,
                        "takeoff_time": start,
                        "landing_time": start + timedelta(hours=1),
                        "takeoff_airport_ident": origin,
                        "landing_airport_ident": arrival,
                        "callsign": call,
                        "category": "A2",
                    }
                )
    records.append(
        dict(
            records[-1],
            icao=REAL,
            callsign="N1",
            takeoff_time=start + timedelta(hours=18),
            landing_time=start + timedelta(hours=19),
            takeoff_airport_ident="H",
            landing_airport_ident="C",
        )
    )
    frame = pl.DataFrame(records)
    extra = (
        pl.DataFrame({"pia_icao": ["unseen"], "callsign": ["ABC42"]})
        if other_user
        else None
    )
    solver = IdentitySolver(
        frame.filter(pl.col("icao") != REAL),
        registration_observations=pl.DataFrame(
            {"pia_icao": ["p0"], "registration": ["N1"]}
        ),
        callsign_observations=extra,
    )
    solver.add_batch(frame.filter(pl.col("icao") == REAL))
    return solver


def test_paired_calls_need_independent_bracketed_trips_and_off_base_contact():
    profiles = PROFILES | {REAL: PROFILES["p0"]}
    result = solve(paired_solver(), profiles=profiles)
    assert (
        result.filter(pl.col("pia_icao") == "p1")["reason"].item() == "callsign_series"
    )
    assert solve(paired_solver(), profiles=profiles, forbidden={"p1": REAL}).height == 1
    assert solve(paired_solver()).height == 1
    for condition in ("home_only", "other_user", "sparse"):
        assert solve(paired_solver(**{condition: True}), profiles=profiles).height == 1


def test_one_number_at_a_change_requires_a_separate_established_user():
    rows = []
    for address, route, numbers in (
        (REAL, "HAHBH", [101, 102, 103, 104]),
        ("p0", "HBH", [101, 105]),
        (REAL, "HA", [106]),
        ("p1", "AHBH", [201, 201, 202]),
        ("p2", "HHCH", [202, 203, 204]),
        (REAL, "HBH", [107, 108]),
    ):
        for (a, b), n in zip(pairwise(route), numbers, strict=True):
            t = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=len(rows))
            rows.append(
                {
                    "icao": address,
                    "takeoff_time": t,
                    "landing_time": t + timedelta(hours=1),
                    "takeoff_airport_ident": a,
                    "landing_airport_ident": b,
                    "first_lat": 41.0 if a == "H" else 43.0,
                    "last_lat": 41.0 if b == "H" else 43.0,
                    "first_lon": -70.0,
                    "last_lon": -70.0,
                    "category": "A1",
                    "callsign": f"ABC{n}",
                }
            )
    frame = pl.DataFrame(rows)
    index = HistoryIndex(frame.filter(pl.col("icao") != REAL))
    legs = prepare_history(frame.filter(pl.col("icao") == REAL))
    index.pairs(legs)
    root = next(iter(histories(legs)))
    profiles = dict.fromkeys(
        (REAL, "p1", "p2"), Profile(1, 2, 1, True, True, 180, 8000)
    )
    sources = Witnesses(returns={"p1": REAL})

    def check(forbidden=None):
        return callsign_series(
            index,
            {REAL: root},
            {},
            sources,
            {"p0": REAL, "p1": REAL},
            {"p2"},
            forbidden or {},
            profiles,
        )

    assert not check()
    sources.neighbors["p0"] = REAL
    assert check()[0]["p2"][1] == "p1"
    assert not check({"p2": REAL})
    index.ordinary_by_callsign["ABC202"].add("unrelated")
    assert not check()
    index.ordinary_by_callsign["ABC202"].clear()
    index.ordinary_by_callsign["ABC101"].add("unrelated")
    assert not check()
    index.ordinary_by_callsign["ABC101"].remove("unrelated")
    profiles["p2"] = replace(profiles["p2"], sda=1)
    assert not check()


def test_only_distinct_recurring_calls_exclusive_to_all_members_qualify():
    result = solve(build())
    assert set(result["pia_icao"]) == set(PROFILES)
    assert set(result["predicted_icao"]) == {REAL}
    additions = result.filter(pl.col("reason") == "callsign_series")
    assert additions.height == 3
    assert set(additions["supporting_alias"]) == {"p1"}
    assert additions["joint"].all()
    assert solve(build(numbers=2)).height == 1
    assert solve(build(direct=False)).height == 1
    assert solve(build(), use_registered_histories=False).height == 1
    assert solve(build(), use_history_anchors=False).height == 1
    assert solve(build(), profiles={}).height == 1
    assert solve(build(), forbidden={"p2": REAL}).height == 1


@pytest.mark.parametrize(
    "problem", ["broadcast", "ordinary", "overlap", "sparse", "away"]
)
def test_one_bad_member_prevents_extending_the_whole_group(problem):
    assert solve(build(conflict=problem))["pia_icao"].to_list() == ["p1"]


def test_single_number_needs_separate_history_and_registration_witnesses():
    solver = build(numbers=1)
    assert solve(solver).height == 1
    witnesses = Witnesses(registrations={"p1": REAL})

    def check(solver=solver):
        return callsign_series(
            solver.index,
            solver.anchor_histories,
            solver.evidence,
            witnesses,
            {"p1": REAL, "p2": REAL},
            {"p0", "p3"},
            {},
            PROFILES,
        )

    assert not check()
    witnesses.histories["p2"] = REAL
    assert set(check()[0]) == {"p0", "p3"}
    assert not check(build(numbers=1, conflict="reassigned"))
    # An equally viable alternative cannot be ignored even if it would
    # not win on score in isolation.
    other = "a00002"
    solver.index.ordinary_by_callsign["ABC1"].add(other)

    for alias in PROFILES:
        solver.evidence[alias].append(replace(solver.evidence[alias][0], real=other))
    assert not check()


def numbered_returns(*, problem=""):
    rows = []

    def trip(day, i, call, stop):
        for n, (origin, destination) in enumerate(pairwise(["H", stop, "H"])):
            start = (day * 24 + 3 * n) * 3_600_000
            rows.append(
                {
                    "icao": i,
                    "takeoff_time": start,
                    "landing_time": start + 3_600_000,
                    "takeoff_airport_ident": origin,
                    "landing_airport_ident": destination,
                    "first_lat": 40.0 if origin == "H" else 41.0,
                    "last_lat": 40.0 if destination == "H" else 41.0,
                    "first_lon": -72.0,
                    "last_lon": -72.0,
                    "category": "A1",
                    "callsign": call,
                    "ladd": i == REAL,
                }
            )

    for k in range(12):
        trip(2 * k, REAL, f"ABC{10 + k}", "A")
    trip(24, REAL, "ABC50" if problem != "route" else "ABC10", "X")
    trip(25, "p0", "ABC50", "B")
    trip(27, REAL, "ABC51", "C")
    trip(30, "p0", "ABC52", "D")
    trip(32, REAL, "ABC50" if problem != "previous" else "ABC51", "E")
    trip(35, "p1", "ABC53", "X")
    trip(55, "p1", "ABC54", "Y")
    if problem == "split":
        rows[-1]["callsign"] = "ABC53"
    trip(90, REAL, "N1" if problem != "tail" else "N2", "A")
    if problem == "occupied":
        trip(48, "p2", "DEF20", "J")
    frame = pl.DataFrame(rows)
    index = HistoryIndex(frame.filter(pl.col("icao") != REAL))
    legs = prepare_history(frame.filter(pl.col("icao") == REAL))
    index.pairs(legs)
    if problem == "reused":
        index.ordinary_by_callsign["ABC53"].add("other")
    if problem == "borrowed":
        index.by_callsign["ABC50"].add("other")
    profiles = PROFILES | {REAL: PROFILES["p0"]}
    if problem == "equipment":
        profiles.pop("p0")
    return callsign_series(
        index,
        {REAL: next(iter(histories(legs)))},
        {},
        Witnesses(histories={"p0": REAL} if problem != "witness" else {}),
        {"p0": REAL, "p2": REAL},
        {"p1"},
        {"p1": REAL} if problem == "forbidden" else {},
        profiles,
    )


def test_round_trips_with_changing_numbers_require_an_independent_witness():
    (group,) = numbered_returns()
    e, witness = group["p1"]
    assert (witness, e.real, e.matches) == ("p0", REAL, 2)
    for problem in (
        "route",
        "previous",
        "split",
        "tail",
        "occupied",
        "reused",
        "borrowed",
        "equipment",
        "witness",
        "forbidden",
    ):
        assert not numbered_returns(problem=problem), problem


def connected_solver(*, extra="", hour_step=11, interfere=False, registrations=2):
    records = []
    # The ordinary address lands at home immediately before the first
    # alias appears. Two later aliases have separate route matches.
    for code in (REAL, "p0", "p1", "p2", REAL):
        call = {REAL: "N1", "p2": "DEF12"}.get(code, "ABC42")
        route = "HGHJHKHLHMHNH" if code == REAL and records else "HAHBHCHDHEHFH"
        for a, b in pairwise(route):
            t = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None) + timedelta(
                hours=hour_step * len(records)
            )
            records.append(
                {
                    "icao": code,
                    "takeoff_time": t,
                    "landing_time": t + timedelta(hours=1),
                    "takeoff_airport_ident": a,
                    "landing_airport_ident": b,
                    "first_lat": 41.0 if a == "H" else 43.0,
                    "last_lat": 41.0 if b == "H" else 43.0,
                    "first_lon": -70.0,
                    "last_lon": -70.0,
                    "callsign": call,
                    "category": "A2",
                }
            )
    if interfere:
        t = records[24]["takeoff_time"] - timedelta(hours=4)
        records.append(
            dict(
                records[24],
                icao="p2",
                takeoff_time=t,
                landing_time=t + timedelta(hours=1),
            )
        )
    frame = pl.DataFrame(records)
    obs = pl.DataFrame(
        {
            "pia_icao": ["p1", "p2"],
            "registration": ["N1", "N1"],
            "via_route": [True, True],
        }
    )
    solver = IdentitySolver(
        frame.filter(pl.col("icao") != REAL),
        registration_observations=obs.head(registrations),
        callsign_observations=pl.DataFrame({"pia_icao": [extra], "callsign": ["ABC42"]})
        if extra
        else None,
    )
    solver.add_batch(frame.filter(pl.col("icao") == REAL))
    return solver


def test_connected_stops_need_two_witnesses_and_a_direct_transfer():
    def first(solver, **kwargs):
        return solve(solver, **kwargs).filter(pl.col("pia_icao") == "p0")

    hit = first(connected_solver())
    assert hit.select("reason", "supporting_alias").rows() == [
        ("callsign_series", "p1")
    ]
    assert first(connected_solver(), forbidden={"p0": REAL}).is_empty()
    assert first(connected_solver(registrations=1)).is_empty()
    assert first(connected_solver(extra="outside")).is_empty()
    assert first(connected_solver(hour_step=24)).is_empty()
    assert first(connected_solver(interfere=True)).is_empty()
    assert first(connected_solver(), profiles={}).is_empty()


def test_common_routes_cannot_identify_an_aircraft_at_its_base():
    solver = connected_solver()
    assert solver.index.route_users["A", "H"] == 1
    # A repeated round trip still counts as one user, even when many
    # other aircraft are excluded because their flights overlap.
    others = []
    for n in range(10):
        for k, (a, b) in enumerate(pairwise("HAHBHCHDHEHFH")):
            t = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None) + timedelta(
                hours=k
            )
            others.append(
                {
                    "icao": f"other{n}",
                    "takeoff_time": t,
                    "landing_time": t + timedelta(minutes=45),
                    "takeoff_airport_ident": a,
                    "landing_airport_ident": b,
                    "category": "A1",
                }
            )
    solver.add_batch(pl.DataFrame(others))
    assert solver.index.route_users["A", "H"] == 11
    assert not solve(solver).filter(pl.col("pia_icao") == "p0").height
