from dataclasses import replace
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from pia.equipment import Profile
from pia.solver import IdentitySolver, Policy
from pia.visits import repeated_visits

REAL = "a00001"
ALIASES = {"p0", "p1"}
PROFILES = dict.fromkeys(ALIASES | {REAL}, Profile(1, 2, 2, False, True, 325, 23000))


def build(*, short=False, same_stop=False, broken=False, conflict=False, earlier=None):
    rows = []
    latitudes = {"H": 38, "C": 38.05, "A": 60, "B": 29, "X": 40, "I": 49, "J": 50}

    def add(i, day, a, b):
        t = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=day)
        rows.append(
            {
                "icao": i,
                "takeoff_time": t,
                "landing_time": t + timedelta(hours=1),
                "takeoff_airport_ident": a,
                "landing_airport_ident": b,
                "first_lat": float(latitudes[a]),
                "last_lat": float(latitudes[b]),
                "first_lon": -70.0,
                "last_lon": -70.0,
                "category": "A1",
                "ladd": i == REAL,
                "callsign": {"p0": "ABC123", "p1": "ABC456", "p2": "ABC789"}.get(
                    i, "N1"
                ),
                "first_baro_altitude_ft": 0,
                "last_baro_altitude_ft": 0,
            }
        )

    if earlier:
        stop = "J" if earlier == "other_stop" else "I"
        add(REAL, -100, "H", "H")
        add("p2", -99, "H", stop)
        add("p2", -98, stop, "A")
        add(REAL, -92, "A", "A")
        add(REAL, -90, "A", "B" if earlier == "departed" else "A")
        add(REAL, -82, "A", "A")
        add("p2", -80, "A", stop)
        add("p2", -79, stop, "X")
        rows[-1]["last_baro_altitude_ft"] = 600 if earlier == "landed" else 20000
        add(REAL, -75, "H", "H")
        add("p2", -35, "H", "H")
        add("p2", -34, "H", "H")
        add(REAL, -15, "H", "H")

    for k, away in enumerate(("A", "A" if same_stop else "B")):
        day = 40 * k
        add(REAL, day, "C", "H")
        if earlier and k == 0:
            add("p0", day + 2, "C", "I")
            add("p0", day + 3, "I", away)
        else:
            add(f"p{k}", day + 2, "C", away)
        add(REAL, day + 4, away, away)
        if not short or k:
            add(REAL, day + 7, away, "X" if broken and not k else away)
        add(f"p{k}", day + 10, away, "H")
        add(REAL, day + 12, "H", "H")
    frame = pl.DataFrame(rows)
    solver = IdentitySolver(frame.filter(pl.col("icao") != REAL))
    ordinary = frame.filter(pl.col("icao") == REAL)
    solver.add_batch(ordinary)
    if conflict:
        solver.add_batch(ordinary.with_columns(icao=pl.lit("a00002")))
    return solver


def check(d, *, profiles=PROFILES, eligible=ALIASES, occupied=None, forbidden=None):
    return list(
        repeated_visits(
            d.index, d.visits, occupied or set(), eligible, forbidden or {}, profiles
        )
    )


def test_ferry_flights_require_two_separate_trips_with_one_explanation():
    solver = build()
    assert len(solver.visits) == 2
    assert REAL in solver.profile_candidates()
    visits = check(solver)
    assert len(visits) == 1
    assert {i: peer for i, (_, peer) in visits[0].items()} == {"p0": "p1", "p1": "p0"}
    # Disable standalone history wins to exercise the joint decision.
    policy = Policy(minimum_score=100)
    result = solver.resolve(policy, profiles=PROFILES)
    assert result["reason"].to_list() == ["repeated_visits"] * 2
    assert result["joint"].all()
    blocked = solver.resolve(policy, profiles=PROFILES, forbidden_mapping={"p0": REAL})
    assert not blocked["accepted"].any()
    assert not check(solver, eligible={"p0"})
    assert not check(solver, forbidden={"p0": REAL})
    assert not check(solver, occupied={REAL})
    assert not check(solver, profiles={})
    assert not check(solver, profiles=PROFILES | {"p1": replace(PROFILES[REAL], sda=3)})
    solver.index.ordinary_by_callsign["ABC123"].add("a00002")
    assert not check(solver)


@pytest.mark.parametrize("issue", ["short", "same_stop", "broken", "conflict"])
def test_bad_or_ambiguous_visit_rejects_both(issue):
    assert not check(build(**{issue: True}))


def test_another_trip_needs_both_the_stopover_and_the_remote_visit():
    profiles = PROFILES | {"p2": PROFILES[REAL]}
    policy = Policy(minimum_score=100)
    solver = build(earlier="truncated")
    assert len(solver.visits) == 2
    result = solver.resolve(policy, profiles=profiles)
    assert result["reason"].to_list() == ["repeated_visits"] * 3
    third = result.filter(pl.col("pia_icao") == "p2").row(0, named=True)
    assert third["supporting_alias"] == "p0"

    # A missing leg needs altitude evidence. A forbidden return cannot
    # invalidate the two independent visits.
    for forbidden in ({"p2": REAL}, {}):
        if not forbidden:
            solver.heights.clear()
        result = solver.resolve(policy, profiles=profiles, forbidden_mapping=forbidden)
        assert set(result.filter("accepted")["pia_icao"]) == ALIASES
    for issue in ("landed", "departed", "other_stop"):
        result = build(earlier=issue).resolve(policy, profiles=profiles)
        assert set(result.filter("accepted")["pia_icao"]) == ALIASES
