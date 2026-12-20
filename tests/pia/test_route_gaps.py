from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.solver import IdentitySolver, Policy

ALIAS = "pia"
TARGET = n_number_to_icao("N101")
ORDINARY = [(1, "HC"), (2, "CH"), (3, "HB"), (4, "BH"), (25, "HB"), (26, "BH")]
HIDDEN = [(20, "HB"), (21, "BH"), (22, "HC")]


def flights(call, trips, *, identity=None, category="A1"):
    points = {"H": 0, "B": 3, "C": -3, "D": 6}
    legs = []
    for day, (origin, dest) in trips:
        start = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None) + timedelta(
            days=day
        )
        legs.append(
            Flight(
                n_number_to_icao(call) if call else ALIAS,
                start,
                start + timedelta(hours=1),
                origin,
                dest,
                callsign=call if identity is None else identity,
                category=category,
                first_lat=0,
                first_lon=points[origin],
                last_lat=0,
                last_lon=points[dest],
                pia=not call,
            )
        )
    return flights_to_flights_df(legs)


class Model:
    extended = True

    def __init__(self, score=2.0, days=3):
        self.signatures = SimpleNamespace(
            measurements=SimpleNamespace(days=lambda code: days),
            scores=lambda rows: np.full(len(rows), score),
        )

    def assess(self, *args, **kwargs):
        return {}


def example(*, hidden=HIDDEN, ordinary=ORDINARY, model=None, identity=None):
    solver = IdentitySolver(flights("", hidden), history_model=model or Model())
    solver.add_batch(flights("N101", ordinary, identity=identity))
    return solver


def assigned(solver, policy=None, **kwargs):
    frame = solver.resolve(policy, **kwargs).filter("accepted")
    return frame.select("predicted_icao", "reason", "matches", "switches").rows()


def test_one_missing_leg_uses_route_and_measurements():
    solver = example()
    assert TARGET in solver.profile_candidates()
    assert assigned(solver) == [(TARGET, "route_gap", 1, 2)]
    assert not assigned(solver, Policy(profile_weight=0))
    assert not assigned(solver, Policy(joint=False))
    assert not assigned(solver, Policy(minimum_model_score=3))
    assert not assigned(solver, forbidden_mapping={ALIAS: TARGET})
    assert not assigned(example(model=Model(days=2)))
    assert not assigned(example(model=Model(score=1.99)))
    assert not assigned(example(identity=""))
    assert not assigned(example(identity="N103"))


def change(
    call="ABC123",
    earlier="ABC456",
    gap=7,
    days=10,
    score=2,
    port="H",
    prior=3,
):
    # Two stable IDs under the same designator. The earlier aircraft
    # flies local circuits and the new address takes trips away from home.
    legs = [(i, "HB" if i % 2 == 0 else "BH") for i in range(12)]
    hidden = flights("", legs, identity=call)
    old = [(1 - prior - gap + i, "HH") for i in range(prior)]
    old[0] = (old[0][0], port + "H")
    solver = IdentitySolver(hidden, history_model=Model(score, days))
    solver.add_batch(flights("N101", old, identity=earlier))
    return solver


def test_stable_service_number_change():
    solver = change()
    assert TARGET in solver.profile_candidates()
    assert assigned(solver) == [(TARGET, "service_change", 1, 1)]
    assert assigned(solver, Policy(conservative=True)) == assigned(solver)
    assert not assigned(solver, forbidden_mapping={ALIAS: TARGET})
    assert not assigned(solver, Policy(minimum_model_score=2.5))
    assert not assigned(solver, Policy(joint=False))
    assert not assigned(solver, Policy(profile_weight=0))


@pytest.mark.parametrize(
    "options",
    [
        {"days": 9},
        {"score": 1.99},
        {"gap": 16},
        {"port": "C"},
        {"prior": 2},
        {"prior": 20},
        {"earlier": "DEF456"},
        {"earlier": ""},
        {"call": ""},
    ],
)
def test_service_alone_cannot_resolve_a_change(options):
    assert not assigned(change(**options))


def test_unidentified_rival_at_base_still_blocks_a_change():
    solver = change()
    old = [(i, "HH") for i in (-19, -18, -17)]
    solver.add_batch(flights("N102", old, identity=""))
    assert not assigned(solver)
    assert not assigned(solver, forbidden_mapping={ALIAS: n_number_to_icao("N102")})


@pytest.mark.parametrize("name", ["N102", ""])
def test_rival_vetoes_even_if_not_self_identified_or_forbidden(name):
    solver = example()
    solver.add_batch(flights("N102", ORDINARY, identity=name))
    assert not assigned(solver)
    assert not assigned(solver, forbidden_mapping={ALIAS: n_number_to_icao("N102")})


def test_one_route_can_veto_a_match_but_cannot_win():
    rival = [(1, "HB"), (2, "BH"), (25, "HB"), (26, "BH")]
    assert not assigned(example(ordinary=rival))
    solver = example()
    solver.add_batch(flights("N102", rival))
    assert not assigned(solver)


def test_weak_measurements_and_later_returns_can_only_veto():
    assert not assigned(example(model=Model(score=1.5)), Policy(minimum_model_score=1))
    solver = example()
    solver.add_batch(flights("N102", ORDINARY))
    solver.history_model.signatures.scores = lambda rows: np.array(
        [2.5 if e.real == TARGET else 1.5 for e in rows]
    )
    assert not assigned(solver)
    for day, expected in [(50, False), (70, True)]:
        rival = [*ORDINARY[:4], (day, "HB"), (day + 1, "BH")]
        assert not assigned(example(ordinary=rival))
        solver = example()
        solver.add_batch(flights("N102", rival))
        assert bool(assigned(solver)) is expected


def test_busy_routes_include_all_incompatible_ordinary_users():
    solver = example()
    for i in range(9):
        solver.add_batch(flights(f"N{200 + i}", HIDDEN))
    assert assigned(solver)
    solver.add_batch(flights("N299", HIDDEN))
    assert not assigned(solver)


def test_gap_requires_a_known_route_time_to_travel_and_a_real_handoff():
    # A different airport after the alias would need an unobserved C-D route.
    assert not assigned(example(ordinary=ORDINARY[:4] + [(25, "DH"), (26, "HB")]))
    assert not assigned(example(ordinary=ORDINARY[:4] + [(22.05, "HB"), (23, "BH")]))
    assert not assigned(example(ordinary=ORDINARY[:4] + [(45, "HB"), (46, "BH")]))
    assert not assigned(example(ordinary=ORDINARY[:4]))
    # Neither end connects. A plausible return route at each end is insufficient.
    assert not assigned(example(ordinary=ORDINARY[:3] + [(4, "HB"), *ORDINARY[4:]]))
