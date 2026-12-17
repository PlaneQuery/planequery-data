"""Exhaustive small-graph checks against an independent path-cover oracle."""

import random
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from itertools import combinations

import pytest

from flights.flight_type import Flight, FlightIndex
from pia.graph import FlightLinkCandidate
from pia.solver import resolve_links_with_margin, solve_links


def _components(nodes, pairs):
    adjacent = {node: set() for node in nodes}
    for left, right in pairs:
        adjacent[left].add(right)
        adjacent[right].add(left)
    component_by_node = {}
    for node in adjacent:
        if node in component_by_node:
            continue
        stack = [node]
        while stack:
            current = stack.pop()
            if current in component_by_node:
                continue
            component_by_node[current] = node
            stack.extend(adjacent[current] - component_by_node.keys())
    return component_by_node


def _objective_if_valid(flights, selected, forbidden=None, known=None):
    """Check physical paths and complete inferred histories without SAT labels."""
    known = known or {}
    by_id = {flight.flight_id: flight for flight in flights}
    incoming = set()
    outgoing = set()
    for edge in selected:
        previous = by_id[edge.previous_flight_id]
        following = by_id[edge.next_flight_id]
        if (
            edge.previous_flight_id in outgoing
            or edge.next_flight_id in incoming
            or previous.landing_time > following.takeoff_time
            or previous.takeoff_time >= following.takeoff_time
        ):
            return None
        outgoing.add(edge.previous_flight_id)
        incoming.add(edge.next_flight_id)

    paths = _components(
        by_id,
        ((edge.previous_flight_id, edge.next_flight_id) for edge in selected),
    )
    identities = _components(
        {flight.icao for flight in flights},
        (
            (by_id[edge.previous_flight_id].icao, by_id[edge.next_flight_id].icao)
            for edge in selected
        ),
    )
    real_by_identity = defaultdict(set)
    for flight in flights:
        if not flight.pia:
            real_by_identity[identities[flight.icao]].add(flight.icao)
        elif flight.icao in known:
            real_by_identity[identities[flight.icao]].add(known[flight.icao])
    if any(len(anchors) > 1 for anchors in real_by_identity.values()):
        return None

    resolved = {}
    for flight in flights:
        if flight.pia and real_by_identity[identities[flight.icao]]:
            real_icao = next(iter(real_by_identity[identities[flight.icao]]))
            if (forbidden or {}).get(flight.icao) == real_icao:
                return None
            resolved[flight.icao] = real_icao
    # A known label outside the selected switches needs no connecting edge.
    # Once its identity is used, all its observations must be on one path.
    active = set()
    for edge in selected:
        a, b = by_id[edge.previous_flight_id], by_id[edge.next_flight_id]
        if a.icao != b.icao:
            active.update(real_by_identity[identities[a.icao]])
    for real_icao in active:
        relevant = {
            paths[flight.flight_id]
            for flight in flights
            if flight.icao == real_icao or resolved.get(flight.icao) == real_icao
        }
        if len(relevant) != 1:
            return None
    return (
        sum(flight.icao in resolved and flight.icao not in known for flight in flights),
        len(selected),
        sum(edge.score for edge in selected),
    )


def _oracle_optima(flights, candidates, forbidden=None, known=None):
    best = (0, 0, 0)
    optima = []
    for mask in range(1 << len(candidates)):
        selected = [edge for bit, edge in enumerate(candidates) if mask & (1 << bit)]
        objective = _objective_if_valid(flights, selected, forbidden, known)
        if objective is not None and objective >= best:
            if objective > best:
                best = objective
                optima = []
            optima.append(selected)
    return best, optima


def _random_case(seed):
    rng = random.Random(seed)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    flights = []
    for index in range(rng.randint(3, 7)):
        icao = rng.choice(["real_a", "real_b", "pia_a", "pia_b", "pia_c"])
        flights.append(
            Flight(
                icao=icao,
                takeoff_time=start + timedelta(hours=2 * index),
                landing_time=start + timedelta(hours=2 * index + rng.choice([1, 1, 3])),
                takeoff_airport_ident="AAA",
                landing_airport_ident="AAA",
                pia=icao.startswith("pia"),
                ladd=icao.startswith("real"),
            )
        )
    possible = [
        (previous, following)
        for previous, following in combinations(flights, 2)
        if previous.landing_time <= following.takeoff_time
    ]
    rng.shuffle(possible)
    candidates = [
        FlightLinkCandidate(
            previous.flight_id,
            following.flight_id,
            rng.choice([-100, -1, 0, 1, 3, 100]),
        )
        for previous, following in possible[: rng.randint(0, min(8, len(possible)))]
    ]
    return flights, candidates


@pytest.mark.parametrize("seed", range(80))
def test_solver_matches_exhaustive_path_cover_oracle(seed):
    flights, candidates = _random_case(seed)
    forbidden = {"pia_a": "real_a"} if seed % 3 == 0 else None

    selected = solve_links(
        FlightIndex(flights), candidates, forbidden_mapping=forbidden
    )

    best, _ = _oracle_optima(flights, candidates, forbidden)
    assert _objective_if_valid(flights, selected, forbidden) == best, {
        "seed": seed,
        "candidates": candidates,
        "selected": selected,
    }


@pytest.mark.parametrize("seed", range(80))
def test_solver_with_fixed_identities_matches_oracle(seed):
    flights, candidates = _random_case(seed + 80)
    known = {"pia_a": "real_a", "pia_b": "real_a" if seed % 2 else "outside"}
    forbidden = {"pia_c": "real_b"} if seed % 3 else None
    selected = solve_links(
        FlightIndex(flights), candidates, forbidden, known_mapping=known
    )
    best, _ = _oracle_optima(flights, candidates, forbidden, known)
    assert _objective_if_valid(flights, selected, forbidden, known) == best


def _best_raw_score(flights, candidates, forbidden=None, known=None):
    values = (
        _objective_if_valid(flights, subset, forbidden, known)
        for count in range(len(candidates) + 1)
        for subset in combinations(candidates, count)
    )
    return max(value[-1] for value in values if value is not None)


@pytest.mark.parametrize("seed", range(80))
@pytest.mark.parametrize("seeded", [False, True])
def test_counterfactual_score_matches_exhaustive_search(seed, seeded):
    flights, candidates = _random_case(seed)
    known = {"pia_a": "real_a", "pia_b": "outside"} if seeded else {}
    selected, mapping, diagnostics = resolve_links_with_margin(
        FlightIndex(flights),
        candidates,
        True,
        minimum_score_margin=1,
        known_mapping=known,
    )
    best = _best_raw_score(flights, candidates, known=known)
    assert _objective_if_valid(flights, selected, known=known)[-1] == best
    expected = {f: known[f.icao] for f in flights if f.icao in known}
    for alias, real, margin in diagnostics.iter_rows():
        if alias in known:
            assert real == known[alias] and margin is None
            continue
        if real is None:
            assert margin is None
            continue
        assert margin == best - _best_raw_score(
            flights, candidates, {alias: real}, known
        )
        if margin > 0:
            expected.update({f: real for f in flights if f.icao == alias})
    assert mapping == expected
