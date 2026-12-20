"""Generate chronological candidates and resolve observed aircraft histories."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import polars as pl

from flights.flight_type import Flight, FlightIndex
from pia.check_mappings import icao_mapping_from_flight_mapping, same_airport
from pia.equipment import Profile
from pia.graph import FlightLinkCandidate, create_graph_from_candidates
from pia.history import canonical_icao
from pia.solver import IdentitySolver, Policy

if TYPE_CHECKING:
    from pia.history_model import HistoryModel


def _keys(airport_id, ident):
    if airport_id is not None:
        yield airport_id
    if ident and ident.strip():
        yield ident.strip().upper()


def edge_score(a: Flight, b: Flight) -> int:
    """Favor close switches and penalize breaking an already continuous leg."""
    gap_hours = (b.takeoff_time - a.landing_time).total_seconds() / 3600
    score = round(750 / (1 + max(0.0, gap_hours) / 24))
    if same_airport(a, b):
        score += 1500
    if a.icao == b.icao:
        score += 500
    if a.callsign and a.callsign == b.callsign:
        score += 250
    return score


def build_candidates(flight_index: FlightIndex) -> list[FlightLinkCandidate]:
    """Index the smaller PIA side by both airport and time.

    Search both directions of every history gap, bounded by the adjacent
    observations on *both* ICAOs. A missing airport is never a match.
    """
    departures, arrivals = defaultdict(list), defaultdict(list)
    previous, following = {}, {}
    edges = {}

    def add(a, b):
        if (
            a.takeoff_time <= a.landing_time <= b.takeoff_time <= b.landing_time
            and a.takeoff_time < b.takeoff_time
        ):
            key = a.flight_id, b.flight_id
            edges[key] = FlightLinkCandidate(*key, edge_score(a, b))

    for flights in flight_index.flights_by_icao.values():
        for a, b in pairwise(flights):
            add(a, b)
            if a.pia:
                following[id(a)] = b.takeoff_time
            if b.pia:
                previous[id(b)] = a.landing_time

    for f in flight_index.get_pia_flights():
        for key in _keys(f.takeoff_airport_id, f.takeoff_airport_ident):
            departures[key].append(f)
        for key in _keys(f.landing_airport_id, f.landing_airport_ident):
            arrivals[key].append(f)
    for flights in arrivals.values():
        flights.sort(key=lambda f: f.landing_time)

    overlap = find_overlapping_icao_pairs(flight_index)

    def switch(a, b):
        if a.icao == b.icao or not same_airport(a, b):
            return
        if a.category not in (None, "", "A0") and b.category not in (
            None,
            "",
            "A0",
            a.category,
        ):
            return
        if tuple(sorted((a.icao, b.icao))) not in overlap:
            add(a, b)

    for flights in flight_index.flights_by_icao.values():
        for i, f in enumerate(flights):
            for key in _keys(f.landing_airport_id, f.landing_airport_ident):
                entries = departures.get(key, ())
                start = bisect_left(
                    entries, f.landing_time, key=lambda g: g.takeoff_time
                )
                for k in range(start, len(entries)):
                    g = entries[k]
                    if i + 1 < len(flights):
                        limit = flights[i + 1].takeoff_time
                        if g.takeoff_time >= limit:
                            break
                        if g.landing_time > limit:
                            continue
                    if id(g) not in previous or previous[id(g)] <= f.takeoff_time:
                        switch(f, g)
            if f.pia:
                continue
            for key in _keys(f.takeoff_airport_id, f.takeoff_airport_ident):
                entries = arrivals.get(key, ())
                stop = bisect_right(
                    entries, f.takeoff_time, key=lambda g: g.landing_time
                )
                for k in range(stop - 1, -1, -1):
                    g = entries[k]
                    if i:
                        limit = flights[i - 1].landing_time
                        if g.landing_time < limit:
                            break
                        if g.takeoff_time < limit:
                            continue
                    if id(g) not in following or f.landing_time <= following[id(g)]:
                        switch(g, f)
    return list(edges.values())


def find_overlapping_icao_pairs(flight_index: FlightIndex) -> set[tuple[str, str]]:
    """Look up simultaneous PIA observations without comparing real aircraft."""
    import heapq

    pairs = set()
    active, active_pia = {}, {}
    heap = []
    for f in sorted(
        (f for group in flight_index.flights_by_icao.values() for f in group),
        key=lambda f: f.takeoff_time,
    ):
        while heap and heap[0][0] <= f.takeoff_time:
            _, node = heapq.heappop(heap)
            active.pop(node, None)
            active_pia.pop(node, None)
        if f.takeoff_time >= f.landing_time:
            continue
        for other in (active if f.pia else active_pia).values():
            if f.icao != other:
                pairs.add(tuple(sorted((f.icao, other))))
        active[id(f)] = f.icao
        if f.pia:
            active_pia[id(f)] = f.icao
        heapq.heappush(heap, (f.landing_time, id(f)))
    return pairs


def candidate_mapping_path_exists(
    graph: nx.DiGraph,
    flight_index: FlightIndex,
    pia_icao: str,
    real_icao: str,
) -> bool:
    """Return whether any candidate path supports a PIA-to-real ICAO mapping."""
    pia_flight_ids = (
        flight.flight_id for flight in flight_index.flights_by_icao.get(pia_icao, ())
    )
    real_flight_ids = {
        flight.flight_id for flight in flight_index.flights_by_icao.get(real_icao, ())
    }
    if not real_flight_ids:
        return False

    undirected_graph = graph.to_undirected(as_view=True)
    visited = set()
    for pia_flight_id in pia_flight_ids:
        if pia_flight_id not in graph or pia_flight_id in visited:
            continue
        component = nx.node_connected_component(
            undirected_graph,
            pia_flight_id,
        )
        if not component.isdisjoint(real_flight_ids):
            return True
        visited.update(component)
    return False


def check_candidate_mapping_paths(
    candidates: list[FlightLinkCandidate],
    flight_index: FlightIndex,
    pia_to_real_icao: dict[str, str],
) -> dict[str, bool]:
    """Index weak flight components once for all requested pairs.

    Disconnected flights of one address do not establish a path between
    components. Only edges in the input can do that.
    """
    components = nx.utils.UnionFind()
    for edge in candidates:
        components.union(edge.previous_flight_id, edge.next_flight_id)
    by_address = {
        code: {
            components[f.flight_id] for f in flight_index.flights_by_icao.get(code, ())
        }
        for code in pia_to_real_icao.keys() | set(pia_to_real_icao.values())
    }
    return {
        pia_icao: not by_address[pia_icao].isdisjoint(by_address[real_icao])
        for pia_icao, real_icao in pia_to_real_icao.items()
    }


def get_flights_connected_to_icao(
    candidates: list[FlightLinkCandidate],
    flight_index: FlightIndex,
    icao: str,
) -> list[Flight]:
    """Return all flights in candidate components containing ``icao``."""
    normalized_icao = icao.casefold()
    target_flight_ids = {
        flight.flight_id
        for indexed_icao, flights in flight_index.flights_by_icao.items()
        if indexed_icao.casefold() == normalized_icao
        for flight in flights
    }
    if not target_flight_ids:
        return []

    graph = create_graph_from_candidates(candidates, flight_index)
    undirected_graph = graph.to_undirected(as_view=True)
    connected_flight_ids: set[str] = set()
    for flight_id in target_flight_ids:
        if flight_id in connected_flight_ids:
            continue
        connected_flight_ids.update(
            nx.node_connected_component(undirected_graph, flight_id)
        )

    return sorted(
        (
            flight_index.get_flight_by_id(flight_id)
            for flight_id in connected_flight_ids
        ),
        key=lambda flight: flight.takeoff_time,
    )


def _flight_frame(flights: list[Flight]) -> pl.DataFrame:
    """Project just the solver inputs, without deep-copying every Flight."""
    from flights.flight_type import FLIGHT_POLARS_SCHEMA

    omitted = {
        "owner",
        "registration",
        "military",
        "interesting",
        "aircraft_type",
        "aircraft_description",
        "first_geom_altitude_ft",
        "last_geom_altitude_ft",
        "first_message_time",
    }
    schema = {k: v for k, v in FLIGHT_POLARS_SCHEMA.items() if k not in omitted}
    return pl.DataFrame(
        {k: [getattr(f, k) for f in flights] for k in schema}, schema=schema
    )


def resolve_pia_mappings(
    flights: list[Flight],
    known_pia_mappings: dict[str, str] | None = None,
    *,
    callsign_observations: pl.DataFrame | None = None,
    registration_observations: pl.DataFrame | None = None,
    aircraft_register: pl.DataFrame | None = None,
    filing_links: pl.DataFrame | None = None,
    altitude_observations: pl.DataFrame | None = None,
    lower_altitude_observations: pl.DataFrame | None = None,
    handoff_traces: Path | None = None,
    history_model: "HistoryModel | None" = None,
    excluded_icaos: set[str] | None = None,
    profiles: dict[str, Profile] | None = None,
    policy: Policy | None = None,
) -> tuple[dict[Flight, str], pl.DataFrame, pl.DataFrame]:
    """Resolve all observations of an alias together without mutating the caller.

    The second frame includes rejected proposals and their reasons. Only the
    accepted rows contribute to the mapping and the third frame.
    Pass Policy(conservative=True) to withhold date-limited matches,
    unconfirmed single-day callsigns and decisions relying on either.
    """
    aliases = (
        {f.icao for f in flights if f.pia}
        | (excluded_icaos or set())
        | set(known_pia_mappings or {})
    )
    if callsign_observations is not None:
        aliases.update(callsign_observations["pia_icao"].drop_nulls())
    if registration_observations is not None:
        aliases.update(registration_observations["pia_icao"].drop_nulls())
    aliases = {canonical_icao(i) for i in aliases}
    codes = {i: canonical_icao(i) for i in {f.icao for f in flights}}
    observed = []
    by_icao = defaultdict(list)
    for flight in flights:
        code = codes[flight.icao]
        if code in aliases:
            observed.append(flight)
        else:
            by_icao[code].append(flight)
    solver = IdentitySolver(
        _flight_frame(observed),
        known_mapping=known_pia_mappings,
        callsign_observations=callsign_observations,
        registration_observations=registration_observations,
        aircraft_register=aircraft_register,
        filing_links=filing_links,
        altitude_observations=altitude_observations,
        lower_altitude_observations=lower_altitude_observations,
        handoff_traces=handoff_traces,
        history_model=history_model,
        excluded_icaos=excluded_icaos,
    )
    batch = []
    for history in by_icao.values():
        batch.extend(history)
        if len(batch) >= 250_000:
            solver.add_batch(_flight_frame(batch))
            batch.clear()
    if batch:
        solver.add_batch(_flight_frame(batch))
    diagnostics = solver.resolve(policy, profiles)
    accepted = diagnostics.filter(pl.col("accepted"))
    targets = dict(accepted.select("pia_icao", "predicted_icao").iter_rows())
    mapping = {f: targets[codes[f.icao]] for f in observed if codes[f.icao] in targets}
    counts = defaultdict(int)
    for f in observed:
        counts[codes[f.icao]] += 1
    stats = accepted.select(
        "pia_icao", "score", "switches", "matches", "reason"
    ).with_columns(
        pl.Series(
            "number_of_flights",
            [counts[i] for i in accepted["pia_icao"]],
            dtype=pl.Int64,
        )
    )
    return mapping, diagnostics, stats


def check_selected_candidates(
    flight_index: FlightIndex,
    mapping: dict[Flight, str],
) -> list[tuple[Flight, Flight]]:
    """Return conflicting flight pairs in the inferred aircraft histories."""
    identities = icao_mapping_from_flight_mapping(mapping)
    targets = set(identities.values())
    histories = defaultdict(dict)
    for icao, flights in flight_index.flights_by_icao.items():
        icao = canonical_icao(icao)
        real_icao = identities.get(icao, icao)
        if real_icao not in targets:
            continue
        for flight in flights:
            histories[real_icao][flight.flight_id] = flight
    overlaps = []
    for history in histories.values():
        active = []
        for flight in sorted(history.values(), key=lambda item: item.takeoff_time):
            active = [
                previous
                for previous in active
                if previous.landing_time > flight.takeoff_time
            ]
            if flight.landing_time <= flight.takeoff_time:
                continue
            overlaps.extend((previous, flight) for previous in active)
            active.append(flight)
    return overlaps


def filter_candidates(
    candidates: list[FlightLinkCandidate],
    flight_index: FlightIndex,
) -> list[FlightLinkCandidate]:
    """Legacy opt-in removal of real histories lacking a complete candidate path.

    This helper mutates the index. Normal resolution retains these histories
    so incomplete observations remain visible in coverage denominators.
    """
    while True:
        graph = create_graph_from_candidates(candidates, flight_index)
        removed = set()
        for flights in flight_index.flights_by_icao.values():
            if len(flights) < 2 or flights[0].pia:
                continue
            if not all(
                nx.has_path(graph, previous.flight_id, following.flight_id)
                for previous, following in pairwise(flights)
            ):
                removed.update(flight.flight_id for flight in flights)
        if not removed:
            return candidates
        flight_index.remove_flights(removed)
        candidates = [
            candidate
            for candidate in candidates
            if candidate.previous_flight_id not in removed
            and candidate.next_flight_id not in removed
        ]


def selected_graph_stats(graph: nx.DiGraph, flight_index: FlightIndex):
    # I should only get 1 path that contains real_flights[0] and real_flights[-1] maybe 0?
    for icao, flights in flight_index.flights_by_icao.items():
        if len(flights) < 2:
            continue
        first_flight = flights[0]
        last_flight = flights[-1]
        if first_flight.pia:
            continue
        paths = list(
            nx.all_simple_paths(
                graph, source=first_flight.flight_id, target=last_flight.flight_id
            )
        )
        assert len(paths) == 1, f"Expected 1 path for {icao}, but found {len(paths)}"


def create_mapping_stats(graph: nx.DiGraph, flight_index: FlightIndex, mapping: dict):
    pia_icao_mapping_stats = {}
    component_count = 0
    for nodes in nx.weakly_connected_components(graph):
        component_count += 1
        component = graph.subgraph(nodes)
        longest_path = nx.dag_longest_path(component)
        path_edges = [
            (u, v, component.edges[u, v]) for u, v in nx.utils.pairwise(longest_path)
        ]
        score = 0
        for u, v, edge_data in path_edges:
            score += edge_data["score"]
        number_of_flights = len(longest_path)
        # calculate score on this.
        pia_icaos = set()
        for node in longest_path:
            flight = flight_index.get_flight_by_id(node)
            if flight.icao in mapping:
                pia_icaos.add(flight.icao)
        for pia_icao in pia_icaos:
            pia_icao_mapping_stats[pia_icao] = {
                "score": score,
                "number_of_flights": number_of_flights,
            }
    print(f"Number of connected components in selected graph: {component_count}")
    return pia_icao_mapping_stats
