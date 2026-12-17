"""Exact path-cover optimization and necessary reachability tests.

All observations of a resolved address and its anchor must belong to one
chronological path. An isolated flight of either address matters even when
it has no candidate edge.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from itertools import pairwise
from numbers import Integral

import networkx as nx
from ortools.sat.python import cp_model

from flights.flight_type import Flight, FlightIndex
from pia.graph import FlightLinkCandidate


def _chronological_edges(
    index: FlightIndex, edges: list[FlightLinkCandidate]
) -> list[FlightLinkCandidate]:
    """Keep the highest score per directed pair of nonoverlapping flights."""
    best = {}
    for edge in edges:
        if not isinstance(edge.score, Integral):
            raise TypeError("Candidate scores must be integers")
        a = index.get_flight_by_id(edge.previous_flight_id)
        b = index.get_flight_by_id(edge.next_flight_id)
        if (
            a.takeoff_time <= a.landing_time <= b.takeoff_time <= b.landing_time
            and a.takeoff_time < b.takeoff_time
        ):
            pair = edge.previous_flight_id, edge.next_flight_id
            if pair not in best or best[pair].score < edge.score:
                best[pair] = edge
    return list(best.values())


def _anchor_domains(
    histories: dict[str, dict[str, Flight]],
    edges: list[FlightLinkCandidate],
    inferred: set[str],
    known: Mapping[str, str],
    forbidden: Mapping[str, str],
) -> dict[str, list[str]]:
    """Find possible anchors for each inferred ICAO without enumerating paths."""
    flights = {
        node: flight
        for history in histories.values()
        for node, flight in history.items()
    }
    groups = nx.utils.UnionFind(inferred)
    anchors = defaultdict(list)
    next_nodes = defaultdict(set)
    contacts = defaultdict(set)
    for key, history in histories.items():
        if key not in inferred:
            anchors[known.get(key, key)].extend(history)
    for edge in edges:
        u, v = edge.previous_flight_id, edge.next_flight_id
        next_nodes[u].add(v)
        a, b = flights[u].icao, flights[v].icao
        if a in inferred and b in inferred:
            groups.union(a, b)
        elif (a in inferred) != (b in inferred):
            if b in inferred:
                a, b = b, a
            contacts[a].add(known.get(b, b))

    def reachable(u: str, v: str) -> bool:
        # No unrelated anchor can be used as a stepping stone between
        # consecutive observations of this identity.
        if v in next_nodes[u]:
            return True
        pending = [u]
        seen = {u}
        limit = flights[v].takeoff_time
        while pending:
            for w in next_nodes[pending.pop()]:
                if w == v:
                    return True
                if (
                    w not in seen
                    and flights[w].icao in inferred
                    and flights[w].takeoff_time < limit
                    and flights[w].landing_time <= limit
                ):
                    pending.append(w)
                    seen.add(w)
        return False

    # A path may reach an anchor through several other PIA addresses.
    # Permit every anchor touching that PIA component, then check each
    # consecutive pair in the merged timeline for a connecting path.
    domains = defaultdict(list)
    for group in groups.to_sets():
        targets = set().union(*(contacts[i] for i in group))
        for i in group:
            for r in sorted(targets):
                if forbidden.get(i) == r:
                    continue
                order = sorted(
                    [*anchors[r], *histories[i]], key=lambda n: flights[n].takeoff_time
                )
                if all(reachable(u, v) for u, v in pairwise(order)):
                    domains[i].append(r)
    return domains


def prepare_cover(
    index: FlightIndex,
    edges: list[FlightLinkCandidate],
    known: Mapping[str, str],
    forbidden: Mapping[str, str],
) -> tuple[list[FlightLinkCandidate], dict[str, list[str]]]:
    """Prune impossible switches before calculating independent components."""
    edges = _chronological_edges(index, edges)
    inferred = {
        i for i, g in index.flights_by_icao.items() if g[0].pia and i not in known
    }
    lookup = index.get_flight_by_id
    linked = set()
    for edge in edges:
        a, b = lookup(edge.previous_flight_id).icao, lookup(edge.next_flight_id).icao
        if a != b:
            linked.update([a, b])
    linked.update(known.keys() & index.flights_by_icao.keys())
    linked.update(set(known.values()) & index.flights_by_icao.keys())
    histories = {i: _history(index, i) for i in linked}
    subset = [e for e in edges if lookup(e.previous_flight_id).icao in linked]
    domains = _anchor_domains(histories, subset, inferred & linked, known, forbidden)

    def feasible(edge: FlightLinkCandidate) -> bool:
        a, b = lookup(edge.previous_flight_id).icao, lookup(edge.next_flight_id).icao
        if a == b or (a in inferred and b in inferred):
            return True
        if b in inferred:
            a, b = b, a
        if a in inferred:
            return known.get(b, b) in domains[a]
        return known.get(a, a) == known.get(b, b)

    return [e for e in edges if feasible(e)], domains


def _history(index: FlightIndex, icao: str) -> dict[str, Flight]:
    history = index.flights_by_icao[icao]
    ids = {}
    for flight in history:
        if flight.pia != history[0].pia:
            raise ValueError(f"Inconsistent PIA flags for {icao}")
        node = flight.flight_id
        if node in ids and vars(ids[node]) != vars(flight):
            raise ValueError(f"Colliding flight ID {node}")
        ids[node] = flight
    return ids


def solve_component(
    index: FlightIndex,
    edges: list[FlightLinkCandidate],
    known: Mapping[str, str],
    forbidden: Mapping[str, str],
    *,
    score_only: bool,
    domains: Mapping[str, list[str]],
) -> list[FlightLinkCandidate]:
    if not edges:
        return []
    lookup = index.get_flight_by_id
    icaos = {
        lookup(node).icao
        for e in edges
        for node in (e.previous_flight_id, e.next_flight_id)
    }
    anchors = {known.get(i, i) for i in icaos}
    icaos.update(anchors & index.flights_by_icao.keys())
    icaos.update(
        i for i, r in known.items() if r in anchors and i in index.flights_by_icao
    )
    histories = {}
    pia = set()
    for icao in sorted(icaos):
        history = index.flights_by_icao[icao]
        if history[0].pia:
            pia.add(icao)
        histories[icao] = _history(index, icao)
    inferred = pia - known.keys()
    real = sorted({known.get(i, i) for i in icaos - inferred})
    labels = {r: i for i, r in enumerate(real, 1)}
    # An uncontested internal continuation can be added to any cover
    # without displacing a switch. Contract it by omitting its start flag.
    # Score-only alternatives still need the option to drop negative edges.
    in_degree = Counter(e.next_flight_id for e in edges)
    out_degree = Counter(e.previous_flight_id for e in edges)
    fixed = {
        e
        for e in edges
        if (not score_only or e.score >= 0)
        and in_degree[e.next_flight_id] == out_degree[e.previous_flight_id] == 1
        and lookup(e.previous_flight_id).icao == lookup(e.next_flight_id).icao
    }
    if len(fixed) == len(edges):
        return edges
    has_fixed_parent = {e.next_flight_id for e in fixed}
    model = cp_model.CpModel()
    incoming, outgoing = defaultdict(list), defaultdict(list)
    variables = {}
    for edge in sorted(edges, key=lambda e: (e.previous_flight_id, e.next_flight_id)):
        if edge in fixed:
            continue
        x = model.new_bool_var("")
        variables[edge] = x
        incoming[edge.next_flight_id].append(x)
        outgoing[edge.previous_flight_id].append(x)

    # With strictly increasing time and degree <= 1, each path has exactly
    # one start. Every member of a resolved identity must have the same
    # start. An extra disconnected flight would require a second start.
    n = sum(map(len, histories.values()))
    roots = {}
    active = {}
    for r in real:
        root = model.new_int_var(0, n, "")
        roots[r] = root
        active[r] = model.new_bool_var("")
        model.add(root == 0).only_enforce_if(~active[r])
        model.add(root > 0).only_enforce_if(active[r])
    identity = {}
    resolved = {}
    rank = 0
    for icao, history in histories.items():
        if icao in inferred:
            label = model.new_int_var(0, len(real), "")
            assigned = model.new_bool_var("")
            resolved[icao] = assigned
            model.add(label == 0).only_enforce_if(~assigned)
            model.add(label != 0).only_enforce_if(assigned)
            if forbidden.get(icao) in labels:
                model.add(label != labels[forbidden[icao]])
            root = model.new_int_var(0, n, "")
            # A dense label lookup can expand into a Boolean per
            # (alias, real) pair. Encode only reachable assignments.
            matches = []
            for r in domains.get(icao, ()):
                if r not in labels:
                    continue
                match = model.new_bool_var("")
                matches.append(match)
                model.add(label == labels[r]).only_enforce_if(match)
                model.add(root == roots[r]).only_enforce_if(match)
                model.add_implication(match, active[r])
            model.add(sum(matches) == assigned)
            model.add(root > 0).only_enforce_if(assigned)
        else:
            r = known.get(icao, icao)
            label = labels[r]
            root, assigned = roots[r], active[r]
        identity[icao] = label
        for node, flight in history.items():
            if len(outgoing[node]) > 1:
                model.add_at_most_one(outgoing[node])
            if node in has_fixed_parent:
                continue
            rank += 1
            has_previous = model.new_bool_var("")
            model.add(sum(incoming[node]) == has_previous)
            model.add(root == rank).only_enforce_if([assigned, ~has_previous])
            if flight.landing_time < flight.takeoff_time:
                model.add(assigned == 0)
    for edge, x in variables.items():
        u, v = lookup(edge.previous_flight_id).icao, lookup(edge.next_flight_id).icao
        if u == v:
            continue
        model.add(identity[u] == identity[v]).only_enforce_if(x)
        for i in (u, v):
            if i not in inferred:
                model.add_implication(x, active[known.get(i, i)])

    score = sum(int(e.score) * x for e, x in variables.items())
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    # Separate integer objectives avoid overflow from big-M multipliers on
    # large graphs. Confidence checks always use raw edge scores throughout.
    objectives = []
    if not score_only:
        if resolved:
            objectives.append(sum(len(histories[i]) * x for i, x in resolved.items()))
        objectives.append(sum(variables.values()))
    for objective in [*objectives, score]:
        model.maximize(objective)
        status = solver.solve(model)
        if status != cp_model.OPTIMAL:
            raise RuntimeError(
                f"Path cover was not optimized: {solver.status_name(status)}"
            )
        model.add(objective == solver.value(objective))
    return [edge for edge in edges if edge in fixed or solver.value(variables[edge])]
