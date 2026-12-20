import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from math import log

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, FlightIndex, flights_to_flights_df
from pia.graph import FlightLinkCandidate, create_graph_from_candidates
from pia.history import (
    History,
    HistoryIndex,
    Leg,
    compare,
    distance_km,
    histories,
    prepare_history,
)
from pia.history_review import isolated_change
from pia.resolver import (
    build_candidates,
    candidate_mapping_path_exists,
    check_candidate_mapping_paths,
    get_flights_connected_to_icao,
    resolve_pia_mappings,
)
from pia.solver import IdentitySolver, Policy, resolve_links_with_margin, solve_links

START = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None)


def leg(icao, t, origin="A", destination="B", **options):
    return Flight(
        icao,
        START + timedelta(hours=t),
        START + timedelta(hours=t + 1),
        origin,
        destination,
        pia=icao.startswith("pia"),
        ladd=not icao.startswith("pia"),
        **options,
    )


def edge(a, b, score):
    return FlightLinkCandidate(a.flight_id, b.flight_id, score)


def test_conservative_filter_rejects_a_single_remote_contact_without_reranking():
    def cycle(code, start, count):
        return [
            leg(code, start + 8 * k, "ABC"[k % 3], "BCA"[k % 3]) for k in range(count)
        ]

    ordinary = cycle("a00001", 0, 30)
    alias = cycle("pia_a", 30 * 8 + 15 * 24, 9)
    solver = IdentitySolver(flights_to_flights_df(alias))
    solver.add_batch(flights_to_flights_df(ordinary))
    e = solver.evidence["pia_a"][0]
    assert isolated_change(e)
    assert not isolated_change(replace(e, relative_gap=0.9))
    assert not isolated_change(replace(e, switches=2, matches=2))
    assert not isolated_change(replace(e, shortest_hours=13 * 24))
    longer = replace(e, pia_flights=30, shared_routes=1, same_base=False)
    assert isolated_change(longer)
    assert not isolated_change(replace(longer, nearby=1))
    assert not isolated_change(replace(longer, same_base=True))
    assert not isolated_change(replace(longer, shared_routes=2))
    single = replace(e, pia_flights=1, relative_gap=0.1, fast=1, nearby=0)
    assert isolated_change(single)
    assert isolated_change(single, model_only=True)
    assert isolated_change(replace(single, matches=0, fast=0), model_only=True)
    assert not isolated_change(replace(single, switches=2, matches=2))
    assert not isolated_change(replace(single, nearby=1))
    fleet = replace(longer, shared_routes=100, shortest_hours=90, relative_gap=10)
    for model_only in (True, False):
        assert isolated_change(fleet, model_only=model_only)
        for change in (
            {"relative_gap": 9},
            {"nearby": 1},
            {"fast": 1},
            {"switches": 2},
        ):
            assert not isolated_change(replace(fleet, **change), model_only=model_only)
    remote = replace(longer, relative_gap=4, shared_routes=2, same_base=True)
    assert isolated_change(remote, model_only=True)
    for change in (
        {"relative_gap": 3.99},
        {"shared_routes": 3},
        {"fast": 1},
        {"nearby": 1},
        {"switches": 2},
        {"matches": 0},
    ):
        assert not isolated_change(replace(remote, **change), model_only=True)

    full = solver.resolve()
    assert full["accepted"].item()
    strict = solver.resolve(Policy(conservative=True))
    assert not strict["accepted"].item()
    assert strict["reason"].item() == "isolated_change"
    assert strict["predicted_icao"].equals(full["predicted_icao"])
    assert solver.resolve().equals(full)

    solver.evidence["pia_a"][0] = remote
    for reason, expected in (
        ("model_history", "isolated_change"),
        ("service_change", None),
        ("history", None),
    ):
        result = solver.conservative_selection(full.with_columns(reason=pl.lit(reason)))
        assert result["conservative_exclusion"].item() == expected


def test_distance_wraps_at_dateline_and_never_matches_unknown_coordinates():
    assert distance_km(0, 179.5, 0, -179.5) == pytest.approx(111)
    assert distance_km(0, -179.5, 0, 179.5) == pytest.approx(111)
    for value in (None, float("inf"), float("-inf"), float("nan")):
        for index in range(4):
            point = [0.0] * 4
            point[index] = value
            assert distance_km(*point) == float("inf")


def test_mixed_categories_cannot_be_identified_by_one_registration():
    registered = n_number_to_icao("N543")
    flights = [leg("pia", k, callsign="OPS11", category="A2") for k in (0, 24, 48)]
    plans = pl.DataFrame({"pia_icao": ["pia"], "registration": ["N543"]})

    def fit(extra):
        return IdentitySolver(
            flights_to_flights_df(flights + extra), registration_observations=plans
        )

    # An isolated bad day or repeated default codes do not establish reuse.
    for category, hours in [("A1", (3, 6)), ("A0", (3, 27)), ("", (3, 27))]:
        probe = fit([leg("pia", t, category=category) for t in hours])
        assert probe.resolve()["accepted"].item()

    solver = fit([leg("pia", t, category="A1") for t in (3, 27)])
    solver.add_batch(flights_to_flights_df([leg(registered, 60, category="A2")]))
    assert registered not in solver.registered_codes
    for policy in (Policy(), Policy(joint=False)):
        result = solver.resolve(policy)
        assert result["reason"].item() == "mixed_categories"
        assert not result["accepted"].item()
        assert result["registration_candidates"].item() == 1
        assert result["predicted_icao"].item() is None


def test_single_flight_number_needs_repeated_route_and_two_nearby_endpoints():
    def service(h, call, src="A", dst="B"):
        return Leg(
            "aaaaaa",
            h * 3600000,
            (h + 1) * 3600000,
            src,
            dst,
            41.0,
            4.0,
            41.0,
            4.0,
            call,
            "A3",
            False,
        )

    f = service(100, "ABC123")._replace(icao="aaaaab")
    fleet = [
        service(10, "ABC123"),
        service(20, "ABC200"),
        service(30, "ABC123"),
        service(40, "ABC300"),
        service(50, "ABC123"),
        service(88, "ABC400", "X", "Y"),
        service(102, "ABC500", "B", "C"),
    ]

    def evidence(single=f, ordinary=fleet):
        return compare(History([single]), History(ordinary))

    assert evidence().recent_callsign
    assert evidence().scheduled_handoff
    assert not evidence(f._replace(icao="aaaaad")).shared_callsigns
    assert not evidence(f._replace(first_lat=43.0)).shared_callsigns
    assert not evidence(f._replace(last_lon=None)).shared_callsigns
    assert not evidence(ordinary=fleet[1:]).shared_callsigns
    assert not evidence(ordinary=fleet[:-1]).shared_callsigns
    assert not evidence(
        ordinary=fleet[:-1] + [service(108, "ABC500", "B", "C")]
    ).shared_callsigns


@pytest.mark.parametrize("gap", [1, 23, 24, 48])
def test_reused_flight_numbers_count_users_outside_the_candidate_set(gap):
    alias = leg("pia_a", 0, "A", "B", callsign="ABC97")
    candidate = leg("a00001", 1 + gap, "B", "C", callsign="ABC97")
    # Both additional users are airborne simultaneously with the alias.
    # They disprove exclusivity despite never being eligible candidates.
    others = [leg(code, 0, "X", "Y", callsign="ABC97") for code in ("a00002", "a00003")]
    pia = flights_to_flights_df([alias])
    solver = IdentitySolver(pia)
    solver.add_batch(flights_to_flights_df([candidate]))
    # Even an apparently exclusive number can have an unobserved user.
    assert solver.resolve()["accepted"].item() == (gap < 24)
    solver.add_batch(flights_to_flights_df(others))
    result = solver.resolve()
    assert not result["accepted"].item()
    assert result["shared_callsigns"].item() == 0
    assert solver.evidence["pia_a"][0].shared_callsigns == 1
    reverse = IdentitySolver(pia)
    reverse.add_batch(flights_to_flights_df(others))
    reverse.add_batch(flights_to_flights_df([candidate]))
    assert reverse.resolve().equals(result)


@pytest.mark.parametrize(("returns", "expected"), [(0, False), (1, True)])
def test_sparse_ordinary_service_requires_most_changes_to_match(returns, expected):
    aliases = [leg("pia_a", t, "A", "B", callsign="ABC97") for t in range(0, 120, 10)]
    ordinary = [
        leg("a00001", t, "B", "A" if k < returns else "C", callsign="ABC97")
        for k, t in enumerate([12, 52, 92])
    ]
    solver = IdentitySolver(flights_to_flights_df(aliases))
    solver.add_batch(flights_to_flights_df(ordinary))
    result = solver.resolve().row(0, named=True)
    assert result["shared_callsigns"] == 1
    assert result["switches"] == 6
    assert result["matches"] == 3 + returns
    assert result["accepted"] == expected
    if not expected:
        assert result["reason"] == "unreliable_history"


@pytest.mark.parametrize(("stop", "expected"), [(2, True), (12, False)])
def test_frequent_number_can_confirm_a_prompt_repair(stop, expected):
    alias = leg("pia_a", 24, "A", "B", callsign="ABC97")
    ordinary = [
        leg("a00001", 23 - stop, "C", "A", callsign="ABC97"),
        leg("a00001", 25 + stop, "B", "C"),
        leg("a00002", 24, "X", "Y", callsign="ABC97"),
        leg("a00003", 24, "X", "Y", callsign="ABC97"),
    ]
    solver = IdentitySolver(flights_to_flights_df([alias]))
    solver.add_batch(flights_to_flights_df(ordinary))
    result = solver.resolve()
    assert result["shared_callsigns"].item() == int(expected)
    if expected:
        assert result["accepted"].item()
        assert result["predicted_icao"].item() == "a00001"


def test_repeated_route_search_counts_distinct_pairs_and_checks_flight_times():
    routes = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "D"), ("D", None)]
    index = HistoryIndex(
        flights_to_flights_df(
            [leg("pia", j * 2, a, b) for j, (a, b) in enumerate(routes)]
        )
    )
    ordinary = [
        leg(name, 20 + j * 2, b, a)
        for name in ("three", "two", "overlap")
        for j, (a, b) in enumerate(routes)
        if not (name == "two" and j == 2)
    ]
    ordinary.extend([leg("two", 30, "A", "B"), leg("overlap", 4)])
    legs = prepare_history(flights_to_flights_df(ordinary))
    assert not index.pairs(legs)
    assert index.route_pairs(legs) == {"three": {"pia"}}


def test_busy_history_conflicts_are_checked_on_every_leg_and_at_exact_boundaries():
    aliases = [leg("pia", 3 * i) for i in range(119)] + [leg("pia2", 1)]
    index = HistoryIndex(flights_to_flights_df(aliases[::-1]))
    ordinary = [leg(f"other{i}", 3 * i + 0.5) for i in range(119)] + [
        leg("adjacent", 1),
        leg("adjacent", 2),
    ]
    rows = prepare_history(flights_to_flights_df(ordinary))
    candidates = pl.DataFrame({"icao": rows["icao"].unique()}).join(
        pl.DataFrame({"pia": ["pia", "pia2"]}), how="cross"
    )
    found = index._compatible_pairs(rows, candidates)
    assert found["adjacent"] == {"pia"}
    assert "other0" not in found
    for i in range(1, 119):
        assert found[f"other{i}"] == {"pia2"}


def test_reachability_audit_uses_connected_flights_not_shared_addresses():
    a, b, c = leg("a", 0), leg("pia_a", 1), leg("pia_b", 2)
    d, e = leg("pia_b", 3), leg("pia_c", 4)
    f = leg("pia_d", 5)
    index = FlightIndex([a, b, c, d, e, f])
    edges = [edge(a, b, 1), edge(b, c, 2), edge(d, e, 3)]
    requested = dict.fromkeys([b.icao, c.icao, e.icao, f.icao, "missing"], a.icao)
    audit = check_candidate_mapping_paths(edges, index, requested)
    assert {k for k, reachable in audit.items() if reachable} == {b.icao, c.icao}
    graph = create_graph_from_candidates(edges, index)
    for alias, real in requested.items():
        assert audit[alias] == candidate_mapping_path_exists(graph, index, alias, real)
    assert get_flights_connected_to_icao(edges, index, "PIA_B") == [a, b, c, d, e]
    assert get_flights_connected_to_icao(edges, index, f.icao) == [f]


def test_index_and_switch_counts_against_explicit_merged_timelines():
    """Compare the optimized search and merge to a direct chronological sweep."""
    rng = random.Random(12501)
    aliases, ordinary = [], []
    for case in range(150):
        airports = [None, *(f"{case}-{x}" for x in "ABC")]
        order = [True, False] + [
            rng.choice([True, False]) for _ in range(rng.randrange(25))
        ]
        rng.shuffle(order)
        for t, is_alias in enumerate(order):
            flights = aliases if is_alias else ordinary
            code = f"pia{case}" if is_alias else f"real{case}"
            flights.append(leg(code, t, rng.choice(airports), rng.choice(airports)))
    index = HistoryIndex(flights_to_flights_df(aliases))
    legs = prepare_history(flights_to_flights_df(ordinary))
    nominated = index.pairs(legs)
    for anchor in histories(legs):
        alias = index.aliases[anchor.icao.replace("real", "pia")]
        combined = sorted(alias.flights + anchor.flights, key=lambda f: f.start)
        switches = [(a, b) for a, b in pairwise(combined) if a.icao != b.icao]
        matches = sum(
            bool(a.destination and a.destination == b.origin) for a, b in switches
        )
        repairs = 0
        for group in (alias.flights, anchor.flights):
            for a, b in pairwise(group):
                if a.destination and b.origin and a.destination != b.origin:
                    repairs += any(
                        a.start < other.start < b.start for other in combined
                    )
        evidence = compare(alias, anchor)
        assert evidence is not None
        assert evidence.switches == len(switches)
        assert evidence.matches == matches
        assert evidence.breaks == repairs
        assert evidence.longest_hours == max(
            (b.start - a.end) / 3_600_000 for a, b in switches
        )
        if 2 * matches >= len(switches):
            assert alias.icao in nominated.get(anchor.icao, set())


@pytest.mark.parametrize("changed", ["pia", "real"])
def test_category_at_boundary_cannot_hide_a_compatible_history(changed):
    a = [
        leg("pia", 6, "A", "B", category="A1" if changed == "pia" else "A2"),
        leg("pia", 8, "B", "C", category="A2"),
        leg("pia", 10, "C", "A", category="A2"),
    ]
    b = [
        leg("real", 0, "A", "B", category="A2"),
        leg("real", 2, "B", "C", category="A2"),
        leg("real", 4, "C", "A", category="A1" if changed == "real" else "A2"),
    ]
    solver = IdentitySolver(flights_to_flights_df(a))
    solver.add_batch(flights_to_flights_df(b))
    assert solver.resolve().filter("accepted")["predicted_icao"].to_list() == ["real"]
    wrong = [replace(f, category="A3") for f in b]
    assert not resolve_pia_mappings(a + wrong)[0]


def test_repeated_icao_cannot_select_two_anchors_even_in_disjoint_components():
    a = leg("a", 0)
    b = leg("b", 6)
    alias = [leg("pia", 2), leg("pia", 4)]
    edges = [edge(a, alias[0], 100), edge(alias[1], b, 200)]
    assert solve_links(FlightIndex([a, b, *alias]), edges) == []


def test_real_overlap_outside_the_selected_edge_prevents_inference():
    x, y = leg("r", 0), leg("r", 3)
    a, b = leg("pia", 2), leg("pia", 3)
    index = FlightIndex([x, y, a, b])
    assert solve_links(index, [edge(x, a, 5000), edge(a, b, 3), edge(x, y, 2)]) == [
        edge(a, b, 3),
        edge(x, y, 2),
    ]


def test_margin_uses_forbidden_assignment_and_retains_seed():
    a, b, p, seed = leg("a", 0), leg("b", 0), leg("pia", 3), leg("pia_seed", 7)
    index = FlightIndex([a, b, p, seed])
    edges = [edge(a, p, 1800), edge(a, p, 2000), edge(b, p, 1500)]
    selected, mapping, diag = resolve_links_with_margin(
        index, edges, True, known_mapping={seed.icao: "elsewhere"}
    )
    assert selected == [edges[1]]
    assert mapping == {seed: "elsewhere"}
    assert dict(diag.select("pia_icao", "margin").iter_rows()) == {
        p.icao: 500,
        seed.icao: None,
    }
    assert resolve_links_with_margin(index, edges, True, minimum_score_margin=500)[
        1
    ] == {p: "a"}


def test_no_flights_and_no_real_anchors():
    mapping, diag, stats = resolve_pia_mappings([])
    assert mapping == {} and diag.is_empty() and stats.is_empty()
    p = leg("pia", 3)
    assert resolve_pia_mappings([p])[0] == {}


def test_history_combines_two_sides_of_a_missing_leg():
    a, b = leg("a", 0, "A", "B"), leg("a", 4, "C", "D")
    p = leg("pia", 2, "B", "C")
    other = leg("b", 0, "A", "B")
    flights = [p, b, other, a]
    mapping, diag, stats = resolve_pia_mappings(flights)
    assert mapping == {p: "a"}
    assert diag["accepted"].item()
    assert stats["matches"].item() == 2
    assert flights == [p, b, other, a]


def test_unsupervised_round_trip_at_one_base_needs_corroboration():
    from pia.equipment import Profile

    def trip(code, start):
        return [leg(code, start, "A", "B"), leg(code, start + 2, "B", "A")]

    alias = trip("pia", 14 * 24)
    ordinary = trip("real", 0) + trip("real", 28 * 24)
    solver = IdentitySolver(flights_to_flights_df(alias))
    solver.add_batch(flights_to_flights_df(ordinary))
    first = solver.resolve()
    row = first.row(0, named=True)
    assert row["score"] > Policy().minimum_score
    assert row["margin"] > Policy().minimum_margin
    assert row["matches"] == row["switches"] == 2
    assert row["shared_routes"] == 1
    assert row["reason"] == "uncertain_history"
    assert not row["accepted"]
    assert not resolve_pia_mappings([*ordinary, *alias])[0]

    # A matching equipment sample, a much closer turn or a lower
    # required margin can confirm the same pairing.
    sample = Profile(1, 1, 2, True, True, 320, 39000)
    confirmed = solver.resolve(profiles={"real": sample, "pia": sample})
    assert confirmed["accepted"].item()
    assert solver.resolve(Policy(minimum_margin=3))["accepted"].item()
    assert solver.resolve().equals(first)
    tight = trip("pia", 6)
    mapping, _, _ = resolve_pia_mappings([*trip("real", 0), *tight, *trip("real", 12)])
    assert mapping == dict.fromkeys(tight, "real")


def test_simulated_interior_flights_hide_registration_and_callsign(monkeypatch):
    from pia.simulator import main as simulator

    monkeypatch.setattr(
        simulator, "flight_is_in_united_states_airspace", lambda _: True
    )
    middle = leg("a", 2, "B", "C", registration="N1", callsign="N1", owner="test")
    source = flights_to_flights_df([leg("a", 4, "C", "D"), middle, leg("a", 0)])
    simulated, gold = simulator.simulate_pia_flights(source)
    [alias] = gold
    assert alias.takeoff_time == middle.takeoff_time
    assert alias.pia and not alias.ladd
    assert (alias.callsign, alias.registration, alias.owner) == ("", "", "")
    assert simulated.filter("pia").height == 1
    assert gold[alias] == "a"
    assert middle.callsign == "N1"


def test_history_abstains_on_equal_schedules_regardless_of_order():
    p = leg("pia", 2, "B", "C")
    flights = [p] + [
        leg(i, t, x, y)
        for i in ["a", "b"]
        for t, x, y in [(0, "A", "B"), (4, "C", "D")]
    ]
    for order in [flights, list(reversed(flights))]:
        mapping, diag, _ = resolve_pia_mappings(order)
        assert not mapping
        assert diag["reason"].item() == "ambiguous"
        assert diag["margin"].item() == 0


@pytest.mark.parametrize("label", ["N1", "FLT247"])
def test_occupied_anchor_resolves_the_otherwise_ambiguous_alias(label):
    # Two simultaneous flights fit either schedule. One alias has either
    # a direct registration or a specific callsign shared only with A.
    ordinary = [
        leg(i, t, origin, destination, callsign="FLT247" if i == "a00001" else "")
        for i in ("a00001", "a00002")
        for t, origin, destination in [(0, "A", "B"), (4, "C", "D")]
    ]
    first = leg("pia1", 2, "B", "C", callsign=label)
    second = leg("pia2", 2, "B", "C")
    flights = [*ordinary, first, second]
    independent, _, _ = resolve_pia_mappings(flights, policy=Policy(joint=False))
    assert independent == {first: "a00001"}
    for order in (flights, flights[::-1]):
        result, diagnostics, _ = resolve_pia_mappings(order)
        assert result == {first: "a00001", second: "a00002"}
        row = diagnostics.filter(pl.col("pia_icao") == "pia2").row(0, named=True)
        assert row["joint"] and row["margin"] >= Policy().minimum_margin
    # Neither alias can be resolved from joint optimization alone.
    first.callsign = ""
    assert not resolve_pia_mappings(flights)[0]


def test_unique_tail_even_without_an_ordinary_flight_and_conflicting_tail():
    a = leg("pia", 1, callsign=" n1a ")
    b = leg("pia", 3, callsign="VFR")
    assert resolve_pia_mappings([a, b])[0] == {a: "a00002", b: "a00002"}
    b.callsign = "N1B"
    assert not resolve_pia_mappings([a, b])[0]


def test_seed_is_not_removed_or_reclassified_as_inference():
    seed = leg("pia_seed", 0)
    other = leg("pia_other", 0, callsign="N1")
    flights = [seed, other]
    mapping, diag, _ = resolve_pia_mappings(
        flights, known_pia_mappings={seed.icao: "a00001"}
    )
    assert mapping == {seed: "a00001"} and len(flights) == 2
    assert set(diag["reason"]) == {"known", "alias_overlap"}


@pytest.mark.parametrize("s", ["N12345", "N123AB", "N0", "UNKNOWN", "n12i"])
def test_malformed_or_placeholder_tail_is_not_evidence(s):
    assert not resolve_pia_mappings([leg("pia", 0, callsign=s)])[0]


def test_registration_does_not_override_simultaneous_flights():
    p = leg("pia", 1, callsign="N1")
    r = leg(n_number_to_icao("N1"), 1)
    mapping, diag, _ = resolve_pia_mappings([r, p])
    assert not mapping
    assert diag["reason"].item() == "registration_overlap"


def test_two_inferred_aliases_overlapping_on_same_target_both_abstain():
    a, b = leg("pia1", 0, callsign="N1"), leg("pia2", 0, callsign="N1")
    assert not resolve_pia_mappings([a, b])[0]


def test_external_callsigns_and_exclusions_are_explicit():
    extra = pl.DataFrame({"pia_icao": ["pia1", "pia2"], "callsign": ["N1", "N1B"]})
    solver = IdentitySolver(
        flights_to_flights_df([]),
        callsign_observations=extra,
        excluded_icaos={"a00001"},
    )
    assert solver.resolve().filter("accepted")["pia_icao"].to_list() == ["pia2"]


def test_contained_cache_tail_retains_original_flights():
    a = leg("pia", 0, callsign="N1", last_lat=1.0, last_lon=2.0)
    a.landing_time += timedelta(hours=3)
    b = replace(a, takeoff_time=a.takeoff_time + timedelta(hours=2))
    assert resolve_pia_mappings([a, b])[0] == {a: "a00001", b: "a00001"}
    assert not resolve_pia_mappings([a, replace(b, last_lat=3.0)])[0]


def test_batches_cannot_partition_one_aircraft():
    solver = IdentitySolver(flights_to_flights_df([leg("pia", 3)]))
    solver.add_batch(flights_to_flights_df([leg("a", 0)]))
    with pytest.raises(ValueError, match="single batch"):
        solver.add_batch(flights_to_flights_df([leg("a", 4)]))


def test_mixed_case_hex_addresses_cannot_bypass_overlap_checks():
    from pia.check_mappings import check_overlap_in_mappings

    alias = replace(leg("pia", 1, callsign="N1"), icao="AEEEEE")
    ordinary = leg("A00001", 1)
    mapping, diag, _ = resolve_pia_mappings([ordinary, alias])
    assert not mapping
    assert diag["reason"].item() == "registration_overlap"
    assert diag["pia_icao"].item() == "aeeeee"
    assert alias.icao == "AEEEEE"
    assert check_overlap_in_mappings(
        FlightIndex([ordinary, alias]), {alias: "a00001"}
    ) == {"aeeeee", "a00001"}
    other = replace(leg("aeeeee", 5), pia=False)
    mapping, diag, stats = resolve_pia_mappings([alias, other])
    assert mapping == {alias: "a00001", other: "a00001"}
    assert len(diag) == 1
    assert stats["number_of_flights"].item() == 2


def test_case_insensitive_constraints_and_observations():
    pia = flights_to_flights_df([replace(leg("pia", 2), icao="AEEEEE")])
    calls = pl.DataFrame({"pia_icao": ["aeeeee"], "callsign": ["n1"]})
    solver = IdentitySolver(pia, callsign_observations=calls)
    assert solver.resolve()["predicted_icao"].item() == "a00001"
    forbidden = {"AEEEEE": "A00001"}
    assert not solver.resolve(forbidden_mapping=forbidden)["accepted"].item()
    assert (
        not IdentitySolver(pia, callsign_observations=calls, excluded_icaos={"A00001"})
        .resolve()["accepted"]
        .item()
    )
    solver.add_batch(flights_to_flights_df([leg("a00001", 1)]))
    with pytest.raises(ValueError, match="single batch"):
        solver.add_batch(flights_to_flights_df([leg("A00001", 0)]))
    with pytest.raises(ValueError, match="Conflicting assignments"):
        IdentitySolver(pia, known_mapping={"AEEEEE": "a00001", "aeeeee": "a00002"})


def test_invalid_batch_can_be_corrected_and_resubmitted():
    solver = IdentitySolver(
        flights_to_flights_df([leg("pia", 1)]), known_mapping={"pia": "a"}
    )
    good = flights_to_flights_df([leg("a", 3)])
    with pytest.raises(ValueError, match="Missing landing_time"):
        solver.add_batch(good.with_columns(pl.lit(None).alias("landing_time")))
    with pytest.raises(ValueError, match="Overlapping observations"):
        solver.add_batch(flights_to_flights_df([leg("a", 1)]))
    assert not solver.seen
    solver.add_batch(good)
    assert solver.resolve()["reason"].item() == "known"


def test_airport_identifiers_missing_and_conflicting_ids():
    a = leg("a", 0, destination=None)
    b = leg("pia", 2, origin=None)
    assert not build_candidates(FlightIndex([a, b]))
    a.landing_airport_ident = b.takeoff_airport_ident = "KAAA"
    a.landing_airport_id = 4
    assert len(build_candidates(FlightIndex([a, b]))) == 1
    b.takeoff_airport_id = 5
    assert not build_candidates(FlightIndex([a, b]))


def test_low_evidence_does_not_become_a_prediction():
    p = leg("pia", 2, "B", "C")
    assert not resolve_pia_mappings([leg("a", 0), p])[0]
    with pytest.raises(ValueError):
        Policy(minimum_score=float("nan"))


def test_two_switches_with_one_match_still_need_independent_support():
    # The return flight fits one end of a ten-day break. The other
    # airport change is still unexplained and must appear in diagnostics.
    start = leg("real", 0, "A", "B")
    finish = leg("real", 240, "C", "D")
    back = leg("pia", 120, "B", "A")
    chosen, diagnostics, _ = resolve_pia_mappings([start, back, finish])
    assert chosen == {back: "real"}
    assert diagnostics.select("matches", "switches", "shared_routes").row(0) == (
        1,
        2,
        1,
    )
    # An equally well-timed visit to the switch airport is insufficient.
    unrelated = replace(back, landing_airport_ident="E")
    assert not resolve_pia_mappings([start, unrelated, finish])[0]


def test_seeded_flights_can_supply_both_sides_of_a_gap():
    a = leg("pia_seed", 0, "A", "B")
    b = leg("pia_seed", 4, "C", "D")
    p = leg("pia_new", 2, "B", "C")
    mapping, diag, _ = resolve_pia_mappings(
        [a, b, p], known_pia_mappings={a.icao: "real"}
    )
    assert mapping == {a: "real", b: "real", p: "real"}
    assert sorted(diag["reason"]) == ["history", "known"]


def test_forbidden_seed_is_contradictory():
    p = leg("pia", 1)
    with pytest.raises(ValueError, match="forbidden"):
        solve_links(
            FlightIndex([p]),
            [],
            known_mapping={"pia": "a"},
            forbidden_mapping={"pia": "a"},
        )


def test_daily_cache_overlap_preserves_full_occupied_interval_and_callsign():
    a = leg("pia", 0)
    a.landing_time += timedelta(hours=25)
    b = leg("pia", 25, callsign="N1")
    b.landing_time += timedelta(hours=2)
    assert resolve_pia_mappings([a, b])[0] == {a: "a00001", b: "a00001"}
    for t in (0, 20, 25, 27):
        assert not resolve_pia_mappings([a, b, leg("a00001", t)])[0]
    assert not resolve_pia_mappings([a, replace(b, category="A1")])[0]


def test_short_midnight_fragments_need_compatible_positions_and_same_callsign():
    a = leg("pia", 23.5, callsign="N1", last_lat=45.0, last_lon=-85.1)
    b = leg("pia", 24.4, callsign="N1", first_lat=45.0, first_lon=-85.0)
    assert resolve_pia_mappings([a, b])[0] == {a: "a00001", b: "a00001"}
    for changed in [
        replace(b, first_lon=-100),
        replace(b, first_lon=None),
        replace(b, callsign=""),
        replace(b, callsign="ABC42"),
        replace(b, category="A2"),
        replace(b, takeoff_time=a.takeoff_time + timedelta(minutes=5)),
    ]:
        _, decisions, _ = resolve_pia_mappings([a, changed])
        assert decisions["reason"].item() == "invalid_history"
    # The union must still block an ordinary flight at either end.
    for start in (23, 24.2, 25.2):
        assert not resolve_pia_mappings([a, b, leg("a00001", start)])[0]


def test_schema_inferred_from_null_columns_and_numeric_airport_keys():
    df = flights_to_flights_df([leg("a", 0), leg("pia", 2), leg("a", 4)])
    df = df.with_columns(
        pl.lit(None).alias("takeoff_airport_ident"),
        pl.lit(None).alias("landing_airport_ident"),
        pl.lit(None).alias("callsign"),
        pl.lit(None).alias("category"),
        pl.Series("takeoff_airport_id", [1, 2, 3]),
        pl.Series("landing_airport_id", [2, 3, 4]),
    )
    solver = IdentitySolver(df.filter("pia"))
    solver.add_batch(df.filter(~pl.col("pia")))
    assert solver.resolve().filter("accepted")["predicted_icao"].to_list() == ["a"]


def test_registration_and_flight_plan_must_agree():
    p = leg("pia", 0, callsign="N1")
    plan = pl.DataFrame({"pia_icao": ["pia"], "registration": [" n1 "]})
    mapping, diag, _ = resolve_pia_mappings([p], registration_observations=plan)
    assert mapping == {p: "a00001"}
    assert diag["registration_source"].item() == "callsign+flight_plan"
    competing = plan.with_columns(pl.lit("N1A").alias("registration"))
    mapping, diag, _ = resolve_pia_mappings([p], registration_observations=competing)
    assert not mapping
    assert diag["reason"].item() == "conflicting_registrations"


def _broadcast_conflict(*, contrary=(3,), overlap=True, plan=None, extra=None):
    airports = "ABCDEFGH"
    alias, real = [], []
    for k in range(8):
        a, b = airports[k], airports[(k + 1) % 8]
        alias.append(leg("pia", 24 * k, a, b, callsign="N2" if k in contrary else "N1"))
        real.append(leg("a00001", 24 * (k - 8), a, b))
    if overlap:
        real.append(leg(n_number_to_icao("N2"), 24 * 4))
    solver = IdentitySolver(
        flights_to_flights_df(alias),
        callsign_observations=extra,
        registration_observations=plan,
    )
    solver.add_batch(flights_to_flights_df(real))
    return solver


def test_one_isolated_broadcast_requires_repetition_history_and_physical_exclusion():
    answer = _broadcast_conflict().resolve().row(0, named=True)
    assert answer["reason"] == "registration"
    assert answer["predicted_icao"] == "a00001"
    assert answer["registration_candidates"] == 2
    assert not _broadcast_conflict(overlap=False).resolve()["accepted"].item()
    for changes in [(3, 4), (0,), (7,)]:
        assert not _broadcast_conflict(contrary=changes).resolve()["accepted"].item()
    other = pl.DataFrame({"pia_icao": ["pia"], "callsign": ["N2"]})
    assert not _broadcast_conflict(extra=other).resolve()["accepted"].item()
    assert (
        not _broadcast_conflict(extra=other.with_columns(day=pl.lit(START)))
        .resolve()["accepted"]
        .item()
    )


def test_opposing_filed_registration_still_vetoes_repeated_broadcast():
    plan = pl.DataFrame({"pia_icao": ["pia"], "registration": ["N2"]})
    assert not _broadcast_conflict(plan=plan).resolve()["accepted"].item()
    route = plan.with_columns(via_route=pl.lit(True))
    solver = _broadcast_conflict(contrary=(), plan=route)
    assert solver.resolve()["predicted_icao"].item() == "a00001"
    assert not solver.resolve(forbidden_mapping={"pia": "a00001"})["accepted"].item()


def test_route_only_filing_cannot_bridge_repeated_disconnected_flights():
    route = pl.DataFrame(
        {"pia_icao": ["pia"], "registration": ["N1"], "via_route": [True]}
    )
    alias = [leg("pia", k * 12, "A", "B") for k in range(3)]
    real = [leg("a00001", k * 12 + 6, "X", "Y") for k in range(2)]

    def check(flights, plan=route):
        solver = IdentitySolver(
            flights_to_flights_df(alias), registration_observations=plan
        )
        solver.add_batch(flights_to_flights_df(flights))
        return solver.resolve().row(0, named=True)

    result = check(real)
    assert not result["accepted"] and result["reason"] == "conflicting_sources"
    # No inference from missing endpoints, a single gap or direct evidence.
    assert check(real[:1])["accepted"]
    assert check([real[0], leg("a00001", 18, "X", None)])["accepted"]
    assert check([real[0], leg("a00001", 18, "X", "A")])["accepted"]
    assert check(real, route.drop("via_route"))["accepted"]


def test_callsign_without_flights_cannot_distinguish_a_one_bit_relay_error():
    empty = pl.DataFrame()
    calls = pl.DataFrame({"pia_icao": ["a80001"], "callsign": ["N1"]})
    result = IdentitySolver(empty, callsign_observations=calls).resolve()
    assert not result["accepted"].item()
    assert result["reason"].item() == "possible_rebroadcast"
    plans = calls.rename({"callsign": "registration"})
    result = IdentitySolver(
        empty, callsign_observations=calls, registration_observations=plans
    ).resolve()
    assert result["accepted"].item()


def test_plan_only_registration_with_no_flights_can_be_forbidden():
    plan = pl.DataFrame({"pia_icao": ["p"], "registration": ["N1"]})
    solver = IdentitySolver(pl.DataFrame(), registration_observations=plan)
    assert solver.resolve()["predicted_icao"].item() == "a00001"
    assert not solver.resolve(forbidden_mapping={"p": "a00001"})["accepted"].item()
    assert solver.resolve()["accepted"].item()


def test_registration_checks_allow_an_unobserved_real_icao():
    from pia.check_mappings import check_mappings, stats_on_mappings

    p = leg("pia", 1, callsign="N1")
    mapping = resolve_pia_mappings([p])[0]
    assert not check_mappings(FlightIndex([p]), mapping)
    assert (
        stats_on_mappings(FlightIndex([p]), {"a00001": {"pia"}})["a00001"][
            "num_flights"
        ]
        == 1
    )


def test_forbidding_history_is_local_to_one_solve():
    p = leg("pia", 2, "B", "C")
    solver = IdentitySolver(flights_to_flights_df([p]))
    solver.add_batch(flights_to_flights_df([leg("a", 0), leg("a", 4, "C", "D")]))
    before = solver.resolve()
    assert before["accepted"].item()
    assert not solver.resolve(forbidden_mapping={"pia": "a"})["accepted"].item()
    assert solver.resolve().equals(before)


def test_timing_bonus_uses_the_callsign_dates():
    a = leg("a", 0, "A", "B", callsign="FFL0123")
    b = leg("a", 1000, "B", "C", callsign="VFR")
    p = leg("pia", 1002, "C", "D", callsign="FFL0123")

    def evidence(flights, extra=None):
        solver = IdentitySolver(flights_to_flights_df([p]), callsign_observations=extra)
        solver.add_batch(flights_to_flights_df(flights))
        return solver.evidence["pia"][0]

    old = evidence([a, b])
    assert old.shared_callsigns == 1 and not old.recent_callsign
    assert evidence([a, replace(b, callsign="FFL0123")]).recent_callsign
    extra = pl.DataFrame(
        {"pia_icao": ["pia"], "callsign": ["FFL0123"], "day": [START.date()]}
    )
    assert evidence([b, a], extra).recent_callsign


def test_shared_routes_count_return_trips_and_ignore_same_airport():
    p = leg("pia", 2, "B", "A")
    a = leg("a", 0, "A", "B")
    b = leg("a", 4, "A", "A")
    solver = IdentitySolver(flights_to_flights_df([p]))
    solver.add_batch(flights_to_flights_df([a, b]))
    evidence = solver.evidence["pia"][0]
    assert evidence.shared_routes == 1
    assert evidence.route_footprint == 0.5


def test_callsign_constraint_rejects_incompatible_known_seeds():
    with pytest.raises(ValueError, match="Invalid real ICAO"):
        solve_links(FlightIndex([]), [], known_mapping={"a": "b", "b": "c"})
    solver = IdentitySolver(pl.DataFrame(), known_mapping={"p": "r"})
    with pytest.raises(ValueError, match="also forbidden"):
        solver.resolve(forbidden_mapping={"p": "r"})


def test_duplicate_flights_are_idempotent_and_partial_times_fail_early():
    p = leg("pia", 1, callsign="N1")
    assert resolve_pia_mappings([p, replace(p)])[0] == {p: "a00001"}
    with pytest.raises(ValueError, match="landing_time"):
        IdentitySolver(flights_to_flights_df([replace(p, landing_time=None)]))


def test_equipment_is_a_secondary_signal_and_can_be_disabled():
    from pia.equipment import Profile

    p = leg("pia", 2, "B", "C")
    solver = IdentitySolver(flights_to_flights_df([p]))
    solver.add_batch(flights_to_flights_df([leg("a", 0), leg("a", 4, "C", "D")]))
    plain = solver.resolve()
    sample = Profile(1, 1, 2, True, True, 320, 39000)
    profiles = {"a": sample, "pia": sample}
    assert solver.resolve(Policy(profile_weight=0), profiles).equals(plain)
    confirmed = solver.resolve(profiles=profiles)
    assert confirmed["profile_adjustment"].item() == 2.5
    assert confirmed["score"].item() == pytest.approx(plain["score"].item() + 2.5)
    assert confirmed["shared_airports"].item() == 2
    with pytest.raises(ValueError, match="finite"):
        Policy(profile_weight=-1)


def test_conflicting_broadcasts_require_independent_evidence_for_the_chosen_registration():
    # Two different home airports would not discriminate. Fill two gaps
    # at four airports, with a different tail sent on each PIA flight.
    alias = [
        leg("pia", 2, "B", "C", callsign="N1"),
        leg("pia", 6, "D", "E", callsign="N1A"),
    ]
    real = [
        leg("a00001", 0, "A", "B"),
        leg("a00001", 4, "C", "D"),
        leg("a00001", 8, "E", "F"),
    ]
    mapping, diagnostics, _ = resolve_pia_mappings([*real, *alias])
    assert mapping == dict.fromkeys(alias, "a00001")
    assert diagnostics["reason"].item() == "history"
    assert diagnostics["registration_candidates"].item() == 2
    assert not resolve_pia_mappings(alias)[0]
    assert not resolve_pia_mappings(
        [*alias, *(replace(f, icao="other") for f in real)]
    )[0]
    plan = pl.DataFrame({"pia_icao": ["pia"], "registration": ["N1A"]})
    assert not resolve_pia_mappings([*real, *alias], registration_observations=plan)[0]
    agreeing = plan.with_columns(pl.lit("N1").alias("registration"))
    confirmed, summary, _ = resolve_pia_mappings(
        [*real, *alias], registration_observations=agreeing
    )
    assert confirmed == mapping
    assert summary["reason"].item() == "history"
    assert summary["registration_source"].item() == "callsign+flight_plan"
    # Every filed source must agree. A plan alone cannot turn a different
    # broadcast into corroboration for the history winner.
    conflict = pl.concat([agreeing, plan]).with_columns(
        via_route=pl.Series([True, False])
    )
    assert not resolve_pia_mappings(
        [*real, *alias], registration_observations=conflict
    )[0]
    assert not resolve_pia_mappings(
        [*real, *(replace(f, callsign="N1A") for f in alias)],
        registration_observations=agreeing,
    )[0]


def test_missing_boundary_needs_unique_repeated_callsign_and_multiple_routes():
    def cycle(code, base):
        return [
            leg(code, base + 12 * i, origin, destination, callsign="ABC123")
            for i, (origin, destination) in enumerate(
                [("A", "B"), ("B", "C"), ("C", "D")] * 3
            )
        ]

    alias = cycle("pia", 108)
    ordinary = cycle("a", 0)
    solver = IdentitySolver(flights_to_flights_df(alias))
    solver.add_batch(flights_to_flights_df(ordinary))
    detail = solver.resolve()
    assert detail["accepted"].item()
    assert detail["matches"].item() == 0
    assert detail["shared_routes"].item() == 3
    # Even a simultaneous aircraft in a later batch can disprove exclusivity.
    intruder = leg("b", 108, callsign="ABC123")
    solver.add_batch(flights_to_flights_df([intruder]))
    assert not solver.resolve()["accepted"].item()
    assert not resolve_pia_mappings([intruder, *ordinary, *alias])[0]
    short = [ordinary[0], *(replace(f, callsign="") for f in ordinary[1:])]
    assert not resolve_pia_mappings([*short, *alias])[0]
    assert not resolve_pia_mappings(
        [*ordinary, *alias, replace(intruder, icao="pia2", pia=True)]
    )[0]
    other = pl.DataFrame({"pia_icao": ["pia2"], "callsign": ["ABC123"]})
    assert not resolve_pia_mappings([*ordinary, *alias], callsign_observations=other)[0]


def test_zero_duration_observation_at_previous_landing_can_bridge_a_gap():
    a, b = leg("a", 0), leg("a", 4, "C", "D")
    middle = leg("pia", 1, "B", "C")
    middle.landing_time = middle.takeoff_time
    index = FlightIndex([a, b, middle])
    selected = solve_links(index, build_candidates(index))
    assert {(e.previous_flight_id, e.next_flight_id) for e in selected} == {
        (a.flight_id, middle.flight_id),
        (middle.flight_id, b.flight_id),
    }


def test_complete_path_can_require_an_intermediate_alias():
    from pia.solver import mapping_from_selected_candidates

    a = leg("a", 0)
    b = leg("pia_bridge", 2)
    c = leg("pia_endpoint", 4)
    d = leg("a", 6)
    idx = FlightIndex([a, b, c, d])
    path = [edge(a, b, 4), edge(b, c, 5), edge(c, d, 6)]
    assert solve_links(idx, path) == path
    assert mapping_from_selected_candidates(path, idx) == {b: "a", c: "a"}
    assert solve_links(idx, path, forbidden_mapping={b.icao: "a"}) == [path[1]]
    assert solve_links(idx, path, forbidden_mapping={c.icao: "a"}) == [path[1]]


def test_noninteger_graph_score_rejected_and_flight_id_collisions_caught():
    a = leg("a", 0)
    p = leg("pia", 2)
    with pytest.raises(TypeError, match="integers"):
        solve_links(FlightIndex([a, p]), [edge(a, p, 1.1)])
    collision = replace(p, takeoff_time=p.takeoff_time + timedelta(seconds=5))
    with pytest.raises(ValueError, match="Colliding"):
        solve_links(FlightIndex([a, p, collision]), [edge(a, p, 10)])


@pytest.mark.parametrize(
    ("left", "right", "elapsed", "improbable"),
    [
        (0, 0.20, 0, True),
        (0, 0.20, 14 / 3600, True),
        (0, 0.08, 0, False),
        (0, 0.20, 0.05, False),
        (0, 17, 1, True),
        (179.96, -179.96, 0, False),
        (0, 180, 14, False),
        (0, None, 0, False),
        (0, float("nan"), 0, False),
        (0, 181, 0, False),
    ],
)
def test_rapid_transitions_use_the_observed_positions(left, right, elapsed, improbable):
    def infer(first, second):
        legs = [
            leg(first, 0, "A", "B", last_lat=0, last_lon=left),
            leg(second, 1 + elapsed, "B", "A", first_lat=0, first_lon=right),
        ]
        a, b = histories(prepare_history(flights_to_flights_df(legs)))
        result = compare(a, b)
        assert not result.stale_timing
        assert result.implausible_switch is improbable

    infer("a00001", "pia_a")
    infer("pia_a", "a00001")


@pytest.mark.parametrize(
    ("longitude", "seconds", "doubtful"),
    [(0.06, 70, True), (0.06, 220, False), (0.01, 70, False), (None, 70, False)],
)
def test_one_common_airport_does_not_prove_a_stop(longitude, seconds, doubtful):
    rows = [
        leg("pia_a", 0, "A", "B", last_lat=0, last_lon=0),
        leg("a00001", 1 + seconds / 3600, "B", "C", first_lat=0, first_lon=longitude),
    ]
    solver = IdentitySolver(flights_to_flights_df(rows[:1]))
    solver.add_batch(flights_to_flights_df(rows[1:]))
    e = solver.evidence["pia_a"][0]
    assert not e.implausible_switch
    assert e.unconfirmed_stop is doubtful
    assert solver._unreliable_history(e) is doubtful
    assert not solver._unreliable_history(replace(e, shared_callsigns=1))


@pytest.mark.parametrize(
    ("legs", "length", "gap", "improbable"),
    [
        (3, 1.65, 0.1, True),
        (3, 1.65, 0.2, False),  # enough time even at the lower limit
        (3, 3.5, 0.1, False),  # use the faster of the two histories
        (2, 1.65, 0.1, True),
        (1, 1.65, 0.1, False),  # one long leg cannot establish a pattern
        (4, 0.5, 0.1, False),  # short hops cannot establish cruise speed
    ],
)
def test_same_airport_can_hide_a_jump_for_a_slow_aircraft(
    legs, length, gap, improbable
):
    # Each track ends or starts at the same inferred airport. Their actual
    # positions are 72 km apart. Even with a 10 km allowance, a six-minute
    # gap would require over 600 km/h.
    def track(code, time, x, y):
        return leg(
            code, time, "A", "A", first_lat=0, first_lon=x, last_lat=0, last_lon=y
        )

    before = [track("pia_a", 12 * k, -1.65, 0) for k in range(3)]
    after = [
        track("a00001", 25 + gap + 12 * k, 0.65, 0.65 + length) for k in range(legs)
    ]
    a, b = histories(prepare_history(flights_to_flights_df(before + after)))
    for first, second in ((a, b), (b, a)):
        evidence = compare(first, second)
        assert evidence.matches == evidence.switches == 1
        assert evidence.implausible_switch is improbable


def test_distant_endpoints_veto_a_strong_but_impossible_switch():
    aliases = [leg("pia_a", t, "B", "A", first_lat=42, first_lon=1) for t in (1, 5, 9)]
    solver = IdentitySolver(flights_to_flights_df(aliases))
    ordinary = [leg("a00001", t, "A", "B", last_lat=42, last_lon=0) for t in (0, 4, 8)]
    solver.add_batch(flights_to_flights_df(ordinary))
    result = solver.resolve().row(0, named=True)
    assert result["score"] > Policy().minimum_score
    assert result["reason"] == "unreliable_history"
    assert not result["accepted"]


def test_repeated_stale_tracks_cannot_create_a_history_match():
    def stale(t, origin, destination):
        flight = leg(
            "a00001",
            t,
            origin,
            destination,
            first_lat=42.0,
            first_lon=-80.0,
            last_lat=42.05,
            last_lon=-80.0,
        )
        flight.landing_time += timedelta(hours=23)
        return flight

    ordinary = [stale(0, "A", "B"), stale(30, "A", "B"), stale(60, "A", "B")]
    aliases = [leg("pia_a", t, "B", "A") for t in (25, 55, 85)]

    def infer(raw, alias=aliases, **kwargs):
        solver = IdentitySolver(flights_to_flights_df(alias), **kwargs)
        solver.add_batch(flights_to_flights_df(raw))
        return solver.resolve().row(0, named=True)

    loose = [
        replace(f, landing_time=f.takeoff_time + timedelta(hours=1)) for f in ordinary
    ]
    assert infer(loose)["reason"] == "history"
    assert infer(ordinary)["reason"] == "unreliable_history"
    # Isolated bad rows, missing locations or actual long-distance travel
    # cannot establish this failure mode.
    for flights in (
        ordinary[:1] + loose[1:],
        ordinary[:2] + loose[2:],
        [replace(f, last_lon=None) for f in ordinary],
        [replace(f, last_lon=-63) for f in ordinary],
    ):
        assert infer(flights)["reason"] == "history"

    plan = pl.DataFrame({"pia_icao": ["pia_a"], "registration": ["N1"]})
    assert infer(ordinary, registration_observations=plan)["reason"] == "registration"
    assert (
        infer(ordinary, [leg("pia_a", 5)], registration_observations=plan)["reason"]
        == "registration_overlap"
    )


@pytest.mark.parametrize("joint", [False, True])
def test_stale_competitor_cannot_make_the_runner_up_more_confident(joint):
    aliases = [leg("pia_a", t, "B", "A") for t in (25, 55, 85)]
    clean = [leg("a00001", t, "A", "B") for t in (23, 53, 83)]
    stale = [
        replace(
            f,
            icao="a00002",
            takeoff_time=f.takeoff_time - timedelta(hours=23),
            first_lat=42.0,
            first_lon=-80.0,
            last_lat=42.0,
            last_lon=-80.0,
        )
        for f in clean
    ]
    solver = IdentitySolver(flights_to_flights_df(aliases))
    solver.add_batch(flights_to_flights_df(clean))
    assert solver.resolve(Policy(joint=joint))["accepted"].item()
    solver.add_batch(flights_to_flights_df(stale))
    decision = solver.resolve(Policy(joint=joint)).row(0, named=True)
    assert not decision["accepted"]
    assert decision["reason"] == "ambiguous"
    assert 0 < decision["margin"] < Policy().minimum_margin
    # The stale schedule is still insufficient on its own.
    assert not solver.resolve(
        Policy(joint=joint), forbidden_mapping={"pia_a": "a00001"}
    )["accepted"].item()


def test_joint_assignment_accounts_for_uncertainty_from_a_stale_rival(monkeypatch):
    # Both aliases want the same aircraft at the same time. The first
    # would win on raw score, but it also fits a suspect history.
    aliases = [leg(i, 2, "B", "C") for i in ("pia_a", "pia_b")]
    solver = IdentitySolver(flights_to_flights_df(aliases))
    ordinary = [leg("a", 0, "A", "B"), leg("a", 4, "C", "D")]
    solver.add_batch(flights_to_flights_df(ordinary))
    scores = {("pia_a", "a"): 21, ("pia_b", "a"): 20, ("pia_a", "b"): 19}
    monkeypatch.setattr("pia.solver.history_score", lambda e: scores[e.pia, e.real])
    evidence = solver.evidence["pia_a"]
    evidence.append(replace(evidence[0], real="b", stale_timing=True))
    result = solver.resolve().filter("accepted").row(0, named=True)
    assert result["pia_icao"] == "pia_b"
    assert result["predicted_icao"] == "a"
    # The best feasible alternative gains 21 - 19. The selected one
    # gains 20 - 9. Neither proposal can occupy the stale aircraft.
    assert result["joint"] and result["margin"] == pytest.approx(9)


def test_single_airport_credit_requires_a_sustained_alias_and_few_rivals():
    stop = 21 * 24
    target = leg("ordinary", stop + 1, "C", "D")
    background = [leg(f"other{k}", 0, "E", "F") for k in range(9)]

    def infer(first):
        return IdentitySolver(
            flights_to_flights_df(
                [leg("pia_a", first), leg("pia_a", stop - 1, "B", "C")]
            )
        )

    brief = infer(1)
    brief.add_batch(flights_to_flights_df([target, *background]))
    initial = brief.resolve().row(0, named=True)
    assert not initial["accepted"] and initial["competition_adjustment"] == 0

    solver = infer(0)
    solver.add_batch(flights_to_flights_df([target, *background]))
    result = solver.resolve().row(0, named=True)
    assert result["accepted"] and result["predicted_icao"] == "ordinary"
    assert result["competition_adjustment"] == pytest.approx(2 * log(10))
    assert result["score"] == pytest.approx(initial["score"] + 2 * log(10))
    assert solver.profile_candidates(13) == {"pia_a", "ordinary"}

    # Other feasible stops in a later batch reduce the credit. They need
    # not be strong enough to win on their own.
    others = [leg(f"rival{k}", stop + 48, "C", "G") for k in range(2)]
    solver.add_batch(flights_to_flights_df(others))
    crowded = solver.resolve().row(0, named=True)
    assert crowded["reason"] == "weak_evidence"
    assert crowded["score"] == pytest.approx(result["score"] - log(3))
    assert solver.profile_candidates(13) == {"pia_a"}
    together = infer(0)
    together.add_batch(flights_to_flights_df([*others, target, *background]))
    assert together.resolve().equals(solver.resolve())


def test_shared_route_discount_counts_only_plausible_histories(monkeypatch):
    solver = IdentitySolver(flights_to_flights_df([leg("pia_a", 0)]))
    scores = {"a": 18, "b": 9, "c": -1, "d": 8, "e": 7}
    monkeypatch.setattr("pia.solver.history_score", lambda e: scores[e.real])
    solver.add_batch(flights_to_flights_df([leg("a", 3, "B", "A")]))
    assert solver.resolve()["score"].item() == 18
    solver.add_batch(
        flights_to_flights_df(
            [
                leg("b", 5, "B", "A"),
                leg("c", 6, "B", "A"),
                leg("d", 7, "B", "C"),
                leg("e", 8, "B", "A"),
            ]
        )
    )
    evidence = solver.evidence["pia_a"]
    index = next(k for k, e in enumerate(evidence) if e.real == "e")
    evidence[index] = replace(evidence[index], stale_timing=True)
    result = solver.resolve().row(0, named=True)
    assert result["competition_adjustment"] == pytest.approx(-0.5 * log(2))
    assert result["profile_adjustment"] == 0
    assert result["score"] == pytest.approx(18 - 0.5 * log(2))
    assert solver.resolve(forbidden_mapping={"pia_a": "b"})["score"].item() == 18
    # A corroborating callsign or multiple shared routes supply separate evidence.
    single = evidence[0]
    for changes in [{"shared_callsigns": 1}, {"shared_routes": 2}]:
        evidence[0] = replace(single, **changes)
        assert solver.resolve()["score"].item() == 18
