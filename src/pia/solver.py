"""Resolve PIA addresses from aircraft histories or a supplied link graph.

IdentitySolver ranks observable address changes across noisy, incomplete
flight histories. The lower-level solve_links API requires one complete
chronological path per inferred aircraft and supports exact score margins.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import chain, combinations
from math import isfinite, log, log1p, sqrt
from typing import NamedTuple

import networkx as nx
import polars as pl

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, FlightIndex
from pia.assignment import joint_margins
from pia.equipment import Profile, compatibility
from pia.graph import FlightLinkCandidate
from pia.history import (
    Evidence,
    History,
    HistoryIndex,
    adjacent_aliases,
    canonical_flights,
    canonical_icao,
    combined_history,
    compare,
    histories,
    histories_overlap,
    prepare_history,
)
from pia.path_cover import prepare_cover, solve_component

MINIMUM_SCORE_MARGIN = 1000
_PRIOR_LIMIT = 10
# The raw score must independently justify retaining an ordinary timeline
# for a second address change, even if the caller supplies equipment scores.
_MIN_ANCHOR_SCORE = 17


def _validate_seeds(index: FlightIndex, known: Mapping[str, str]) -> None:
    for pia, real in known.items():
        if real in known or any(f.pia for f in index.flights_by_icao.get(real, ())):
            raise ValueError(f"Invalid real ICAO for {pia}: {real}")
        if any(not f.pia for f in index.flights_by_icao.get(pia, ())):
            raise ValueError(f"Expected PIA flights for {pia}")


def split_candidates_by_component(
    candidates: list[FlightLinkCandidate],
    flight_index: FlightIndex,
    known_mapping: Mapping[str, str] | None = None,
) -> list[list[FlightLinkCandidate]]:
    """Keep all observations sharing a label in the same optimization."""
    groups = nx.utils.UnionFind(flight_index.flights_by_icao)
    for pia, real in (known_mapping or {}).items():
        groups.union(pia, real)
    lookup = flight_index.get_flight_by_id
    for edge in candidates:
        groups.union(
            lookup(edge.previous_flight_id).icao, lookup(edge.next_flight_id).icao
        )
    result = {groups[icao]: [] for icao in flight_index.flights_by_icao}
    for edge in candidates:
        result[groups[lookup(edge.previous_flight_id).icao]].append(edge)
    return list(result.values())


def solve_links(
    flight_index: FlightIndex,
    edges: list[FlightLinkCandidate],
    forbidden_mapping: Mapping[str, str] | None = None,
    *,
    known_mapping: Mapping[str, str] | None = None,
) -> list[FlightLinkCandidate]:
    """Maximize resolved flight count, then path links, then score, in order."""
    known, forbidden = known_mapping or {}, forbidden_mapping or {}
    _validate_seeds(flight_index, known)
    if any(forbidden.get(p) == r for p, r in known.items()):
        raise ValueError("A known mapping is also forbidden")
    edges, domains = prepare_cover(flight_index, edges, known, forbidden)
    chosen = set()
    for component in split_candidates_by_component(edges, flight_index, known):
        if component:
            chosen.update(
                solve_component(
                    flight_index,
                    component,
                    known,
                    forbidden,
                    score_only=False,
                    domains=domains,
                )
            )
    return [e for e in edges if e in chosen]


def pia_icao_mapping_from_selected_candidates(
    selected_candidates: list[FlightLinkCandidate],
    flight_index: FlightIndex,
    known_mapping: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Propagate fixed identities, never guessing an anchor for a PIA-only path."""
    known = known_mapping or {}
    _validate_seeds(flight_index, known)
    result = {p: r for p, r in known.items() if p in flight_index.flights_by_icao}
    groups = nx.utils.UnionFind()
    lookup = flight_index.get_flight_by_id
    for edge in selected_candidates:
        groups.union(
            lookup(edge.previous_flight_id).icao, lookup(edge.next_flight_id).icao
        )
    for group in groups.to_sets():
        aliases = {i for i in group if flight_index.flights_by_icao[i][0].pia}
        anchors = (group - aliases) | {known[p] for p in aliases if p in known}
        if len(anchors) > 1:
            raise ValueError(
                f"Conflicting real ICAOs in selected links: {sorted(anchors)}"
            )
        if anchors:
            result.update(dict.fromkeys(aliases, anchors.pop()))
    return result


def mapping_from_selected_candidates(
    selected_candidates: list[FlightLinkCandidate],
    flight_index: FlightIndex,
    known_mapping: Mapping[str, str] | None = None,
) -> dict[Flight, str]:
    mapping = pia_icao_mapping_from_selected_candidates(
        selected_candidates, flight_index, known_mapping
    )
    return {
        f: mapping[f.icao] for f in flight_index.get_pia_flights() if f.icao in mapping
    }


def resolve_links_with_margin(
    flight_index: FlightIndex,
    candidates: list[FlightLinkCandidate],
    use_margin_solve: bool = False,
    *,
    known_mapping: Mapping[str, str] | None = None,
    minimum_score_margin: int = MINIMUM_SCORE_MARGIN,
) -> tuple[list[FlightLinkCandidate], dict[Flight, str], pl.DataFrame]:
    """Optionally measure the optimum score lost when an assignment is banned.

    The returned edges describe the unconstrained optimum. The mapping omits
    uncertain identities. Trusted seeds are retained without an invented margin.
    """
    known = known_mapping or {}
    _validate_seeds(flight_index, known)
    if not use_margin_solve:
        selected = solve_links(flight_index, candidates, known_mapping=known)
        return (
            selected,
            mapping_from_selected_candidates(selected, flight_index, known),
            pl.DataFrame(),
        )

    margins = {}
    selected = []
    edges, domains = prepare_cover(flight_index, candidates, known, {})
    for component in split_candidates_by_component(edges, flight_index, known):
        if not component:
            continue
        chosen = solve_component(
            flight_index, component, known, {}, score_only=True, domains=domains
        )
        selected.extend(chosen)
        score = sum(e.score for e in chosen)
        assignments = pia_icao_mapping_from_selected_candidates(
            chosen, flight_index, known
        )
        for pia in assignments.keys() - known.keys():
            alternative = solve_component(
                flight_index,
                component,
                known,
                {pia: assignments[pia]},
                score_only=True,
                domains=domains,
            )
            margins[pia] = score - sum(e.score for e in alternative)
    predictions = pia_icao_mapping_from_selected_candidates(
        selected, flight_index, known
    )
    flights = flight_index.get_pia_flights()
    mapping = {
        f: predictions[f.icao]
        for f in flights
        if f.icao in predictions
        and (f.icao in known or margins[f.icao] >= minimum_score_margin)
    }
    diagnostics = pl.DataFrame(
        [
            (p, predictions.get(p), margins.get(p))
            for p in sorted({f.icao for f in flights})
        ],
        schema={"pia_icao": pl.String, "predicted_icao": pl.String, "margin": pl.Int64},
        orient="row",
    )
    return selected, mapping, diagnostics


@dataclass(frozen=True)
class Policy:
    """Thresholds in history evidence units. They are independent of CP-SAT."""

    minimum_score: float = 13
    minimum_margin: float = 4
    profile_weight: float = 0.5
    joint: bool = True
    use_registered_histories: bool = True
    use_history_anchors: bool = True

    def __post_init__(self):
        if any(
            not isfinite(v) or v < 0
            for v in (self.minimum_score, self.minimum_margin, self.profile_weight)
        ):
            raise ValueError("Evidence thresholds must be finite and nonnegative")


def registration_target(value: str, excluded: set[str]) -> str | None:
    """Exclude test callsigns and allocations corresponding to known aliases."""
    if value.strip().upper() in {"N12345", "N123AB"}:
        return None
    code = n_number_to_icao(value)
    return code if code and code not in excluded else None


def _short_history_penalty(flights: int) -> float:
    return max(0.0, -log(flights / _PRIOR_LIMIT))


def history_score(e: Evidence) -> float:
    """Compare switches, continuity repairs and airport distributions.

    Average endpoint quality over *all* switches. Simply summing agreement
    rewards unrelated planes that keep returning to the same busy airport.
    """
    n = e.switches
    missing = n - e.matches
    # A repair matters only if joining the histories reduces the total
    # number of disconnected airport pairs. Unobserved legs remain a cost.
    net = e.breaks - missing
    # A single block with one confirmed end still has a useful anchor.
    # Charge it half the extra mismatch penalty. The other end still
    # counts in full against repairs and in the average below.
    penalty = 1 if n == 2 and missing == 1 else 2 * min(4, missing)
    continuity = 6 * min(5, max(0, net)) - 7 * max(0, -net) - penalty
    if n >= 4 and not e.away_switch_airports and net <= 0:
        continuity -= 4

    endpoints = (2 * e.nearby + 1.5 * e.close + 2 * e.fast + 5 * e.recency) / n
    geography = (
        e.same_base
        + 4 * e.footprint
        + sqrt(min(e.shared_airports, 30))
        + min(4, e.away_switch_airports)
    )
    # Frequency and variety matter separately. A busy route or a long
    # history alone must not supply unlimited evidence for a match.
    routes = 12 * sqrt(min(e.route_footprint, 0.5)) + min(4, log1p(e.shared_routes))
    repeated = 5 * min(1, max(0, e.shared_airports - 1) / 6) * min(1, n / 6)
    callsign = 13 if e.recent_callsign else 5 if e.shared_callsigns else 0
    prior = (5 + min(5, max(0, n - 4))) if e.ladd else -1
    if e.shared_airports <= 1 and not e.shared_callsigns:
        prior -= 4
    delay = 2 * log1p(e.longest_hours / 72)
    if n <= 3 and not e.shared_callsigns:
        delay += 2 * log(max(e.relative_gap, 2) / 2)
    speed_penalty = min(10, 15 * max(0, e.speed_difference - 0.15))
    return (
        continuity
        + endpoints
        + geography
        + routes
        + repeated
        + callsign
        + prior
        + 1.5 * (n == 1)
        - delay
        - speed_penalty
        - log(n)
        - _short_history_penalty(e.real_flights)
    )


def _canonical_mapping(mapping: Mapping[str, str] | None) -> dict[str, str]:
    result = {}
    for alias, real in (mapping or {}).items():
        alias, real = canonical_icao(alias), canonical_icao(real)
        if result.setdefault(alias, real) != real:
            raise ValueError(f"Conflicting assignments for {alias}")
    return result


class Proposal(NamedTuple):
    score: float
    evidence: Evidence
    adjustment: float
    supporting_alias: str | None = None
    competition_adjustment: float = 0


@dataclass
class Decision:
    predicted_icao: str | None = None
    reason: str = "no_candidate"
    score: float | None = None
    margin: float | None = None
    switches: int = 0
    matches: int = 0
    shared_airports: int = 0
    shared_routes: int = 0
    shared_callsigns: int = 0
    profile_adjustment: float = 0
    joint: bool = False
    supporting_alias: str | None = None
    competition_adjustment: float = 0

    @property
    def accepted(self):
        return self.reason in {"known", "registration", "history"}


def _history_decision(
    ranking: list[Proposal],
    policy: Policy,
    *,
    joint_margin: float | None = None,
) -> Decision:
    if not ranking:
        return Decision()
    best, e, adjustment, support, competition = ranking[0]
    runner_up = max(0, ranking[1].score) if len(ranking) > 1 else 0
    margin = best - runner_up if joint_margin is None else joint_margin
    if best < policy.minimum_score:
        reason = "weak_evidence"
    elif margin <= 0 or margin < policy.minimum_margin:
        reason = "ambiguous"
    elif e.stale_timing:
        reason = "unreliable_history"
    else:
        reason = "history"
    return Decision(
        e.real,
        reason,
        best,
        margin,
        e.switches,
        e.matches,
        e.shared_airports,
        e.shared_routes,
        e.shared_callsigns,
        adjustment,
        joint_margin is not None,
        support,
        competition,
    )


class IdentitySolver:
    """Batchable inference. No labels, network requests or registry I/O by default."""

    def __init__(
        self,
        pia: pl.DataFrame,
        *,
        known_mapping: Mapping[str, str] | None = None,
        callsign_observations: pl.DataFrame | None = None,
        registration_observations: pl.DataFrame | None = None,
        excluded_icaos: set[str] | None = None,
    ):
        extra = defaultdict(set)
        if callsign_observations is not None:
            for icao, call in (
                callsign_observations.select("pia_icao", "callsign")
                .drop_nulls()
                .unique()
                .iter_rows()
            ):
                extra[canonical_icao(icao)].add(call.strip().upper())
        filed = defaultdict(set)
        routed = defaultdict(set)
        if registration_observations is not None:
            route = (
                pl.col("via_route").fill_null(False)
                if "via_route" in registration_observations
                else pl.lit(False)
            )
            for icao, registration, via_route in (
                registration_observations.select("pia_icao", "registration", route)
                .drop_nulls()
                .unique()
                .iter_rows()
            ):
                source = routed if via_route else filed
                source[canonical_icao(icao)].add(registration.strip().upper())
        self.index = HistoryIndex(canonical_flights(pia), extra)
        aliases = self.index.aliases
        if callsign_observations is not None and "day" in callsign_observations:
            dated = callsign_observations.select(
                "pia_icao",
                "callsign",
                pl.col("day").cast(pl.Date, strict=False).cast(pl.Int32),
            ).drop_nulls()
            for icao, call, day in dated.iter_rows():
                icao = canonical_icao(icao)
                call = call.strip().upper()
                if icao in aliases and call in aliases[icao].specific:
                    aliases[icao].callsign_days[call].add(day)
        self.observed = aliases.keys() | extra.keys() | filed.keys() | routed.keys()
        self.known = _canonical_mapping(known_mapping)
        excluded = {canonical_icao(i) for i in excluded_icaos or ()}
        self.excluded = self.observed | excluded | self.known.keys()
        # Trusted aliases are part of their aircraft's timeline. They may
        # also supply the only observed anchor for a different alias.
        self.seed_legs = defaultdict(list)
        for alias, real in self.known.items():
            if real in self.excluded:
                raise ValueError(f"Invalid real ICAO for {alias}")
            if alias in aliases:
                self.seed_legs[real].extend(
                    leg._replace(icao=real, ladd=True) for leg in aliases[alias].flights
                )
        self.targets = defaultdict(set)
        self.registration_sources = defaultdict(dict)
        self.blocked = set()
        self.evidence = defaultdict(list)
        self.seen = set()
        for alias in self.observed:
            if alias in self.known:
                continue
            callsigns = aliases[alias].callsigns if alias in aliases else extra[alias]
            for source, values in (
                ("callsign", callsigns),
                ("flight_plan", filed[alias]),
                ("matched_plan", routed[alias]),
            ):
                for call in values:
                    if real := registration_target(call, self.excluded):
                        self.targets[alias].add(real)
                        self.registration_sources[alias].setdefault(source, set()).add(
                            real
                        )
        # A direct observation or a strong independent history can
        # support a second alias. A route-based filing alone cannot.
        self.registered_codes = {
            real
            for i, sources in self.registration_sources.items()
            if i in aliases
            and len(self.targets[i]) == 1
            and ("flight_plan" in sources or "callsign" in sources)
            for real in self.targets[i]
        }
        self.anchor_histories: dict[str, History] = {}

    def add_batch(self, frame: pl.DataFrame):
        """Add complete ordinary histories. Splitting one ICAO can hide conflicts."""
        if frame.is_empty():
            return
        frame = canonical_flights(frame)
        ids = set(frame["icao"].unique())
        if ids & self.seen:
            raise ValueError("All observations for each ICAO must be in a single batch")
        if ids & self.excluded or ("pia" in frame and frame["pia"].any()):
            raise ValueError("Ordinary histories must exclude PIA ICAOs")
        if not self.index.aliases:
            self.seen.update(ids)
            return
        legs = prepare_history(frame)
        # Validate all trusted timelines before accumulating any evidence.
        # A caller may repair an invalid batch and submit it again.
        seeded = {}
        if anchors := ids & self.seed_legs.keys():
            rows = legs.filter(pl.col("icao").is_in(sorted(anchors)))
            for h in histories(rows):
                seeded[h.icao] = self._seeded_anchor(h.icao, h.flights)
        self.seen.update(ids)
        pairs = self.index.pairs(legs)
        for alias, targets in self.targets.items():
            if alias in self.index.aliases:
                for real in targets & ids:
                    pairs[real].add(alias)
        for real in seeded:
            pairs[real].update(self.index.aliases)
        rows = legs.filter(pl.col("icao").is_in(list(pairs.keys() - seeded.keys())))
        for h in chain(histories(rows), seeded.values()):
            if h.icao in self.registered_codes and h.valid and not h.stale_timing:
                self.anchor_histories[h.icao] = h
            for alias in pairs[h.icao] - self.known.keys():
                a = self.index.aliases[alias]
                if h.icao in self.targets.get(alias, ()) and (
                    not h.valid or histories_overlap(a, h)
                ):
                    self.blocked.add(alias)
                evidence = compare(a, h)
                if evidence is not None:
                    self.evidence[alias].append(evidence)
                    if (
                        not evidence.stale_timing
                        and evidence.shared_routes
                        and evidence.shared_airports >= 3
                        and 2 * evidence.matches >= evidence.switches
                        and history_score(evidence) >= _MIN_ANCHOR_SCORE
                    ):
                        self.anchor_histories[h.icao] = h

    def _seeded_anchor(self, real, flights):
        anchor = History(sorted(self.seed_legs[real] + flights, key=lambda f: f.start))
        if not anchor.valid:
            raise ValueError(f"Overlapping observations in trusted history for {real}")
        return anchor

    def supported(self, e: Evidence) -> bool:
        """Require continuity or repeated, exclusive callsign and route evidence."""
        if 2 * e.matches >= e.switches:
            return True
        # A missing leg may explain an airport change. The evidence must
        # survive comparison with every address, even in a later batch.
        call = e.persistent_callsign
        return (
            call is not None
            and e.switches <= 2
            and e.shared_routes >= 3
            and self.index.by_callsign.get(call) == {e.pia}
            and self.index.ordinary_by_callsign.get(call) == {e.real}
        )

    def _rank(
        self,
        alias: str,
        policy: Policy,
        profiles: Mapping[str, Profile],
        absent_anchors: list[History],
        forbidden: str | None,
    ) -> list[Proposal]:
        candidates = list(self.evidence.get(alias, ()))
        if alias in self.index.aliases:
            for anchor in absent_anchors:
                e = compare(self.index.aliases[alias], anchor)
                if e:
                    candidates.append(e)
        scored = [
            (e, history_score(e))
            for e in candidates
            if e.real != forbidden and self.supported(e)
        ]
        if not scored:
            return []

        # Count plausible histories across *all* batches, before using equipment.
        # A single shared route is less distinctive if many plausible aircraft
        # also fly one of the alias's routes. Do not discount recurring callsigns
        # or multiple distinct shared routes on that basis.
        viable = [e for e, score in scored if score >= 0 and not e.stale_timing]
        route_count = sum(e.shared_routes > 0 for e in viable)
        route_discount = 0.5 * log(max(1, route_count))
        breadth = max(1, min(_PRIOR_LIMIT, len(self.seen)))
        scarcity = max(0.0, log(breadth / max(1, len(viable))))
        sustained = self.index.aliases[alias].sustained
        ranking = []
        for e, score in scored:
            competition = 0.0
            if not e.shared_callsigns:
                if e.shared_routes == 1:
                    competition = -route_discount
                elif sustained and e.switches == 1 and e.shared_airports == 1:
                    # One meeting already pays a four-point geography penalty.
                    # For a long alias, use the scarcity of feasible alternatives
                    # in place of a second penalty for a short ordinary history.
                    # A brief observation window cannot establish that scarcity.
                    competition = _short_history_penalty(e.real_flights) + scarcity
            adjustment = policy.profile_weight * compatibility(
                profiles.get(alias), profiles.get(e.real)
            )
            ranking.append(
                Proposal(
                    score + adjustment + competition,
                    e,
                    adjustment,
                    competition_adjustment=competition,
                )
            )
        return sorted(ranking, key=lambda p: (-p.score, p.evidence.real))

    def profile_candidates(self, minimum_score: float = 4) -> set[str]:
        """Select equipment samples using the same unprofiled scores as inference."""
        ids = set(self.index.aliases)
        policy = Policy()
        for alias in self.evidence:
            ids.update(
                p.evidence.real
                for p in self._rank(alias, policy, {}, [], None)
                if p.score >= minimum_score
            )
        return ids

    def _decide(
        self,
        alias: str,
        ranking: list[Proposal],
        policy: Policy,
        forbidden: str | None,
    ) -> Decision:
        if alias in self.known:
            return Decision(self.known[alias], "known")
        if alias in self.index.aliases and not self.index.aliases[alias].valid:
            return Decision(reason="invalid_history")
        targets = self.targets.get(alias, set())
        if forbidden in targets:
            return Decision(reason="forbidden_registration")
        if len(targets) == 1 and alias in self.blocked:
            return Decision(reason="registration_overlap")
        decision = _history_decision(ranking, policy)
        if len(targets) > 1:
            # A stray broadcast cannot prove or disprove an identity.
            # Require a separate, unambiguous history result corroborated
            # by a broadcast and at least two observed airport transitions.
            # A filed plan agreeing with that result is corroboration. Any
            # opposing filed registration still vetoes the assignment.
            sources = self.registration_sources[alias]
            if (
                decision.accepted
                and decision.predicted_icao in sources.get("callsign", ())
                and decision.matches >= 2
                and decision.shared_airports >= 3
                and all(
                    codes == {decision.predicted_icao}
                    for source, codes in sources.items()
                    if source != "callsign"
                )
            ):
                return decision
            return Decision(reason="conflicting_registrations")
        if targets:
            direct = next(iter(targets))
            if decision.accepted and decision.predicted_icao != direct:
                return Decision(reason="conflicting_sources")
            if decision.predicted_icao == direct:
                decision.reason = "registration"
            else:
                return Decision(direct, "registration")
        return decision

    def _resolve_competition(
        self,
        choices: dict[str, Decision],
        rankings: dict[str, list[Proposal]],
        policy: Policy,
    ) -> None:
        """Only compete on history. A contradiction in direct evidence stays unresolved."""
        aliases = self.index.aliases

        def overlap(a, b):
            return histories_overlap(aliases[a], aliases[b])

        pinned = defaultdict(list)
        for i, choice in choices.items():
            if choice.reason in {"known", "registration"} and i in aliases:
                pinned[choice.predicted_icao].append(i)
        # Two mutually inconsistent registrations cannot establish a fixed
        # constraint. The final overlap check will reject their collision.
        for real, occupants in pinned.items():
            if any(overlap(a, b) for a, b in combinations(occupants, 2)):
                pinned[real] = [i for i in occupants if i in self.known]

        # The outside option must preserve the standalone score cutoff.
        # A proposal worth < minimum_score cannot win by minimum_margin,
        # even when no competing alias wants the same aircraft.
        floor = max(0.0, policy.minimum_score - policy.minimum_margin)
        gains = {}
        for i, options in rankings.items():
            if not options or i in self.known or self.targets.get(i):
                continue
            free = [
                p
                for p in options
                if not any(overlap(i, k) for k in pinned.get(p.evidence.real, ()))
            ]
            if len(free) < len(options):
                updated = _history_decision(free, policy)
                if choices[i].accepted and not updated.accepted:
                    choices[i].reason = "alias_overlap"
                    choices[i].margin = None
                else:
                    choices[i] = updated
                choices[i].joint = True
            # Suspect timing cannot win an identity, but dropping that
            # candidate would make its closest rival look more certain.
            # It can only raise the value of abstaining for this alias.
            outside = max(
                floor,
                next((p.score for p in free if p.evidence.stale_timing), 0.0),
            )
            gains[i] = {
                p.evidence.real: p.score - outside
                for p in free
                if not p.evidence.stale_timing and p.score >= outside
            }

        for i, (real, margin) in joint_margins(gains, overlap).items():
            if real is None:
                if choices[i].accepted:
                    choices[i].reason = "alias_overlap"
                # Removing a losing proposal costs nothing at the optimum.
                choices[i].margin = margin
                choices[i].joint = True
                continue
            selected = next(p for p in rankings[i] if p.evidence.real == real)
            choices[i] = _history_decision([selected], policy, joint_margin=margin)

    def _reject_overlaps(self, choices: dict[str, Decision]) -> None:
        by_real = defaultdict(list)
        for alias, choice in choices.items():
            if choice.accepted and alias in self.index.aliases:
                by_real[choice.predicted_icao].append(alias)
        # Two mutually inconsistent candidates cannot confirm one another.
        # Prefer trusted constraints, then direct broadcasts. Equal evidence
        # from overlapping aliases is ambiguous, so withhold both.
        priority = {"known": 2, "registration": 1, "history": 0}
        conflicts = set()
        for aliases in by_real.values():
            for a, b in combinations(aliases, 2):
                if not histories_overlap(self.index.aliases[a], self.index.aliases[b]):
                    continue
                left, right = priority[choices[a].reason], priority[choices[b].reason]
                if left == right == 2:
                    raise ValueError(f"Overlapping known aliases: {a}, {b}")
                if left <= right:
                    conflicts.add(a)
                if left >= right:
                    conflicts.add(b)
        for alias in conflicts:
            choices[alias].reason = "alias_overlap"

    def _rotation_anchors(
        self, choices: dict[str, Decision], policy: Policy, disabled: set[str]
    ) -> tuple[dict[str, list[History]], set[str]]:
        """Select independently supported anchors before proposing any extensions."""
        aliases = self.index.aliases
        pinned = {
            i: replace(d) for i, d in choices.items() if d.accepted and i in aliases
        }
        self._reject_overlaps(pinned)
        minimum = policy.minimum_score + policy.minimum_margin
        registered = defaultdict(list)
        inferred = defaultdict(list)
        for i, d in pinned.items():
            r = d.predicted_icao
            if (
                i in disabled
                or r not in self.anchor_histories
                or aliases[i].stale_timing
            ):
                continue
            if d.reason == "registration" and policy.use_registered_histories:
                sources = self.registration_sources[i]
                corroborated = (
                    "callsign" in sources
                    and d.score is not None
                    and d.score >= minimum
                    and d.margin is not None
                    and d.margin >= policy.minimum_margin
                    and d.matches >= 2
                    and d.shared_routes >= 2
                )
                if "flight_plan" in sources or corroborated:
                    registered[r].append(aliases[i])
            elif (
                d.reason == "history"
                and policy.use_history_anchors
                and not self.targets.get(i)
                and d.score - d.profile_adjustment >= _MIN_ANCHOR_SCORE
                and d.score >= minimum + policy.minimum_margin
                and d.margin >= 2 * policy.minimum_margin
                and d.profile_adjustment >= 0
                and d.matches
                and d.shared_airports >= 3
                and d.shared_routes
            ):
                inferred[r].append(aliases[i])

        # Never change a directly supported timeline by adding predictions.
        # An inferred anchor cannot be the child of another inferred anchor.
        independent = set()
        for r, group in inferred.items():
            if r not in registered:
                registered[r] = group
                independent.update(h.icao for h in group)
        return registered, independent

    def _use_rotations(
        self,
        choices: dict[str, Decision],
        rankings: dict[str, list[Proposal]],
        policy: Policy,
        profiles: Mapping[str, Profile],
        forbidden: Mapping[str, str],
        disabled: set[str],
    ) -> dict[str, str]:
        """Extend rankings and return every alias used in the combined timelines."""
        aliases = self.index.aliases
        groups, inferred = self._rotation_anchors(choices, policy, disabled)
        if not groups:
            return {}
        minimum = policy.minimum_score + policy.minimum_margin
        by_route = defaultdict(set)
        anchors = {}
        required = {}
        for r, group in groups.items():
            anchors[r] = combined_history(self.anchor_histories[r], group)
            for h in group:
                for route in h.routes:
                    by_route[route].add(r)

        for i, alias in aliases.items():
            if not alias.valid or i in self.known or self.targets.get(i):
                continue
            shared = Counter(r for key in alias.routes for r in by_route.get(key, ()))
            extra = {}
            for real, count in shared.items():
                if real == forbidden.get(i) or count < 2:
                    continue
                combined = anchors[real]
                merged = compare(alias, combined)
                if (
                    not merged
                    or merged.stale_timing
                    or merged.matches != merged.switches
                ):
                    continue
                for other in sorted(adjacent_aliases(alias, combined)):
                    # The combined history may corroborate a lone handoff
                    # between two addresses using changing flight numbers.
                    # It passed the all-boundaries-matched test above.
                    direct = compare(
                        alias,
                        aliases[other],
                        corroborated_switch=merged.switches > 1,
                    )
                    if (
                        not direct
                        or direct.shared_routes < 2
                        or direct.matches != direct.switches
                    ):
                        continue
                    adjustment = policy.profile_weight * compatibility(
                        profiles.get(i), profiles.get(other)
                    )
                    if adjustment < 0:
                        continue
                    # The weaker of the two comparisons sets the score.
                    score = (
                        min(
                            history_score(merged),
                            history_score(replace(direct, ladd=True)),
                        )
                        + adjustment
                    )
                    threshold = minimum
                    if other in inferred:
                        # A second hypothesis cannot overturn a strong
                        # first-hand match or support its own parent.
                        if choices[i].accepted and choices[i].score >= minimum:
                            continue
                        threshold += policy.minimum_margin
                    if score >= threshold and (
                        real not in extra or score > extra[real].score
                    ):
                        extra[real] = Proposal(score, merged, adjustment, other)
            if not extra:
                continue
            # Compare distinct identities. Two observations of the same
            # aircraft are never competitors for the confidence margin.
            for p in rankings[i]:
                r = p.evidence.real
                if r not in extra or p.score >= extra[r].score:
                    extra[r] = p
            # Even a runner-up can affect a margin or another alias's choice.
            for real, proposal in extra.items():
                if proposal.supporting_alias:
                    for h in groups[real]:
                        required[h.icao] = real
            rankings[i] = sorted(
                extra.values(), key=lambda p: (-p.score, p.evidence.real)
            )
            choices[i] = _history_decision(rankings[i], policy)
        return required

    def resolve(
        self,
        policy: Policy | None = None,
        profiles: Mapping[str, Profile] | None = None,
        *,
        forbidden_mapping: Mapping[str, str] | None = None,
    ) -> pl.DataFrame:
        """Return a row for each observed address, including every abstention."""
        policy = policy or Policy()
        forbidden = _canonical_mapping(forbidden_mapping)
        profiles = {canonical_icao(i): p for i, p in (profiles or {}).items()}
        if any(forbidden.get(p) == r for p, r in self.known.items()):
            raise ValueError("A known mapping is also forbidden")
        absent_anchors = [
            self._seeded_anchor(r, [])
            for r in sorted(self.seed_legs.keys() - self.seen)
        ]
        ordinary = {
            i: self._rank(i, policy, profiles, absent_anchors, forbidden.get(i))
            for i in sorted(self.observed)
        }
        disabled = set()
        while True:
            # Rotation proposals replace whole rankings. Preserve the ordinary
            # ones so a displaced alias cannot affect a score or a margin.
            rankings = ordinary.copy()
            choices = {
                i: self._decide(i, ranking, policy, forbidden.get(i))
                for i, ranking in rankings.items()
            }
            required = {}
            if self.anchor_histories and (
                policy.use_registered_histories or policy.use_history_anchors
            ):
                required = self._use_rotations(
                    choices, rankings, policy, profiles, forbidden, disabled
                )
            if policy.joint:
                self._resolve_competition(choices, rankings, policy)
            self._reject_overlaps(choices)
            # The adjacent alias may survive while an earlier contributor
            # to its timeline is lost. Rebuild without all displaced anchors.
            # Each retry permanently removes at least one from this solve.
            lost = {
                i
                for i, real in required.items()
                if not choices[i].accepted
                or choices[i].predicted_icao != real
                or choices[i].supporting_alias
            }
            if not lost:
                break
            disabled.update(lost)
        return pl.DataFrame(
            [
                {
                    "pia_icao": i,
                    **vars(d),
                    "accepted": d.accepted,
                    "registration_candidates": len(self.targets.get(i, ())),
                    "registration_source": "+".join(
                        sorted(self.registration_sources.get(i, ()))
                    )
                    or None,
                }
                for i, d in choices.items()
            ],
            schema={
                "pia_icao": pl.String,
                "predicted_icao": pl.String,
                "reason": pl.String,
                "score": pl.Float64,
                "margin": pl.Float64,
                "switches": pl.Int64,
                "matches": pl.Int64,
                "shared_airports": pl.Int64,
                "shared_routes": pl.Int64,
                "shared_callsigns": pl.Int64,
                "profile_adjustment": pl.Float64,
                "joint": pl.Boolean,
                "supporting_alias": pl.String,
                "competition_adjustment": pl.Float64,
                "accepted": pl.Boolean,
                "registration_candidates": pl.Int64,
                "registration_source": pl.String,
            },
        )
