"""Resolve PIA addresses from aircraft histories or a supplied link graph.

IdentitySolver ranks observable address changes across noisy, incomplete
flight histories. The lower-level solve_links API requires one complete
chronological path per inferred aircraft and supports exact score margins.
"""

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import replace
from datetime import date, datetime
from functools import cached_property
from itertools import chain, combinations
from math import log
from pathlib import Path

import networkx as nx
import polars as pl

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, FlightIndex
from pia.airframes import (
    certificate_changes,
    certificate_renewals,
    connects_change,
    filing_changes,
)
from pia.altimetry import Altitudes
from pia.anchors import (
    MIN_ANCHOR_SCORE,
    Confirmations,
    retain,
    unsupported,
    withdraw_unsupported,
)
from pia.assignment import joint_margins
from pia.bridges import history_bridges
from pia.corroboration import Corroboration
from pia.equipment import Profile, compatibility
from pia.excursions import boundary_heights, local_circuits, sequence_trips
from pia.graph import FlightLinkCandidate
from pia.handoffs import (
    airborne_change,
    callsign_change,
    parked_change,
    parking_candidate,
    repeated_parking,
    shared_departure,
)
from pia.history import (
    Evidence,
    History,
    HistoryIndex,
    Leg,
    adjacent_aliases,
    canonical_flights,
    canonical_icao,
    combined_history,
    compare,
    disconnected_histories,
    histories,
    histories_overlap,
    prepare_history,
)
from pia.history_model import (
    UNSUPPORTED_CHANGES,
    Assessment,
    HistoryModel,
    ModelPair,
    context,
    observed_change,
    repeated_endpoint,
)
from pia.history_review import (
    HistoryReview,
    competing_history,
    confident_match,
    different_route_speeds,
    incomplete_history,
    isolated_change,
    repeated_base,
    separate_sites,
    short_rotorcraft_history,
)
from pia.overlaps import (
    common_service,
    identity_matches,
    landing_queries,
    overlap_links,
    possible_common_service,
    relay_candidates,
)
from pia.path_cover import prepare_cover, solve_component
from pia.plan_links import filed_successors
from pia.rebroadcasts import neighbors
from pia.registration_days import (
    certificate_broadcasts,
    conflicting_identity,
    registration_target,
    transmitted_registrations,
)
from pia.registration_spans import registration_spans
from pia.relocations import Relocations
from pia.renewals import certificate_return, concurrent_user, renewal_candidate
from pia.route_gaps import RouteGaps
from pia.scoring import (
    PRIOR_LIMIT,
    Decision,
    Policy,
    Proposal,
    history_score,
    short_history_penalty,
)
from pia.self_callsigns import corrections, corroborated_prefix
from pia.sequences import sequence_matches
from pia.track_conflicts import TrackConflicts
from pia.transfers import RegistrationPeriods
from pia.typed_changes import AircraftTypes
from pia.visits import Visit, remote_visit

MINIMUM_SCORE_MARGIN = 1000
_PERIOD_CHECKS = {"history", "model_history", "service_change"}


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


def _canonical_mapping(mapping: Mapping[str, str] | None) -> dict[str, str]:
    result = {}
    for alias, real in (mapping or {}).items():
        alias, real = canonical_icao(alias), canonical_icao(real)
        if result.setdefault(alias, real) != real:
            raise ValueError(f"Conflicting assignments for {alias}")
    return result


class IdentitySolver:
    """Batchable inference. No labels, network requests or registry I/O by default.

    Use missing_flight_days for known gaps in the whole UTC flight feed.
    A day with any observed departure cannot count as missing. Leave
    the collection empty for sampled or individual aircraft histories.
    """

    _assessment_cache: tuple[HistoryModel, dict[str, Assessment]] | None = None

    def __init__(
        self,
        pia: pl.DataFrame,
        *,
        known_mapping: Mapping[str, str] | None = None,
        callsign_observations: pl.DataFrame | None = None,
        registration_observations: pl.DataFrame | None = None,
        aircraft_register: pl.DataFrame | None = None,
        filing_links: pl.DataFrame | None = None,
        aircraft_types: pl.DataFrame | None = None,
        altitude_observations: pl.DataFrame | None = None,
        lower_altitude_observations: pl.DataFrame | None = None,
        handoff_traces: Path | None = None,
        history_model: HistoryModel | None = None,
        collect_model_pairs: bool = False,
        excluded_icaos: set[str] | None = None,
        missing_flight_days: Collection[date] = (),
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
        self._filing_dates: dict[tuple[str, str], set[int]] = defaultdict(set)
        if registration_observations is not None:
            route = (
                pl.col("via_route").fill_null(False)
                if "via_route" in registration_observations
                else pl.lit(False)
            )
            day = (
                pl.col("day").cast(pl.Date, strict=False).cast(pl.Int32)
                if handoff_traces and "day" in registration_observations
                else pl.lit(None)
            )
            for icao, registration, via_route, stamp in (
                registration_observations.select(
                    "pia_icao", "registration", route, day.alias("day")
                )
                .drop_nulls(["pia_icao", "registration"])
                .unique()
                .iter_rows()
            ):
                source = routed if via_route else filed
                i = canonical_icao(icao)
                registration = registration.strip().upper()
                source[i].add(registration)
                if (
                    not via_route
                    and stamp is not None
                    and (j := n_number_to_icao(registration))
                ):
                    self._filing_dates[i, j].add(stamp)
        pia = canonical_flights(pia)
        self.index = HistoryIndex(pia, extra)
        self._missing_days: set[int] = set()
        for day in missing_flight_days:
            if not isinstance(day, date) or isinstance(day, datetime):
                raise TypeError("Expected UTC dates for missing flight days")
            self._missing_days.add((day - date(1970, 1, 1)).days)
        self._record_departures(pia)
        self.heights = boundary_heights(pia)
        self.circuits: list[tuple[Evidence, tuple[Leg, Leg, Leg]]] = []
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
        self.disconnected_filings = set()
        self.overlapping_targets = defaultdict(set)
        # A timeline that rejected a registration can still explain an
        # in-flight address change. Keep it out of the set of anchors.
        self.overlap_histories: dict[str, History] = {}
        self._overlap_candidates = defaultdict(set)
        self._landing_queries = landing_queries(aliases) if handoff_traces else None
        self.evidence = defaultdict(list)
        self.model_changes: dict[tuple[str, str], str] = {}
        self.repeated_endpoints: set[tuple[str, str]] = set()
        self.model_pairs: list[ModelPair] | None = (
            []
            if collect_model_pairs or (history_model and history_model.extended)
            else None
        )
        self._gaps = RouteGaps()
        self._conflicting_ordinary: set[str] = set()
        self._other_broadcasters: set[str] = set()
        registration_calls = {}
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
                        if source == "callsign":
                            registration_calls[call.strip().upper()] = real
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
            and i not in self.mixed_categories
            and len(self.targets[i]) == 1
            and ("flight_plan" in sources or "callsign" in sources)
            for real in self.targets[i]
        }
        # Use the original rows before duplicate flights are coalesced.
        # An undated report can contradict a call but it cannot confirm one.
        eligible = {
            i
            for i, sources in self.registration_sources.items()
            if "callsign" in sources
        }
        self._repeated_callsigns: set[tuple[str, str]] = set()
        self._certificate_calls: set[tuple[str, str]] = set()
        if eligible:
            dates = transmitted_registrations(
                pia,
                callsign_observations,
                eligible,
                self.excluded,
                require_flights=False,
            )
            self._repeated_callsigns = {
                (i, j)
                for i, targets in dates.items()
                for j, days in targets.items()
                if len(days) >= 2
            }
            if aircraft_register is not None:
                self._certificate_calls = certificate_broadcasts(
                    aliases,
                    dates,
                    aircraft_register,
                    single_flights=set(pia.filter(pl.col("icao").is_unique())["icao"]),
                )
        self._registration_calls = registration_calls
        self.repeated_broadcasts = self._repeated_broadcasts(callsign_observations)
        self.changes = {}
        self.filing_changes = {}
        self.renewals = {}
        self.simultaneous_users: dict[str, set[str]] = defaultdict(set)
        self.renewal_candidates: list[Evidence] = []
        self.renewed_routes: list[tuple[Evidence, History]] = []
        self._periods = None
        self._types = None
        self._moves = None
        claims = set(registration_calls.values())
        if aircraft_types is not None:
            if aircraft_register is None:
                raise ValueError("Aircraft type reports require an aircraft register")
            self._types = AircraftTypes(aircraft_types, self.index)
            claims.update(self._types.trips)
        if aircraft_register is not None:
            self._periods = RegistrationPeriods(aircraft_register, claims)
            if (
                handoff_traces is not None
                and "certificate_issue_date" in aircraft_register
            ):
                self._moves = Relocations(self.index, aircraft_register, handoff_traces)
            witnesses = {
                i: next(iter(self.targets[i]))
                for i, sources in self.registration_sources.items()
                if i in aliases
                and aliases[i].changing_designators
                and {"flight_plan", "callsign"} <= sources.keys()
                and len(self.targets[i]) == 1
            }
            self.changes = certificate_changes(aliases, witnesses, aircraft_register)
            self.renewals = certificate_renewals(aliases, aircraft_register)
            filed_codes = {
                real
                for i, sources in self.registration_sources.items()
                if i in aliases and len(self.targets[i]) == 1
                for real in sources.get("matched_plan", ())
            }
            self.filing_changes = filing_changes(aircraft_register, filed_codes)
        self._change_histories: dict[str, History] = {}
        self.corrections = corrections(aliases, callsign_observations)
        self._prior_histories: dict[str, History] = {}
        self.spans = registration_spans(
            aliases,
            {
                i: codes
                for i, codes in self.targets.items()
                if i in aliases
                and len(codes) > 1
                and self.registration_sources[i].keys() == {"callsign", "flight_plan"}
            },
            callsign_observations,
            registration_observations,
        )
        # Keep these ordinary timelines for conflict checks even when the
        # corresponding broadcast can't win the standalone score.
        self.registered_codes.update(self.repeated_broadcasts.values())
        # Two separately matched filings may corroborate a stop between
        # the ordinary history and one of those aliases.
        routed_counts = Counter(
            next(iter(codes))
            for i, codes in self.targets.items()
            if i in aliases
            and len(codes) == 1
            and "matched_plan" in self.registration_sources[i]
        )
        self.registered_codes.update(r for r, n in routed_counts.items() if n >= 2)
        self.filing_links = filing_links
        self.altitudes = (
            Altitudes(altitude_observations)
            if altitude_observations is not None
            else None
        )
        self.lower_altitudes = None
        if lower_altitude_observations is not None and self.registered_codes:
            # Only direct registrations can establish a paired fleet change.
            relevant = sorted(aliases.keys() | self.registered_codes)
            self.lower_altitudes = Altitudes(
                lower_altitude_observations.filter(
                    pl.col("icao").str.to_lowercase().is_in(relevant)
                )
            )
        self.history_model = history_model
        self.handoff_traces = handoff_traces
        self._tracks = (
            TrackConflicts(handoff_traces, aliases) if handoff_traces else None
        )
        self._airborne: dict[str, Evidence | None] = {}
        self._departures: dict[str, tuple[Evidence, Leg]] = {}
        self._parking: dict[str, list[tuple[Evidence, History]]] = defaultdict(list)
        self._parking_checks: dict[tuple[str, str], bool] = {}
        self.anchor_histories: dict[str, History] = {}
        self._separate_sites: set[tuple[str, str]] = set()
        self._different_speeds: set[tuple[str, str]] = set()
        self.visits: list[Visit] = []

    def _repeated_broadcasts(self, observations: pl.DataFrame | None) -> dict[str, str]:
        """Find registrations repeated around a single-day discrepancy.

        Count actual flight dates, never the number of messages. Additional
        broadcasts can disqualify a discrepancy as isolated. An undated
        contrary broadcast or a change at either end remains unresolved.
        """
        candidates = {
            i
            for i, codes in self.targets.items()
            if len(codes) > 1
            and i in self.index.aliases
            and "callsign" in self.registration_sources[i]
        }
        if not candidates:
            return {}
        extra = defaultdict(lambda: defaultdict(set))
        if observations is not None:
            day = (
                pl.col("day").cast(pl.Date, strict=False).cast(pl.Int32)
                if "day" in observations
                else pl.lit(None)
            )
            for i, call, date in (
                observations.select("pia_icao", "callsign", day)
                .drop_nulls(["pia_icao", "callsign"])
                .iter_rows()
            ):
                i = canonical_icao(i)
                if i in candidates and (r := registration_target(call, self.excluded)):
                    extra[i][r].add(date)
        result = {}
        for i in candidates:
            dates = defaultdict(set)
            for f in self.index.aliases[i].flights:
                if real := registration_target(f.callsign, self.excluded):
                    dates[real].add(f.start // 86_400_000)
            for real, days in dates.items():
                if len(days) < 3:
                    continue
                contrary = {
                    (other, day)
                    for votes in (dates, extra[i])
                    for other, when in votes.items()
                    if other != real
                    for day in when
                }
                if not contrary or (
                    len(contrary) == 1
                    and all(
                        d is not None and min(days) < d < max(days) for _, d in contrary
                    )
                ):
                    result[i] = real
        return result

    @cached_property
    def mixed_categories(self) -> set[str]:
        """Keep these aliases in the exclusivity checks but out of the rankings.

        A registration can be accurate for one part of a mixed history.
        Neither the majority category nor that registration can identify
        the other flights.
        """
        return {i for i, h in self.index.aliases.items() if h.mixed_categories}

    @cached_property
    def _successors(self):
        return filed_successors(self.filing_links, self.index.aliases)

    def _check_registration_calls(self, legs: pl.DataFrame) -> None:
        # Registration callsigns do not enter the service-number index.
        # Check even aircraft that have no plausible route match. The
        # named address might appear in a later batch, so defer the
        # missing-history test until conservative selection.
        if not self._registration_calls:
            return
        observed = (
            legs.select("icao", "callsign", "start")
            .filter(pl.col("callsign").is_in(sorted(self._registration_calls)))
            .group_by("icao", "callsign")
            .agg((pl.col("start") // 86_400_000).n_unique().alias("days"))
        )
        certificates = {j for _, j in self._certificate_calls}
        for code, call, days in observed.iter_rows():
            target = self._registration_calls[call]
            if target != code and (days >= 2 or target in certificates):
                self._other_broadcasters.add(target)

    def _record_departures(self, frame: pl.DataFrame) -> None:
        if self._missing_days and not frame.is_empty():
            observed = frame["takeoff_time"].dt.epoch("ms") // 86_400_000
            self._missing_days.difference_update(observed.unique())

    def _check_rivals(self, alias: History) -> bool:
        return (
            bool(self.renewals)
            and len(alias.flights) >= 20
            and len(alias.specific) == 1
        )

    @cached_property
    def _overlap_calls(self) -> set[str]:
        """Retain all users of a flight ID needed to check a failed comparison."""
        calls = set()
        for a in self.index.aliases.values():
            if self._check_rivals(a) or (
                self.handoff_traces is not None and possible_common_service(a)
            ):
                calls.update(a.specific)
        return calls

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
            if self._registration_calls:
                self._check_registration_calls(prepare_history(frame))
            self._record_departures(frame)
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
        self._record_departures(frame)
        self.seen.update(ids)
        self._airborne.clear()
        self._assessment_cache = None
        self._check_registration_calls(legs)
        if self._periods is not None:
            self._periods.observe(legs, ids)
        pairs = self.index.pairs(legs)
        for alias, targets in self.targets.items():
            if alias in self.index.aliases:
                for real in targets & ids:
                    pairs[real].add(alias)
        for real in seeded:
            pairs[real].update(self.index.aliases)
        # Keep the wider route search separate from the existing rankings
        # and anchors. Only a model trained on these alternatives sees them.
        routes = (
            self.index.route_pairs(legs, users=self._gaps.users)
            if self.model_pairs is not None
            else {}
        )
        relays = (
            relay_candidates(self._landing_queries, legs)
            if self._landing_queries is not None
            else {}
        )
        needed = (pairs.keys() | routes.keys() | relays.keys()) - seeded.keys()
        previous = {c.previous for c in self.changes.values()}
        previous.update(c.previous for c in self.filing_changes.values())
        previous.update(self.filing_changes)
        rows = legs.filter(pl.col("icao").is_in(list(needed)))
        rows = self.index.comparison_rows(
            rows,
            pairs,
            routes,
            retain=(
                previous
                | self.registered_codes
                | relays.keys()
                | set(chain.from_iterable(self.targets.values()))
            ),
            overlap_calls=self._overlap_calls,
        )
        for h in chain(histories(rows), seeded.values()):
            if h.icao not in seeded and conflicting_identity(h, self.excluded):
                self._conflicting_ordinary.add(h.icao)
            if self._tracks is not None:
                self._tracks.observe(h)
            if h.icao in relays and h.icao not in seeded:
                for alias in relays[h.icao] - self.known.keys():
                    if histories_overlap(self.index.aliases[alias], h):
                        self._overlap_candidates[alias].add(h.icao)
                        self.overlap_histories[h.icao] = h
            if h.icao in previous and h.icao not in seeded:
                self._change_histories[h.icao] = h
            if h.icao in self.registered_codes and h.valid and not h.stale_timing:
                self.anchor_histories[h.icao] = h
            standard = pairs[h.icao]
            for alias in (
                (standard | routes.get(h.icao, set()))
                - self.known.keys()
                - self.mixed_categories
            ):
                a = self.index.aliases[alias]
                if h.icao in self.targets.get(alias, ()):
                    if not h.valid:
                        self.blocked.add(alias)
                    elif histories_overlap(a, h):
                        self.blocked.add(alias)
                        self.overlapping_targets[alias].add(h.icao)
                        if self.handoff_traces is not None:
                            self.overlap_histories[h.icao] = h
                    elif (
                        self.registration_sources[alias].keys() == {"matched_plan"}
                        or (
                            self.registration_sources[alias].keys() == {"callsign"}
                            and self.corrections.shortened.get(alias) == h.icao
                        )
                    ) and disconnected_histories(a, h):
                        # A route can identify the correct flight even if
                        # the filer reused another aircraft's registration.
                        self.disconnected_filings.add(alias)
                evidence = compare(a, h)
                if (
                    evidence is None
                    and h.icao not in seeded
                    and self._check_rivals(a)
                    and concurrent_user(a, h)
                ):
                    self.simultaneous_users[alias].add(h.icao)
                if (
                    evidence is None
                    and self.handoff_traces is not None
                    and h.icao not in seeded
                    and not self.targets.get(alias)
                    and common_service(a, h)
                ):
                    self._overlap_candidates[alias].add(h.icao)
                    self.overlap_histories[h.icao] = h
                if evidence is not None:
                    if self._types is not None and h.icao not in seeded:
                        self._types.observe(a, h, evidence)
                    if self._moves is not None and h.icao not in seeded:
                        self._moves.observe(a, h, evidence)
                    if self.model_pairs is not None and (
                        alias in standard
                        or (evidence.switches <= 2 and evidence.shared_routes >= 3)
                    ):
                        self.model_pairs.append(ModelPair(evidence, context(a, h)))
                        if h.icao not in seeded and not self.targets.get(alias):
                            self._gaps.observe(a, h, evidence)
                        if repeated_endpoint(a, h, evidence):
                            self.repeated_endpoints.add((alias, h.icao))
                        if change := observed_change(a, h, evidence):
                            self.model_changes[alias, h.icao] = change
                            if (
                                change not in UNSUPPORTED_CHANGES
                                and alias in self.corrections.previous.values()
                            ):
                                self._prior_histories[h.icao] = h
                    if alias not in standard:
                        continue
                    self.evidence[alias].append(evidence)
                    # A weak ordinary candidate can later win with profile
                    # evidence. Check while its positions are still available.
                    if repeated_base(evidence) and separate_sites(a, h):
                        self._separate_sites.add((alias, h.icao))
                    if different_route_speeds(evidence, a, h):
                        self._different_speeds.add((alias, h.icao))
                    if (
                        self.handoff_traces
                        and evidence.recent_callsign
                        and h.icao not in seeded
                        and (before := shared_departure(a, h, evidence))
                    ):
                        # A second user of the same call vetoes both choices
                        # when the complete index is checked in resolve().
                        self._departures[alias] = evidence, before
                    if (
                        self.handoff_traces
                        and evidence.shared_callsigns
                        and h.icao not in seeded
                        and parking_candidate(a, h, evidence)
                    ):
                        self._parking[alias].append((evidence, h))
                    if h.icao in self.renewals and h.icao not in seeded:
                        dates = self.renewals[h.icao]
                        if certificate_return(a, h, evidence, dates):
                            self.renewed_routes.append((evidence, h))
                        if renewal_candidate(a, h, evidence, dates):
                            self.renewal_candidates.append(evidence)
                    if visit := remote_visit(a, h, evidence):
                        self.visits.append(visit)
                    if (
                        self.heights
                        and self.altitudes is not None
                        and h.icao not in seeded
                        and evidence.switches == 4
                        and (circuits := local_circuits(a, h, evidence))
                    ):
                        self.circuits.append((evidence, circuits))
                    if retain(evidence, history_score(evidence)) or (
                        alias in self._successors and evidence.shared_routes >= 5
                    ):
                        self.anchor_histories[h.icao] = h
        if self.heights and self.altitudes is not None:
            anchors = {
                i
                for i in ids & self.anchor_histories.keys()
                if self.anchor_histories[i].category in {"A2", "A3"}
            }
            anchors.update(e.real for e, _ in self.circuits if e.real in ids)
            if anchors:
                rows = frame.filter(pl.col("icao").is_in(sorted(anchors)))
                self.heights.update(boundary_heights(rows))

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

    def _ordinary_users(self, e: Evidence) -> int:
        """Count users of the rarest number that survived the series checks."""
        users = self.index.ordinary_by_callsign
        return min((len(users.get(c, ())) for c in e.matched_callsigns), default=0)

    def _verified_parking(self, e: Evidence) -> bool:
        """Require one eligible pair and repeated direct tracks on each side."""
        candidates = self._parking.get(e.pia, ())
        if len(candidates) != 1 or candidates[0][0].real != e.real:
            return False
        # Later batches may add a rival. Recheck uniqueness on each call
        # and cache only the raw observations for this immutable pair.
        key = e.pia, e.real
        if key not in self._parking_checks:
            self._parking_checks[key] = repeated_parking(
                self.index.aliases[e.pia], candidates[0][1], self.handoff_traces
            )
        return self._parking_checks[key]

    def _uncertain_service(self, e: Evidence) -> bool:
        """Require independent continuity on short histories sharing a number."""
        if not e.matched_callsigns or e.scheduled_handoff or e.real in self.seed_legs:
            return False
        # A missing ordinary history can make a fleet number appear
        # exclusive. A lone meeting days apart cannot establish a short
        # alias. A sparse ordinary address can also be a miscoded part
        # of another aircraft's history, even when the alias is active.
        if e.pia_flights < 10 and e.switches == 1 and e.shortest_hours >= 24:
            return True
        if min(e.pia_flights, e.real_flights) >= 10:
            return False
        if e.switches > 2 and 2 * e.matches <= e.switches:
            return True
        # Two visits to a common base are weak even after removing the
        # score bonus. For a widely reused number require an actual gap.
        return not e.repaired_gap and self._ordinary_users(e) >= 3

    def _unreliable_history(self, e: Evidence) -> bool:
        """Keep dubious transitions in the margin, never as anchors.

        Helicopters can serve the same network of sites while the nearest
        airport covers several distinct pads. A long absence or repeated
        switches at that airport need a close handoff or independent support.
        """
        if e.stale_timing or e.implausible_switch:
            return True
        if e.unconfirmed_stop and not e.shared_callsigns:
            return True
        # Keep competing histories visible to _decide when a registration
        # was actually observed. Neither a dated transfer nor a shared
        # service ID can resolve a conflict with a filing by itself.
        if not self.targets.get(e.pia):
            if not e.shared_callsigns and e.real in self._conflicting_ordinary:
                return True
            if self._uncertain_service(e):
                return True
            if self._periods is not None and self._periods.contradicts(
                self.index.aliases[e.pia], e.real
            ):
                return True
        if (
            e.switches < 2
            or e.shared_callsigns
            or self.index.aliases[e.pia].category != "A7"
        ):
            return False
        remote = (
            e.shortest_hours >= 14 * 24
            and e.relative_gap >= 2
            and not e.nearby
            and e.matches < 2
        )
        at_base = (
            not e.away_switch_airports
            and not e.breaks
            and e.relative_gap >= 8
            and 2 * e.nearby < e.switches
        )
        return remote or at_base

    def _history_decision(
        self,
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
        elif self._unreliable_history(e):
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

    def _scoring_evidence(self, e: Evidence, policy: Policy) -> Evidence:
        """Discount flight numbers shared by several aircraft.

        Do this after all batches. The competing users can be in a
        different batch or flying at the same time as the alias, so
        they need not have survived candidate screening. Keep the
        original evidence for raw track checks and later calls to resolve.
        """
        if not e.shared_callsigns or e.scheduled_handoff or e.real in self.seed_legs:
            return e
        fewest = self._ordinary_users(e)
        if fewest <= 1 or (
            fewest == 2 and (e.breaks or e.away_switch_airports or e.shared_routes >= 2)
        ):
            return e
        # Give a reused number only the smaller, undated bonus. Require
        # a prompt turn that repairs a gap or independent support from
        # repeated trips that already clear the score floor.
        # A change of base can leave no common route. Check the repeated
        # parking evidence before discarding the pair from profile sampling.
        if (e.repaired_gap and e.fast) or (fewest == 2 and self._verified_parking(e)):
            return replace(e, recent_callsign=False)
        plain = replace(
            e, shared_callsigns=0, recent_callsign=False, persistent_callsign=None
        )
        if (
            min(e.pia_flights, e.real_flights) >= 10
            and e.matches >= 2
            and e.shared_routes >= 2
            and history_score(plain) >= policy.minimum_score
            and any(
                len(self.index.aliases[e.pia].callsign_days.get(c, ())) >= 2
                for c in e.matched_callsigns
            )
        ):
            return replace(e, recent_callsign=False)
        return plain

    def _rank(
        self,
        alias: str,
        policy: Policy,
        profiles: Mapping[str, Profile],
        absent_anchors: list[History],
        forbidden: str | None,
    ) -> list[Proposal]:
        if alias in self.mixed_categories:
            return []
        candidates = [
            self._scoring_evidence(e, policy) for e in self.evidence.get(alias, ())
        ]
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
        viable = [
            e for e, score in scored if score >= 0 and not self._unreliable_history(e)
        ]
        route_count = sum(e.shared_routes > 0 for e in viable)
        route_discount = 0.5 * log(max(1, route_count))
        breadth = max(1, min(PRIOR_LIMIT, len(self.seen)))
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
                    competition = short_history_penalty(e.real_flights) + scarcity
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
        ids.update(c.evidence.real for c in self._gaps.options if c.routes)
        ids.update(c.evidence.real for c in self._gaps.at_base if c.new_number)
        ids.update(v.evidence.real for v in self.visits)
        ids.update(e.real for e, _ in self.renewed_routes)
        ids.update(e.real for e in self.renewal_candidates)
        ids.update(e.real for e, _ in self.circuits)
        for c in self.changes.values():
            if (
                c.previous in self._change_histories
                and c.current in self.anchor_histories
            ):
                ids.update((c.previous, c.current))
        policy = Policy()
        for alias in self.evidence:
            ids.update(
                p.evidence.real
                for p in self._rank(alias, policy, {}, [], None)
                if p.score >= minimum_score
                or (alias in self._successors and p.evidence.shared_routes >= 5)
            )
        ids.update(a.evidence.real for a in self._model_winners({}).values())
        return ids

    def _corroborate_broadcast(self, alias: str, decision: Decision) -> Decision | None:
        """Require physical conflicts for every alternative to a repeated call."""
        real = self.repeated_broadcasts.get(alias)
        if not real or self.targets[alias] - self.overlapping_targets.get(
            alias, set()
        ) != {real}:
            return None
        sources = self.registration_sources[alias]
        if sources.get("flight_plan", set()) - {real}:
            return None
        if decision.accepted and decision.predicted_icao != real:
            return None
        evidence = next((e for e in self.evidence[alias] if e.real == real), None)
        if not evidence or evidence.stale_timing or evidence.shared_airports < 3:
            return None
        if decision.accepted and evidence.matches:
            return replace(decision, reason="registration")
        # A route-matched plan can belong to a different aircraft using
        # the same flight number. Without a winning history require a
        # single broadcast registration and extensive route agreement.
        if (
            sources["callsign"] == {real}
            and evidence.shared_routes >= 6
            and evidence.shortest_hours <= 30 * 24
            and evidence.speed_difference <= 0.15
        ):
            return Decision(real, "registration")
        return None

    def _verify_filed_history(
        self, alias: str, real: str, ranking: list[Proposal], policy: Policy
    ) -> Decision | None:
        """Check a direct filing against a physically inconsistent history winner."""
        if (
            self.altitudes is None
            or not policy.profile_weight
            or self.registration_sources[alias].get("flight_plan") != {real}
        ):
            return None
        flight = self.index.aliases[alias]
        candidate = next((p for p in ranking if p.evidence.real == real), None)
        if not candidate:
            return None
        e = candidate.evidence
        if (
            e.stale_timing
            or e.switches != e.matches
            or e.matches < 6
            or e.shared_routes < 3
            or e.shared_airports < 4
            or candidate.adjustment < 0
            or not self.altitudes.supports_registration(flight, real)
        ):
            return None
        if any(
            not self.altitudes.contradicts(flight, p.evidence.real)
            for p in ranking
            if p.evidence.real != real and p.score >= policy.minimum_score
        ):
            return None
        return replace(
            self._history_decision([candidate], policy),
            reason="registration",
            margin=None,
        )

    def _decide(
        self,
        alias: str,
        ranking: list[Proposal],
        policy: Policy,
        forbidden: str | None,
    ) -> Decision:
        if alias in self.known:
            return Decision(self.known[alias], "known")
        if alias in self.mixed_categories:
            return Decision(reason="mixed_categories")
        if alias in self.index.aliases and not self.index.aliases[alias].valid:
            return Decision(reason="invalid_history")
        targets = self.targets.get(alias, set())
        if forbidden in targets:
            return Decision(reason="forbidden_registration")
        if len(targets) == 1 and alias in self.blocked:
            return Decision(reason="registration_overlap")
        decision = self._history_decision(ranking, policy)
        if len(targets) > 1:
            if repeated := self._corroborate_broadcast(alias, decision):
                return repeated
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
            # A relay can corrupt a bit of the address while preserving the
            # callsign. With neither a flight nor a filing there is no way
            # to tell that apart from a genuine change of address.
            if (
                alias not in self.index.aliases
                and self.registration_sources[alias].keys() == {"callsign"}
                and direct in neighbors(alias)
            ):
                return Decision(reason="possible_rebroadcast")
            if alias in self.disconnected_filings or (
                alias in self.corrections.omitted_digit
                and direct not in self.seen
                and self.registration_sources[alias].keys() == {"callsign"}
            ):
                return Decision(reason="conflicting_sources")
            if decision.accepted and decision.predicted_icao != direct:
                # History can favour the longer, older registration.
                # Keep the filing only when the ordinary aircraft flew
                # under both addresses in the order given by the register.
                change = self.filing_changes.get(direct)
                if (
                    change
                    and decision.predicted_icao == change.previous
                    and change.previous not in self.seed_legs
                    and direct not in self.seed_legs
                    and (before := self._change_histories.get(change.previous))
                    and (after := self._change_histories.get(direct))
                    and change.follows(self.index.aliases[alias], before, after)
                ):
                    return Decision(direct, "registration")
                if verified := self._verify_filed_history(
                    alias, direct, ranking, policy
                ):
                    return verified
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
                updated = self._history_decision(free, policy)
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
                next(
                    (p.score for p in free if self._unreliable_history(p.evidence)), 0.0
                ),
            )
            gains[i] = {
                p.evidence.real: p.score - outside
                for p in free
                if not self._unreliable_history(p.evidence) and p.score >= outside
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
            choices[i] = self._history_decision([selected], policy, joint_margin=margin)

    def _reject_overlaps(self, choices: dict[str, Decision]) -> None:
        by_real = defaultdict(list)
        for alias, choice in choices.items():
            if choice.accepted and alias in self.index.aliases:
                by_real[choice.predicted_icao].append(alias)
        # Two mutually inconsistent candidates cannot confirm one another.
        # Prefer trusted constraints, then direct broadcasts. Equal evidence
        # from overlapping aliases is ambiguous, so withhold both.
        conflicts = set()
        for aliases in by_real.values():
            for a, b in combinations(aliases, 2):
                if not histories_overlap(self.index.aliases[a], self.index.aliases[b]):
                    continue
                left, right = choices[a].priority, choices[b].priority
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
            if (
                d.reason == "registration"
                and policy.use_registered_histories
                and len(self.targets[i]) == 1
            ):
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
                and d.score - d.profile_adjustment >= MIN_ANCHOR_SCORE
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
            if (
                not alias.valid
                or i in self.known
                or self.targets.get(i)
                or i in self.mixed_categories
            ):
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
            choices[i] = self._history_decision(rankings[i], policy)
        return required

    def _repeated_histories(
        self, rankings: dict[str, list[Proposal]], policy: Policy
    ) -> dict[str, set[str]]:
        """Identify competing ordinary schedules before adding other aliases.

        A fleet can share a base and make many plausible changes there.
        A different ordinary address may already explain every switch
        and several distinct routes without any inferred neighbours.
        Keep it in contention even if it cannot win the group fit alone.
        """
        floor = max(0.0, policy.minimum_score - policy.minimum_margin)
        recurring = defaultdict(set)
        for i, options in rankings.items():
            for option in options:
                if option.score < floor:
                    break
                e = option.evidence
                if (
                    e.same_base
                    and e.matches == e.switches >= 4
                    and e.shared_routes >= 3
                    and option.adjustment >= 0
                    and not option.supporting_alias
                    and not self._unreliable_history(e)
                ):
                    recurring[i].add(e.real)
        return dict(recurring)

    def _use_sequences(
        self,
        choices: dict[str, Decision],
        policy: Policy,
        profiles: Mapping[str, Profile],
        forbidden: Mapping[str, str],
        recurring: dict[str, set[str]],
    ) -> None:
        """Look for repeated interleaving, without displacing earlier decisions."""
        aliases = self.index.aliases
        if len(aliases) < 5:
            return
        # Avoid fitting a sequence to an isolated match or to scores that
        # depend entirely on profiles. Count each alias only once.
        support = defaultdict(list)
        for alias, candidates in self.evidence.items():
            for e in candidates:
                if (
                    e.real in self.anchor_histories
                    and e.real != forbidden.get(alias)
                    and e.matches
                    and e.shared_airports >= 2
                    and not self._unreliable_history(e)
                ):
                    support[e.real].append(history_score(e))
        roots = {
            r
            for r, scores in support.items()
            if sum(s >= 5 for s in scores) >= 4 and sum(s >= 10 for s in scores) >= 2
        }
        if not roots:
            return
        accepted = {i: d.predicted_icao for i, d in choices.items() if d.accepted}
        occupied = defaultdict(list)
        registered = defaultdict(list)
        for i, r in accepted.items():
            if i not in aliases or r not in roots or i in self.known:
                continue
            occupied[r].append(aliases[i])
            if (
                policy.use_registered_histories
                and choices[i].reason == "registration"
                and len(self.targets[i]) == 1
                and not aliases[i].stale_timing
                and self.registration_sources[i].keys() & {"flight_plan", "callsign"}
            ):
                registered[r].append(aliases[i])
        anchors = {
            r: combined_history(self.anchor_histories[r], registered[r])
            if registered[r]
            else self.anchor_histories[r]
            for r in roots
        }
        optional = {
            i: h
            for i, h in aliases.items()
            if not self.targets.get(i)
            and i not in self.known
            and choices[i].reason
            in {
                "history",
                "ambiguous",
                "no_candidate",
                "weak_evidence",
                "alias_overlap",
                "uncertain_history",
            }
        }
        additions = sequence_matches(
            anchors,
            optional,
            occupied,
            accepted,
            forbidden,
            profiles,
            profile_weight=policy.profile_weight,
            minimum_margin=policy.minimum_sequence_margin,
            recurring=recurring,
            missing_days=tuple(sorted(self._missing_days)),
        )
        for i, (e, gain, margin, adjustment) in additions.items():
            choices[i] = Decision(
                e.real,
                "sequence",
                gain,
                margin,
                e.switches,
                e.matches,
                e.shared_airports,
                e.shared_routes,
                e.shared_callsigns,
                adjustment,
                joint=True,
            )

    def _use_sequence_trips(
        self,
        choices: dict[str, Decision],
        policy: Policy,
        profiles: Mapping[str, Profile],
        forbidden: Mapping[str, str],
        assessments: Mapping[str, Assessment] | None = None,
    ) -> None:
        """Fill a gap only after the other assignments have settled."""
        aliases = self.index.aliases
        accepted = {i: d.predicted_icao for i, d in choices.items() if d.accepted}
        # Sparse outbound trips lack an independent alias at the boundary.
        # Require an unambiguous model winner before checking the itinerary.
        leaders = {
            i: a.evidence.real
            for i, a in (assessments or {}).items()
            if confident_match(a, policy)
            and a.signature > 0
            and a.evidence.matches == a.evidence.switches == 2
            and a.evidence.breaks
            and a.evidence.away_switch_airports
        }
        additions = sequence_trips(
            self.anchor_histories,
            aliases,
            accepted,
            {i for i, d in choices.items() if d.reason == "sequence"},
            {
                i
                for i, d in choices.items()
                if d.reason in {"no_candidate", "weak_evidence", "ambiguous"}
                and not self.targets.get(i)
            },
            forbidden,
            profiles if policy.profile_weight else {},
            self.heights,
            leaders=leaders,
        )
        for real in sorted(set(additions.values())):
            members = {
                i: h
                for i, h in aliases.items()
                if (accepted.get(i) or additions.get(i)) == real and i not in self.known
            }
            pending = {}
            for i in members.keys() & additions.keys():
                anchor = combined_history(
                    self.anchor_histories[real],
                    [h for k, h in members.items() if k != i],
                )
                e = compare(aliases[i], anchor, corroborated_switch=True)
                if e is None or (
                    policy.profile_weight
                    and self.altitudes is not None
                    and self.altitudes.doubtful(aliases[i], real)
                ):
                    break
                pending[i] = Decision(
                    real,
                    "sequence_trip",
                    switches=e.switches,
                    matches=e.matches,
                    shared_airports=e.shared_airports,
                    shared_routes=e.shared_routes,
                    joint=True,
                )
            else:
                choices.update(pending)

    def _apply_confirmations(
        self,
        choices: dict[str, Decision],
        proposals: Confirmations,
        policy: Policy,
        signals: Mapping[str, Profile],
    ) -> None:
        """Reject simultaneous flights and withdraw any support they provided."""
        proposed = proposals.supported()
        if not proposed:
            return
        before = {i: choices[i] for i in proposed}
        for i, (method, e, _) in proposed.items():
            choices[i] = Decision(e.real, method)
        self._reject_overlaps(choices)
        lost = {i for i in proposed if not choices[i].accepted}
        # A group survives only if all of its own members survive. Other
        # independent proofs of individual members remain admissible.
        surviving = proposals.supported(lost) if lost else proposed
        for i in proposed.keys() - surviving.keys() - lost:
            choices[i] = before[i]
        for i, (reason, e, source) in surviving.items():
            choices[i] = Decision(
                e.real,
                reason,
                switches=e.switches,
                matches=e.matches,
                shared_airports=e.shared_airports,
                shared_routes=e.shared_routes,
                shared_callsigns=e.shared_callsigns,
                profile_adjustment=policy.profile_weight
                * compatibility(signals.get(i), signals.get(e.real)),
                supporting_alias=source,
                joint=reason
                in {
                    "fleet_schedule",
                    "fleet_pair",
                    "callsign_series",
                    "paired_transition",
                    "paired_filings",
                    "repeated_visits",
                    "route_series",
                    "renewal_series",
                    "bracketed_trip",
                    "taxi_return",
                },
            )

    def _model_winners(
        self,
        forbidden: Mapping[str, str],
    ) -> dict[str, Assessment]:
        """Reuse raw rankings across profile selection and policy sweeps.

        Profiles and thresholds affect the decisions after ranking. Removing
        a rival can change both the winner and its margin, so withheld-target
        checks always get a fresh ranking.
        """
        model = self.history_model
        if model is None:
            return {}
        cached = self._assessment_cache
        if not forbidden and cached is not None and cached[0] is model:
            return cached[1]
        found = model.assess(self.evidence, forbidden, pairs=self.model_pairs)
        if not forbidden:
            self._assessment_cache = model, found
        return found

    def _check_corrections(
        self,
        choices: dict[str, Decision],
        assessments: Mapping[str, Assessment],
        ordinary: dict[str, list[Proposal]],
        profiles: Mapping[str, Profile],
        forbidden: Mapping[str, str],
        policy: Policy,
    ) -> None:
        """A first-day entry error cannot override a filing or an accepted result."""
        for i in self.corrections.omitted_digit:
            found = assessments.get(i)
            if (
                choices[i].reason != "conflicting_sources"
                or self.registration_sources[i].keys() != {"callsign"}
                or self.targets[i] & self.seen
                or not found
            ):
                continue
            # Do not treat the corrected number as the answer. Require an
            # independent reconstruction of multiple trips at different
            # airports, with transponder support and both rankings in agreement.
            d = self._history_decision(ordinary[i], policy)
            e = found.evidence
            alias = self.index.aliases[i]
            call = next(iter(alias.specific))
            if (
                d.accepted
                and d.predicted_icao == e.real
                and d.profile_adjustment > 0
                and found.signature >= 2
                and found.score >= max(0.5, policy.minimum_model_score - 1.5)
                and (
                    found.margin is None or found.margin >= policy.minimum_model_margin
                )
                and self.index.by_callsign.get(call) == {i}
                and not self.index.ordinary_by_callsign.get(call)
                and e.switches == e.matches >= 6
                and e.away_switch_airports >= 2
                and e.breaks >= 3
                and e.fast >= 4
                and e.longest_hours <= 7 * 24
                and not (self.altitudes and self.altitudes.doubtful(alias, e.real))
            ):
                d.reason = "corrected_broadcast"
                choices[i] = d

        for i, other in self.corrections.shortened.items():
            found = assessments.get(i)
            if (
                choices[i].reason != "conflicting_sources"
                or self.registration_sources[i] != {"callsign": {other}}
                or i not in self.disconnected_filings
                or not found
                or not confident_match(found, policy)
                or found.signature < 3
            ):
                continue
            d = self._history_decision(ordinary[i], policy)
            e = found.evidence
            if (
                d.accepted
                and d.predicted_icao == e.real != other
                and d.profile_adjustment >= 1.5
                and e.switches == e.matches == e.nearby == 1
                and e.away_switch_airports
                and e.same_base
                and e.shared_routes >= 2
                and e.footprint >= 0.6
                and min(e.pia_flights, e.real_flights) >= 10
                and e.longest_hours <= 30 * 24
                and e.speed_difference <= 0.05
                and not (
                    self.altitudes
                    and self.altitudes.doubtful(self.index.aliases[i], e.real)
                )
            ):
                d.reason = "corrected_broadcast"
                choices[i] = d

        if not (
            policy.joint
            and policy.use_history_anchors
            and self.history_model.signatures
        ):
            return
        for i, prior in self.corrections.previous.items():
            parent = choices[prior]
            real = parent.predicted_icao
            if (
                choices[i].reason not in {"no_candidate", "weak_evidence"}
                or self.targets.get(i)
                or not parent.accepted
                or parent.supporting_alias
                or parent.reason not in {"history", "regional_change", "home_change"}
                or parent.margin is None
                or parent.margin < 2 * policy.minimum_model_margin
                or real not in self._prior_histories
                or forbidden.get(i) == real
            ):
                continue
            alias = self.index.aliases[i]
            if self.altitudes and self.altitudes.doubtful(alias, real):
                continue
            e = corroborated_prefix(
                alias,
                self.index.aliases[prior],
                self._prior_histories[real],
                profiles,
                self.history_model.signatures,
            )
            if e:
                choices[i] = Decision(
                    real,
                    "previous_callsign",
                    switches=e.switches,
                    matches=e.matches,
                    shared_airports=e.shared_airports,
                    shared_routes=e.shared_routes,
                    profile_adjustment=policy.profile_weight
                    * compatibility(profiles[i], profiles[real]),
                    supporting_alias=prior,
                )

    def _certificate_changes(self, choices, profiles, forbidden):
        proposals = defaultdict(list)
        for i, c in self.changes.items():
            before = self._change_histories.get(c.previous)
            after = self.anchor_histories.get(c.current)
            witness = choices[c.witness]
            if (
                not before
                or not after
                or c.current in self.seed_legs
                or choices[i].reason
                not in {"weak_evidence", "ambiguous", "no_candidate"}
                or self.targets.get(i)
                or forbidden.get(i) in {c.previous, c.current}
                or witness.reason != "registration"
                or witness.predicted_icao != c.current
                or any(
                    d.accepted
                    and d.predicted_icao in {c.previous, c.current}
                    and alias in self.index.aliases
                    and histories_overlap(
                        self.index.aliases[i], self.index.aliases[alias]
                    )
                    for alias, d in choices.items()
                )
                or not connects_change(self.index.aliases[i], before, after, profiles)
            ):
                continue
            proposals[c.current].append(i)
        for real, group in proposals.items():
            if len(group) == 1:
                i = group[0]
                choices[i] = Decision(
                    real,
                    "certificate_change",
                    switches=2,
                    matches=2,
                    shared_airports=2,
                    supporting_alias=self.changes[i].witness,
                )

    def _observed_spans(
        self,
        choices: dict[str, Decision],
        ordinary: dict[str, list[Proposal]],
        policy: Policy,
    ) -> None:
        """Resolve only the observed flight dates when a new filing comes later.

        Require direct support on every date, or a long, independently
        convincing sequence of airport changes and matching equipment.
        Never make this result an anchor for a different address.
        """
        for i, span in self.spans.items():
            if (
                choices[i].reason != "conflicting_registrations"
                or i in self.blocked
                or span.isolated & self.seen
            ):
                continue
            e = next((e for e in self.evidence[i] if e.real == span.real), None)
            if not e or e.stale_timing or not e.matches:
                continue
            if self.altitudes is not None and self.altitudes.contradicts(
                self.index.aliases[i], e.real
            ):
                continue
            d = self._history_decision(ordinary[i], policy)
            if d.accepted and d.predicted_icao != e.real:
                continue
            if span.every_day:
                choices[i] = Decision(
                    e.real,
                    "observed_span",
                    switches=e.switches,
                    matches=e.matches,
                    shared_airports=e.shared_airports,
                    shared_routes=e.shared_routes,
                    shared_callsigns=e.shared_callsigns,
                )
            elif (
                d.accepted
                and d.matches >= 10
                and d.switches - d.matches <= 1
                and d.shared_airports >= 10
                and d.shared_routes >= 5
                and d.profile_adjustment >= 1.5
            ):
                d.reason = "observed_span"
                choices[i] = d
        self._reject_overlaps(choices)

    def _confirm_handoffs(
        self, choices: dict[str, Decision], forbidden: Mapping[str, str], policy: Policy
    ) -> None:
        """A physical transition can fill a gap, never displace another result."""
        occupied = {d.predicted_icao for d in choices.values() if d.accepted}
        for i, d in choices.items():
            if (
                d.reason not in {"ambiguous", "weak_evidence", "uncertain_history"}
                or self.targets.get(i)
                or i not in self.evidence
            ):
                continue
            if i not in self._airborne:
                self._airborne[i] = airborne_change(
                    self.index.aliases[i], self.evidence[i], self.handoff_traces
                )
            e = self._airborne[i]
            reason = "airborne_change"
            if e is None:
                e = parked_change(
                    self.index.aliases[i], self.evidence[i], self.handoff_traces
                )
                reason = "parked_change"
            if e is None and i in self._departures:
                candidate, before = self._departures[i]
                if callsign_change(self.index, candidate, before, self.handoff_traces):
                    e = candidate
                    reason = "callsign_change"
            if (
                e is None
                and d.reason == "weak_evidence"
                and len(self._parking.get(i, ())) == 1
                and d.score is not None
                and d.score >= policy.minimum_score - 2
                and d.margin is not None
                and d.margin >= policy.minimum_margin
            ):
                # Shared parking is common. It can confirm an otherwise
                # clear leader, but cannot break a tie or replace a winner.
                candidate, _ = self._parking[i][0]
                if (
                    d.predicted_icao == candidate.real
                    and not self._unreliable_history(candidate)
                    and self._verified_parking(candidate)
                ):
                    e = candidate
                    reason = "repeated_parking"
            if (
                e is None
                or e.real in occupied
                or forbidden.get(i) == e.real
                or (
                    self.altitudes is not None
                    and self.altitudes.doubtful(self.index.aliases[i], e.real)
                )
            ):
                continue
            choices[i] = Decision(
                e.real,
                reason,
                switches=e.switches,
                matches=e.matches,
                shared_airports=e.shared_airports,
                shared_routes=e.shared_routes,
                shared_callsigns=e.shared_callsigns,
            )
        self._reject_overlaps(choices)

    def overlap_links(
        self,
        result: pl.DataFrame,
        *,
        forbidden_mapping: Mapping[str, str] | None = None,
    ) -> pl.DataFrame:
        """Inspect unresolved addresses after resolve(), without merging their legs.

        Requires handoff_traces at construction. Pass the same exclusions as
        resolve() when evaluating with an intentionally withheld candidate.
        """
        return overlap_links(
            result,
            self.index,
            self.overlap_histories,
            self.targets,
            self._overlap_candidates,
            self.handoff_traces,
            _canonical_mapping(forbidden_mapping),
            self._filing_dates,
            getattr(self.history_model, "signatures", None),
        )

    def with_registered_serials(self, matches: pl.DataFrame) -> pl.DataFrame:
        """Flag possible address reuse without changing the assigned address.

        A null count means there was no usable registration for this check.
        Multiple serials warrant reviewing the dates before combining legs.
        A single known serial cannot guarantee continuity.
        """
        targets = set(matches["predicted_icao"].drop_nulls())
        counts = self._periods.serial_counts(targets) if self._periods else {}
        return matches.with_columns(
            registered_serials=pl.col("predicted_icao").replace_strict(
                counts, default=None, return_dtype=pl.UInt32
            )
        )

    def resolve_identities(
        self,
        profiles: Mapping[str, Profile] | None = None,
        *,
        reject_registration_conflicts: bool = True,
        forbidden_mapping: Mapping[str, str] | None = None,
    ) -> pl.DataFrame:
        """Return accepted address lookups using the conservative thresholds.

        The default matches the evaluator's uncontested.csv. Set
        reject_registration_conflicts=False for identities.csv. With
        handoff_traces, both lists can include aircraft with overlapping
        flight records. Filter on timeline_compatible and check for address
        reuse in registered_serials before merging legs.
        Use resolve() for full diagnostics, including abstentions.
        """
        # The overlap check must see all accepted timelines. Filtering
        # first could free an occupied aircraft for an unrelated alias.
        full = self.resolve(profiles=profiles, forbidden_mapping=forbidden_mapping)
        links = self.overlap_links(full, forbidden_mapping=forbidden_mapping)
        decisions = self.conservative_selection(
            full, forbidden_mapping=forbidden_mapping
        )
        selected = self.with_registered_serials(identity_matches(decisions, links))
        if not reject_registration_conflicts:
            return selected
        excluded = self.registration_exclusions(selected, diagnostics=decisions)
        return selected.filter(~pl.col("pia_icao").is_in(sorted(excluded)))

    def _ambiguous_registration(self, alias: str, target: str) -> str | None:
        """Require a physical connection when a callsign has another user.

        A second address repeatedly transmitting the same registration can
        mimic a change, even if the named address appears in the archive.
        With multiple registrations of one aircraft, identifying the
        airframe alone does not establish which address applied.
        """
        if target in self.seed_legs:
            return None
        periods = self._periods
        change = False
        if periods is not None:
            change = any(
                other and (target not in self.seen or other in self.seen)
                for other in (
                    periods.previous.get(target),
                    periods.following.get(target),
                )
            )
            if target not in self.seen and target in periods.additional:
                return "ambiguous_registration_period"
        shared = target in self._other_broadcasters
        if not shared and not change:
            return None
        a, b = self.index.aliases.get(alias), self.anchor_histories.get(target)
        e = compare(a, b, corroborated_switch=True) if a and b else None
        if (
            not e
            or not e.matches
            or e.stale_timing
            or e.implausible_switch
            or e.unconfirmed_stop
        ):
            return "ambiguous_callsign" if shared else "ambiguous_registration_period"
        # A single contact can suffice when the histories independently
        # agree on several routes. A turn on the same route can otherwise
        # score highly even with just one ordinary leg.
        if e.matches == 1 and (
            e.shared_routes < 3 or history_score(e) < Policy.minimum_score
        ):
            if shared:
                return "ambiguous_callsign"
            # An isolated change a month away may connect to the wrong
            # registration period, even on the same airframe.
            if e.shortest_hours >= 30 * 24:
                return "ambiguous_registration_period"
        return None

    def _nearby_registration(
        self,
        targets: Mapping[str, str],
        reasons: Mapping[str, str],
        required: Mapping[str, str],
    ) -> set[str]:
        """Check whether two aliases could belong on one side of a change."""
        if self._periods is None:
            return set()

        def connected(e: Evidence) -> bool:
            return (
                e.matches == e.switches
                and (e.shared_routes >= 2 or e.shared_callsigns > 0)
                and not (e.stale_timing or e.unconfirmed_stop or e.implausible_switch)
            )

        aliases = self.index.aliases
        rejected = set()
        for subject, witness in self._periods.closer_aliases(targets, aliases):
            if subject in required or witness in required or self.targets.get(subject):
                continue
            if reasons[subject] not in _PERIOD_CHECKS:
                continue
            anchor = targets[witness]
            if reasons[witness] != "history":
                sources = self.registration_sources.get(witness, {})
                if reasons[witness] != "registration" or not any(
                    anchor in sources.get(key, ())
                    for key in ("callsign", "flight_plan")
                ):
                    continue
            # Use only the ordinary comparison, without credit for any
            # inferred assignment, profile adjustment or joint ranking.
            direct = next(
                (e for e in self.evidence.get(witness, ()) if e.real == anchor), None
            )
            if (
                direct
                and connected(direct)
                and history_score(direct) >= Policy.minimum_score
                and (link := compare(aliases[subject], aliases[witness]))
                and connected(link)
            ):
                rejected.add(subject)
        return rejected

    def registration_exclusions(
        self, selected: pl.DataFrame, *, diagnostics: pl.DataFrame | None = None
    ) -> dict[str, str]:
        """Find conflicts with directly reported registrations and lost support.

        Pass only selected rows. For identity exports, supply the original
        decisions as diagnostics to preserve dependencies. A route match is
        an inference, so it cannot veto a prediction here. This check uses
        only observations supplied to the solver. Callsign-only registrations
        also need corroboration when ordinary aircraft share the number or
        the register and observed histories point to a change of address.
        A pair of consecutive aliases between registrations may still fit
        the same address. Withhold the doubtful match without reassigning it.
        """
        sources = self.registration_sources
        targets = dict(selected.select("pia_icao", "predicted_icao").iter_rows())
        if len(targets) != selected.height or None in targets.values():
            raise ValueError("Expected one predicted target per selected address")
        # An identity may be confirmed independently by repeated airborne
        # handoffs even when a registration alone cannot establish it.
        # Such a pair can have overlapping legs and no ordinary stop.
        reasons = (
            dict(selected.select("pia_icao", "reason").iter_rows())
            if "reason" in selected
            else dict.fromkeys(targets, "registration")
        )
        withheld = {}
        for alias, target in targets.items():
            direct = sources.get(alias, {})
            if any(
                other != target
                for source in ("callsign", "flight_plan")
                for other in direct.get(source, ())
            ):
                withheld[alias] = "contrary_registration"
            elif (
                reasons[alias] == "registration"
                and direct.keys() == {"callsign"}
                and (reason := self._ambiguous_registration(alias, target))
            ):
                withheld[alias] = reason
            elif (
                reasons[alias] in _PERIOD_CHECKS
                and self._periods is not None
                and target not in self.seed_legs
                and alias in self.index.aliases
                and self._periods.uncertain(self.index.aliases[alias], target)
            ):
                withheld[alias] = "ambiguous_registration_period"
        rows = selected if diagnostics is None else diagnostics
        # An overlap identity is a new decision. Its earlier rejected
        # timeline cannot impose a dependency on that identity.
        if "accepted" in rows:
            rows = rows.filter("accepted")
        required = dict(
            rows.select("pia_icao", "supporting_alias").drop_nulls().iter_rows()
        )
        for alias in unsupported(targets.keys() - withheld.keys(), required):
            withheld[alias] = "withheld_support"
        # Only surviving timeline assignments can challenge a neighbour.
        # Freeze the evidence before removing any challenged assignments.
        if self._periods is not None and self._periods.previous:
            compatible = selected
            if "timeline_compatible" in selected:
                compatible = selected.filter("timeline_compatible")
            remaining = {
                i: targets[i]
                for i in compatible["pia_icao"]
                if i not in withheld and targets[i] not in self.seed_legs
            }
            if extra := self._nearby_registration(remaining, reasons, required):
                for alias in extra:
                    withheld[alias] = "ambiguous_registration_period"
                for alias in unsupported(targets.keys() - withheld.keys(), required):
                    withheld[alias] = "withheld_support"
        return withheld

    def conservative_selection(
        self,
        diagnostics: pl.DataFrame,
        *,
        forbidden_mapping: Mapping[str, str] | None = None,
    ) -> pl.DataFrame:
        """Filter the accepted set without reranking or offering substitutes.

        Drop dated assignments. Check callsigns against repeated days, an
        airport contact or an independently dated start of registration.
        Check the original histories even when that candidate did not win the
        history ranking. Copies in the flight and radio feeds count only once.
        When a callsign names an absent aircraft, check for another
        ordinary broadcaster even if the callsign appeared repeatedly.
        Check isolated changes across long absences and repeated returns
        to a common airport with inconsistent equipment measurements.
        Also check for separate sites, competing returns and incomplete
        connections with little support from the ranker.
        Pass any pair exclusions used for the original solve.
        """
        forbidden = _canonical_mapping(forbidden_mapping)
        alternatives = {}
        model = self.history_model
        if model and (not model.extended or self.model_pairs):
            alternatives = HistoryReview(self).assess(self._model_winners(forbidden))
        return self._conservative_selection(diagnostics, forbidden, alternatives)

    def _conservative_selection(
        self,
        diagnostics: pl.DataFrame,
        forbidden: Mapping[str, str],
        alternatives: Mapping[str, Assessment],
    ) -> pl.DataFrame:
        accepted = diagnostics.filter("accepted")
        withheld = {}
        required = {}
        review = HistoryReview(self)
        returns = []
        selected = []
        for row in accepted.iter_rows(named=True):
            i, j = row["pia_icao"], row["predicted_icao"]
            if source := row["supporting_alias"]:
                required[i] = source
            if row["scope_start"] is not None or row["scope_end"] is not None:
                withheld[i] = "date_limited"
            elif (
                row["reason"] == "registration"
                and row["registration_source"] == "callsign"
                and (i, j) in self._repeated_callsigns
                and j in self._other_broadcasters
                and j not in self.seen
                and j not in self.seed_legs
            ):
                withheld[i] = "ambiguous_callsign"
            elif (
                row["reason"] == "registration"
                and row["registration_source"] == "callsign"
                and (i, j) not in self._repeated_callsigns
            ):
                if (
                    (i, j) in self._certificate_calls
                    and j not in self._other_broadcasters
                    and j not in self.seen
                    and j not in self.seed_legs
                ):
                    continue
                a, b = self.index.aliases.get(i), self.anchor_histories.get(j)
                e = compare(a, b, corroborated_switch=True) if a and b else None
                if (
                    not e
                    or not e.matches
                    or e.stale_timing
                    or e.implausible_switch
                    or e.unconfirmed_stop
                ):
                    withheld[i] = "unconfirmed_callsign"
            elif (
                row["reason"] in {"history", "model_history", "service_change"}
                and not source
                and not row["shared_callsigns"]
                and not self.targets.get(i)
                and j not in self.seed_legs
            ):
                # A route-only winner can be absent from the ordinary
                # rankings. Never use a rival's measurements for this pair.
                winner = alternatives.get(i)
                if winner and winner.evidence.real == j:
                    e = winner.evidence
                else:
                    e = next((x for x in self.evidence.get(i, ()) if x.real == j), None)
                if e is None:
                    continue
                history = row["reason"] == "history"
                alias = self.index.aliases[i]
                if row["reason"] != "service_change" and isolated_change(
                    e,
                    model_only=not history,
                    winner=winner,
                    profile_adjustment=row["profile_adjustment"],
                    base_users=self.index.base_users[alias.base, alias.category],
                ):
                    withheld[i] = "isolated_change"
                elif review.competing_returns(e, forbidden.get(i)):
                    withheld[i] = "competing_returns"
                elif history and competing_history(e, winner):
                    withheld[i] = "competing_history"
                elif row["reason"] != "service_change" and incomplete_history(
                    e, winner, rotorcraft=alias.category == "A7"
                ):
                    withheld[i] = "incomplete_history"
                elif (
                    row["reason"] != "service_change"
                    and alias.category == "A7"
                    and short_rotorcraft_history(e, winner)
                ):
                    withheld[i] = "short_rotorcraft_history"
                elif (i, j) in self._different_speeds:
                    withheld[i] = "different_route_speeds"
                elif repeated_base(e):
                    if (i, j) in self._separate_sites:
                        withheld[i] = "separate_sites"
                    else:
                        returns.append(e)
                if i not in withheld and review.uncertain_returns(e, winner):
                    withheld[i] = "uncertain_returns"
                if i not in withheld and row["reason"] != "service_change":
                    selected.append(e)
        for i in review.competing_equipment(selected, forbidden):
            withheld[i] = "competing_equipment"
        # At a shared base unrelated aircraft can make many apparently
        # perfect connections. Score the selected pair itself, even if
        # the learned history ranking preferred a different aircraft.
        if returns and self.history_model and self.history_model.signatures:
            scores = self.history_model.signatures.scores(returns)
            for e, score in zip(returns, scores, strict=True):
                if score <= -2:
                    withheld[e.pia] = "inconsistent_equipment"
        retained = set(accepted["pia_icao"]) - withheld.keys()
        for i in unsupported(retained, required):
            withheld[i] = "withheld_support"
        return diagnostics.with_columns(
            conservative_exclusion=pl.col("pia_icao").replace_strict(
                withheld, default=None, return_dtype=pl.String
            )
        ).with_columns(
            conservative=pl.col("accepted") & pl.col("conservative_exclusion").is_null()
        )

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
        recurring = self._repeated_histories(ordinary, policy)
        history = HistoryReview(self)
        winners = self._model_winners(forbidden)
        assessments = (
            history.assess(winners) if self.history_model is not None else None
        )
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
            # A single distant airport match can score highly when it
            # happens away from home. It cannot by itself rule out a
            # recurring schedule on a different aircraft.
            for i, alternatives in recurring.items():
                d = choices[i]
                if (
                    d.reason == "history"
                    and not self.targets.get(i)
                    and not d.supporting_alias
                    and d.predicted_icao not in alternatives
                    and d.switches == 1
                    and d.shared_routes <= 1
                    and not d.shared_callsigns
                ):
                    e = next(
                        p.evidence
                        for p in ordinary[i]
                        if p.evidence.real == d.predicted_icao
                    )
                    if not e.nearby and not e.fast:
                        d.reason = "competing_history"
            self._reject_overlaps(choices)
            if self.altitudes is not None and policy.profile_weight:
                for i, d in choices.items():
                    if d.reason != "history":
                        continue
                    # A direct registration, a corroborated alias and an
                    # isolated history don't warrant the same veto threshold.
                    check = (
                        self.altitudes.contradicts
                        if self.targets.get(i) or d.supporting_alias
                        else self.altitudes.doubtful
                    )
                    if check(self.index.aliases[i], d.predicted_icao):
                        d.reason = "inconsistent_altitude"
            history.review(choices, assessments, policy)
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
        if policy.joint and policy.use_history_anchors and policy.use_sequences:
            self._use_sequences(choices, policy, profiles, forbidden, recurring)
        if self.filing_links is not None or profiles:
            signals = profiles if policy.profile_weight else {}
            review = Corroboration(self, choices, policy, signals, forbidden)
            self._apply_confirmations(choices, review.collect(), policy, signals)
        if assessments:
            history.add(choices, assessments, policy, profiles)
            if policy.profile_weight and any(self.corrections):
                self._check_corrections(
                    choices, assessments, ordinary, profiles, forbidden, policy
                )
                self._reject_overlaps(choices)
        if self.handoff_traces is not None:
            self._confirm_handoffs(choices, forbidden, policy)
        if self.spans:
            self._observed_spans(choices, ordinary, policy)
        if self.changes and policy.use_registered_histories and policy.profile_weight:
            self._certificate_changes(choices, profiles, forbidden)
        if policy.joint and policy.use_history_anchors and policy.use_sequences:
            self._use_sequence_trips(choices, policy, profiles, forbidden, assessments)
            signals = profiles if policy.profile_weight else {}
            repairs = history_bridges(
                self, choices, policy, signals, forbidden, winners
            )
            for i, (a, source) in repairs.items():
                e = a.evidence
                choices[i] = Decision(
                    e.real,
                    "history_bridge",
                    a.score,
                    a.margin,
                    e.switches,
                    e.matches,
                    e.shared_airports,
                    e.shared_routes,
                    joint=True,
                    supporting_alias=source,
                )
        if policy.joint and policy.profile_weight:
            self._gaps.resolve(self, choices, policy, profiles, forbidden, winners)
        if self._periods is not None and policy.use_registered_histories:
            occupied = {d.predicted_icao for d in choices.values() if d.accepted}
            proposals = []
            if self._types is not None:
                proposals.extend(self._types.confirmations(self.index, self._periods))
            if self._moves is not None and policy.profile_weight:
                proposals.extend(self._moves.confirmations(self.index, self.altitudes))
            for i, confirmed in proposals:
                j = confirmed.predicted_icao
                tentative = choices[i].predicted_icao
                if (
                    choices[i].reason == "weak_evidence"
                    and (
                        tentative == j
                        or (
                            confirmed.reason == "service_transfer"
                            and tentative
                            and self.altitudes is not None
                            and self.altitudes.doubtful(
                                self.index.aliases[i], tentative
                            )
                        )
                    )
                    and not self.targets.get(i)
                    and forbidden.get(i) != j
                    and j not in occupied
                    and j not in self._conflicting_ordinary
                ):
                    choices[i] = confirmed
                    occupied.add(j)
        # A late overlap can withdraw a previously accepted witness. Discard
        # its dependents before they can conflict with another aircraft.
        withdraw_unsupported(choices)
        if self._tracks is not None:
            self._tracks.screen(choices)
        result = pl.DataFrame(
            [
                {
                    "pia_icao": i,
                    **vars(d),
                    "accepted": d.accepted,
                    "scope_start": self.spans[i].start
                    if d.reason == "observed_span"
                    else None,
                    "scope_end": self.spans[i].end
                    if d.reason == "observed_span"
                    else None,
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
                "scope_start": pl.Date,
                "scope_end": pl.Date,
                "registration_candidates": pl.Int64,
                "registration_source": pl.String,
            },
        )
        if policy.conservative:
            result = (
                self._conservative_selection(result, forbidden, assessments or {})
                .with_columns(
                    accepted=pl.col("conservative"),
                    reason=pl.coalesce("conservative_exclusion", "reason"),
                )
                .select(result.columns)
            )
        if policy.reject_registration_conflicts:
            withheld = self.registration_exclusions(result.filter("accepted"))
            if withheld:
                result = result.with_columns(
                    accepted=pl.col("accepted")
                    & ~pl.col("pia_icao").is_in(list(withheld)),
                    reason=pl.col("pia_icao").replace_strict(
                        withheld, default=pl.col("reason")
                    ),
                )
        return result
