"""Look for independent support for undecided addresses.

All methods see the same completed first pass. A group that relies on
another proposed assignment must include it in its own conflict checks.
The solver checks conflicts before committing any of these results.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cached_property
from typing import TYPE_CHECKING

from pia.altimetry import paired_transitions
from pia.anchors import Confirmations, Witnesses, witnesses
from pia.callsign_series import callsign_series
from pia.equipment import Profile
from pia.excursions import bracketed_trips, confirmed_circuits
from pia.fleet import fleet_assignments
from pia.plan_links import corroborate_links, paired_filings
from pia.registered_routes import repeated_routes, route_series
from pia.registered_series import (
    continuations,
    registered_series,
    repeated_switches,
    taxi_returns,
    truncated_continuations,
)
from pia.renewals import confirmed_renewals, renewal_series
from pia.scoring import Decision, Policy
from pia.visits import repeated_visits

if TYPE_CHECKING:
    from pia.solver import IdentitySolver


class Corroboration:
    """Read-only view of one solve and the groups awaiting conflict checks."""

    def __init__(
        self,
        solver: IdentitySolver,
        choices: Mapping[str, Decision],
        policy: Policy,
        profiles: Mapping[str, Profile],
        forbidden: Mapping[str, str],
    ):
        self.solver = solver
        self.choices = choices
        self.policy = policy
        self.profiles = profiles
        self.forbidden = forbidden
        self.aliases = solver.index.aliases
        self.anchors = solver.anchor_histories
        self.accepted = {i: d.predicted_icao for i, d in choices.items() if d.accepted}
        self.used = set(self.accepted.values())
        undecided = {
            i: d.reason
            for i, d in choices.items()
            if i in self.aliases and not solver.targets.get(i) and not d.accepted
        }
        self.eligible = {
            i
            for i, reason in undecided.items()
            if reason in {"ambiguous", "weak_evidence", "no_candidate"}
        }
        self.isolated = {i for i in self.eligible if undecided[i] != "ambiguous"}
        self.rejected_altitude = {
            i for i, reason in undecided.items() if reason == "inconsistent_altitude"
        }
        self.proposals = Confirmations()

    @cached_property
    def sources(self) -> Witnesses:
        return witnesses(
            self.choices,
            self.aliases,
            self.solver.targets,
            self.solver.registration_sources,
            self.policy,
        )

    def collect(self) -> Confirmations:
        if not self.eligible and not self.rejected_altitude:
            return self.proposals
        pending = self._filings()
        if self.policy.joint and self.policy.use_sequences and self.profiles:
            self._continuations(pending)
            if self.policy.use_registered_histories and self.policy.use_history_anchors:
                self._series()
                if self.solver.altitudes is not None:
                    self._altimetry()
                self._fleets()
        return self.proposals

    def _filings(self) -> dict[str, str]:
        pending = self.accepted.copy()
        if self.solver.filing_links is not None:
            linked = corroborate_links(
                self.solver.filing_links,
                self.aliases,
                self.anchors,
                self.sources.plans,
                self.accepted,
                self.eligible,
                self.forbidden,
                self.profiles,
                rotations=self.sources.rotations,
            )
            self.proposals.independent("linked_plan", linked)
            pending.update((i, e.real) for i, (e, _) in linked.items())
        return pending

    def _continuations(self, pending: dict[str, str]) -> None:
        if self.sources.direct:
            groups = registered_series(
                self.solver.index,
                self.anchors,
                self.sources.direct,
                pending,
                self.isolated - pending.keys(),
                self.forbidden,
                self.profiles,
                self.solver.altitudes,
            )
            self.proposals.together("registered_series", groups)
        if self.sources.neighbors:
            pending.update(
                (i, e.real) for i, (_, e, _) in self.proposals.supported().items()
            )
            next_aliases = continuations(
                self.aliases,
                self.anchors,
                self.sources.neighbors,
                pending,
                self.isolated - pending.keys(),
                self.forbidden,
                self.profiles,
            )
            self.proposals.independent("continuation", next_aliases)
        if self.solver.heights and self.solver.altitudes is not None:
            truncated = truncated_continuations(
                self.aliases,
                self.anchors,
                self.sources.direct | self.sources.histories,
                self.accepted,
                self.isolated,
                self.forbidden,
                self.profiles,
                self.solver.heights,
                self.solver.altitudes,
            )
            self.proposals.independent("truncated_continuation", truncated)

    def _series(self) -> None:
        renewed = renewal_series(
            self.solver.index,
            self.solver.renewed_routes,
            self.used,
            self.isolated,
            self.forbidden,
            self.profiles,
        )
        self.proposals.together("renewal_series", renewed)
        if self.solver.renewal_candidates and self.solver.altitudes is not None:
            self.proposals.independent(
                "certificate_renewal",
                confirmed_renewals(
                    self.solver.index,
                    self.solver.renewal_candidates,
                    self.used,
                    self.isolated,
                    self.forbidden,
                    self.profiles,
                    self.solver.altitudes,
                    self.solver.simultaneous_users,
                ),
            )
        visits = repeated_visits(
            self.solver.index,
            self.solver.visits,
            self.used,
            self.isolated,
            self.forbidden,
            self.profiles,
            heights=self.solver.heights,
        )
        self.proposals.together("repeated_visits", visits)
        filed = paired_filings(
            self.solver._successors,
            self.aliases,
            self.anchors,
            self.eligible,
            self.forbidden,
            self.profiles,
        )
        self.proposals.together("paired_filings", filed)
        switches = repeated_switches(
            self.aliases,
            self.solver.evidence,
            self.sources.neighbors,
            self.accepted,
            self.eligible,
            self.forbidden,
            self.profiles,
            altitudes=self.solver.altitudes,
        )
        self.proposals.independent("repeated_switches", switches)
        series = callsign_series(
            self.solver.index,
            self.anchors,
            self.solver.evidence,
            self.sources,
            self.accepted,
            self.eligible,
            self.forbidden,
            self.profiles,
            altitudes=self.solver.altitudes,
            lower=self.solver.lower_altitudes,
        )
        self.proposals.together("callsign_series", series)

    def _altimetry(self) -> None:
        if self.solver.handoff_traces is not None and self.sources.direct:
            self.proposals.independent(
                "taxi_return",
                taxi_returns(
                    self.solver.index,
                    self.anchors,
                    self.sources.direct,
                    self.accepted,
                    self.eligible,
                    self.forbidden,
                    self.profiles,
                    self.solver.altitudes,
                    self.solver.handoff_traces,
                ),
            )
        if self.solver.circuits:
            self.proposals.independent(
                "local_circuits",
                confirmed_circuits(
                    self.solver.index,
                    self.solver.circuits,
                    self.solver.heights,
                    self.used,
                    self.isolated,
                    self.forbidden,
                    self.profiles,
                    self.solver.altitudes,
                ),
            )
        trips = bracketed_trips(
            self.anchors,
            self.aliases,
            self.sources.direct | self.sources.round_trips,
            self.accepted,
            self.isolated | self.rejected_altitude,
            self.forbidden,
            self.profiles,
            self.solver.altitudes,
        )
        # A different target can explain an altitude mismatch. Never
        # reinstate the same candidate on the strength of a trip alone.
        self.proposals.independent(
            "bracketed_trip",
            {
                i: item
                for i, item in trips.items()
                if i not in self.rejected_altitude
                or self.choices[i].predicted_icao != item[0].real
            },
        )
        if self.sources.direct:
            routes = repeated_routes(
                self.aliases,
                self.anchors,
                self.sources.direct,
                self.accepted,
                self.isolated,
                self.forbidden,
                self.profiles,
                self.solver.altitudes,
            )
            self.proposals.independent("repeated_route", routes)
            if routes:
                # A close alternative is still evidence against accepting
                # the series unless its measurements contradict the alias.
                eligible = self.isolated | {
                    i
                    for i in self.eligible - self.isolated
                    if (target := self.choices[i].predicted_icao)
                    and self.solver.altitudes.contradicts(self.aliases[i], target)
                }
                self.proposals.together(
                    "route_series",
                    route_series(
                        self.solver.index,
                        self.anchors,
                        self.sources.returns,
                        routes,
                        self.accepted,
                        eligible,
                        self.forbidden,
                        self.profiles,
                        self.solver.altitudes,
                    ),
                )
        preferred = {
            i: d.predicted_icao
            for i, d in self.choices.items()
            if i in self.eligible
            and d.joint
            and d.reason == "ambiguous"
            and d.margin is not None
            and d.margin > 0
            and not d.supporting_alias
            and d.predicted_icao != self.forbidden.get(i)
        }
        pairs = paired_transitions(
            self.aliases,
            self.anchors,
            self.solver.evidence,
            preferred,
            self.used,
            self.profiles,
            self.solver.altitudes,
        )
        self.proposals.together("paired_transition", pairs)

    def _fleets(self) -> None:
        # A lost competition still occupies its actual flight times. Only
        # measurement on both sides of a swap can reverse such a rejection.
        occupied = {
            i
            for i, d in self.choices.items()
            if d.reason == "alias_overlap" and not self.solver.targets.get(i)
        }
        fleet = fleet_assignments(
            self.aliases,
            self.anchors,
            self.sources.fleet,
            self.accepted,
            self.eligible | occupied,
            self.forbidden,
            self.profiles,
            altitudes=self.solver.altitudes,
        )
        self.proposals.independent(
            "fleet_schedule",
            {
                i: (e, source)
                for i, (e, source, partner) in fleet.items()
                if not partner and i in self.eligible
            },
        )
        self.proposals.together(
            "fleet_pair",
            (
                {i: (e, source), j: (fleet[j].evidence, fleet[j].witness)}
                for i, (e, source, j) in fleet.items()
                if j and i < j
            ),
        )
