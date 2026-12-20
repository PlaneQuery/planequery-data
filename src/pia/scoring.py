"""Scoring, acceptance thresholds and decision records shared by the PIA checks."""

from dataclasses import dataclass
from math import isfinite, log, log1p, sqrt
from typing import NamedTuple

from pia.history import Evidence

PRIOR_LIMIT = 10


@dataclass(frozen=True)
class Policy:
    """History scores and changes in the sequence objective have separate scales."""

    minimum_score: float = 13
    minimum_margin: float = 4
    profile_weight: float = 0.5
    joint: bool = True
    use_registered_histories: bool = True
    use_history_anchors: bool = True
    use_sequences: bool = True
    minimum_sequence_margin: float = 2
    minimum_model_score: float = 2
    minimum_model_margin: float = 3
    # Filter final decisions, including any aliases that relied on a withheld link.
    conservative: bool = False
    # Withhold conflicting registrations and unconfirmed changes of address.
    reject_registration_conflicts: bool = False

    def __post_init__(self):
        if any(
            not isfinite(v) or v < 0
            for v in (
                self.minimum_score,
                self.minimum_margin,
                self.profile_weight,
                self.minimum_sequence_margin,
                self.minimum_model_score,
                self.minimum_model_margin,
            )
        ):
            raise ValueError("Evidence thresholds must be finite and nonnegative")


def short_history_penalty(flights: int) -> float:
    return max(0.0, -log(flights / PRIOR_LIMIT))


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
        - short_history_penalty(e.real_flights)
    )


class Proposal(NamedTuple):
    score: float
    evidence: Evidence
    adjustment: float
    supporting_alias: str | None = None
    competition_adjustment: float = 0


MODEL_REASONS = (
    "model_history",
    "history_bridge",
    "away_repair",
    "regional_change",
    "repeated_endpoint",
    "home_change",
    "measured_change",
    "scheduled_block",
)

_PRIORITY = {
    "known": 2,
    "registration": 1,
    "history": 0,
    "sequence": 0,
    "sequence_trip": -4,
    "linked_plan": -1,
    "paired_filings": -1,
    "registered_series": -1,
    "renewal_series": -2,
    "certificate_renewal": -2,
    "repeated_route": -2,
    "route_series": -2,
    "repeated_visits": -2,
    "bracketed_trip": -2,
    "local_circuits": -2,
    "callsign_series": -1,
    "repeated_switches": -1,
    "continuation": -2,
    "truncated_continuation": -2,
    "fleet_schedule": -2,
    "fleet_pair": -2,
    "paired_transition": -2,
    **dict.fromkeys(MODEL_REASONS, -3),
    "airborne_change": -4,
    "parked_change": -4,
    "taxi_return": -4,
    "repeated_parking": -4,
    "callsign_change": -4,
    "observed_span": -4,
    "certificate_change": -4,
    "corrected_broadcast": -4,
    "previous_callsign": -4,
    "route_gap": -4,
    "service_change": -4,
    "filed_type_change": -4,
    "relocation": -4,
    "service_transfer": -4,
}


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
        return self.reason in _PRIORITY

    @property
    def priority(self) -> int:
        """Which accepted decision takes precedence over an overlapping one?"""
        return _PRIORITY[self.reason]
