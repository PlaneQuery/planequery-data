"""Review flight-history assignments with or without the trained ranker.

Keep original evidence available when the model disagrees. In particular,
the measurements for the model winner describe that aircraft alone.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping
from math import log, sqrt
from statistics import median
from typing import TYPE_CHECKING

from pia.equipment import Profile, compatibility
from pia.history import Evidence, History, distance_km
from pia.history_model import UNSUPPORTED_CHANGES, Assessment
from pia.scoring import Decision, Policy
from pia.signature_model import ChangeScores

if TYPE_CHECKING:
    from pia.solver import IdentitySolver


def confident_match(
    assessment: Assessment, policy: Policy, *, extra: float = 0
) -> bool:
    score, margin = assessment.score, assessment.margin
    return score >= policy.minimum_model_score + extra and (
        margin is None or (margin > 0 and margin >= policy.minimum_model_margin + extra)
    )


def isolated_change(
    e: Evidence,
    *,
    model_only: bool = False,
    winner: Assessment | None = None,
    profile_adjustment: float = 0,
    base_users: int = 0,
) -> bool:
    """Is a single airport connection too remote to rely on by itself?

    An unusually long gap can join two aircraft flying similar routes.
    Compare it with the slower of the two flight cadences. Short fragments
    give little information about which fleet member arrived. For a change
    of base, look for close positions or more than one shared route.
    One flight needs a second matching endpoint or a close position.
    When only the model would accept the pair, a single remote stop
    needs a broader network of common routes after a long break. Even
    dozens of shared routes can be a fleet schedule when ten typical
    intervals pass without a connection.
    """
    if e.pia_flights == 1 and e.matches < 2 and not e.nearby:
        return True
    if e.switches != 1 or e.matches != 1:
        return False
    # A single slow connection at a busy shared base can be incidental.
    # Demand agreement from the ranker when available. Increase both
    # thresholds as more aircraft of the same category use the base.
    if (
        e.same_base
        and not (e.fast or e.away_switch_airports)
        and base_users >= 100
        and winner is not None
        and (
            winner.evidence.real != e.real
            or not confident_match(
                winner, Policy(), extra=min(2, log(base_users / 100))
            )
        )
    ):
        return True
    # When two substantial histories meet at their only common airport,
    # a short wait can simply reflect traffic at that airport.
    if (
        e.shared_airports == 1
        and min(e.pia_flights, e.real_flights) >= 10
        and not (e.ladd or e.same_base or e.nearby)
    ):
        return True
    # A weak score together with a close competitor undermines a link
    # resting on a single day-old connection, even at the same base.
    if (
        e.shortest_hours >= 24
        and winner
        and winner.evidence.real == e.real
        and winner.score < Policy.minimum_model_score
        and winner.margin is not None
        and winner.margin < Policy.minimum_model_margin
    ):
        return True
    if e.relative_gap < 1:
        return False
    if not (e.fast or e.nearby) and (
        e.relative_gap >= 10 or (e.relative_gap >= 2 and profile_adjustment < 0)
    ):
        return True
    if model_only:
        return e.relative_gap >= 4 and e.shared_routes < 3 and not (e.fast or e.nearby)
    if min(e.pia_flights, e.real_flights) < 10 and e.shortest_hours >= 14 * 24:
        return True
    return (
        e.shortest_hours >= 7 * 24
        and not e.same_base
        and not e.nearby
        and e.shared_routes < 2
    )


def repeated_base(e: Evidence) -> bool:
    """A sequence of returns with no shared flight ID or repaired gap."""
    return (
        e.matches >= 4
        and e.same_base
        and not (e.away_switch_airports or e.breaks or e.shared_callsigns)
    )


def competing_history(e: Evidence, winner: Assessment | None) -> bool:
    """Repeated meetings on a shuttle need not identify a single aircraft.

    A strong equipment profile can allow the ordinary ranking to overrule
    the model after four connections. When at most one away airport is
    involved, check for a rival with a shared route, a positive signature
    and a competitive history score. Require an airport connection or
    a clear lead over the next model candidate. A missing airport label
    on one side of a change can hide the rival's only connection.
    """
    return (
        e.matches >= 4
        and e.away_switch_airports < 2
        and winner is not None
        and winner.evidence.real != e.real
        and winner.evidence.shared_routes > 0
        and winner.score >= Policy.minimum_model_score
        and winner.signature > 0
        and (
            winner.evidence.matches > 0
            or (
                winner.margin is not None
                and winner.margin >= Policy.minimum_model_margin
            )
        )
    )


def short_rotorcraft_history(e: Evidence, winner: Assessment | None) -> bool:
    """Check a short helicopter history with few distinct places of transfer.

    Several helicopters can use the same pads and repeat short trips
    between them. Require independent support from the ranking and
    equipment measurements. Without a tracking restriction also require
    an airport connection within five hours.
    """
    if min(e.pia_flights, e.real_flights) >= 20 or e.away_switch_airports >= 2:
        return False
    return (
        not (e.ladd or e.fast)
        or not winner
        or winner.evidence.real != e.real
        or not confident_match(winner, Policy())
        or winner.signature <= 0
    )


def incomplete_history(
    e: Evidence, winner: Assessment | None, *, rotorcraft: bool = False
) -> bool:
    """Require a second ranking for unreliable airport connections.

    One distant contact can match one side of an unrelated aircraft's gap.
    At a shared base, a long pause and missing connections can make
    another aircraft look like a better continuation of a trip.
    On shuttles there can even be more connections than shared airports.
    Repeated use of the same field can then mask a broken timeline.
    Helicopters may serve separate pads under one airport code. For a
    slow change without a matching airport, double the required lead.
    """
    if e.matches >= e.switches:
        return False
    # Two or more remote switches can look like a repaired trip even
    # though half its connections are missing. On sparse schedules the
    # average interval between flights may itself be several weeks.
    # For a single flight or a round trip, require both ends to fit
    # if even one gap lasts a week.
    legs = min(e.pia_flights, e.real_flights)
    gap = e.longest_hours if legs <= 2 else e.shortest_hours
    if (
        e.switches >= 2
        and 2 * e.matches <= e.switches
        and gap >= 7 * 24
        and (e.shared_routes < 2 or legs < 10)
    ):
        return True
    one_sided = e.matches == 1 and not (e.nearby or e.fast)
    shuttle = (
        e.matches >= 4
        and e.matches > e.shared_airports
        and e.shared_routes <= 2
        and e.away_switch_airports < 2
        and 2 * e.fast < e.matches
    )
    # With no restriction on tracking, require independent support if a
    # break lasts at least twice the slower of the two flight cadences.
    pause = e.same_base and not e.ladd and e.relative_gap >= 2
    if not (one_sided or shuttle or pause or (rotorcraft and e.shortest_hours >= 5)):
        return False
    if not winner or winner.evidence.real != e.real:
        return True
    return not confident_match(winner, Policy()) or (
        not e.matches
        and winner.margin is not None
        and winner.margin < 2 * Policy.minimum_model_margin
    )


def _route_speeds(h: History) -> dict[tuple[str, str], list[float]]:
    result = defaultdict(list)
    for f in h.flights:
        if not f.origin or not f.destination or f.origin == f.destination:
            continue
        duration = f.end - f.start
        if duration <= 180_000:
            continue
        km = distance_km(f.first_lat, f.first_lon, f.last_lat, f.last_lon)
        speed = km * 3_600_000 / duration
        if km >= 20 and 40 <= speed < 1_150:
            result[f.origin, f.destination].append(log(speed))
    return result


def different_route_speeds(e: Evidence, a: History, b: History) -> bool:
    """Check apparent round trips where ordinary long-leg speed data are missing.

    Compare only flights in the same direction. An aircraft consistently
    faster on several routes can look convincing at a common airport.
    Use a rank statistic stratified by route as a screen. Dependence
    between flights rules out using it as a probability of identity.
    """
    if (
        e.switches != 2
        or e.matches != 2
        or e.shared_routes < 2
        or e.shared_callsigns
        or e.breaks
        or e.away_switch_airports
        or min(e.pia_flights, e.real_flights) < 8
        or (a.speeds and b.speeds)
    ):
        return False
    left, right = _route_speeds(a), _route_speeds(b)
    shared = left.keys() & right.keys()
    if len(shared) < 3:
        return False
    differences = []
    rank = variance = 0.0
    first = second = 0
    for route in sorted(shared):
        x, y = sorted(left[route]), right[route]
        m, n = len(x), len(y)
        first += m
        second += n
        differences.append(median(y) - median(x))
        # Center each Mann-Whitney U and weight by 1/(m+n+1). Split
        # ties evenly. Use the larger untied variance for the screen.
        rank += sum(bisect_left(x, v) + bisect_right(x, v) - m for v in y) / (
            2 * (m + n + 1)
        )
        variance += m * n / (12 * (m + n + 1))
    return (
        min(first, second) >= 8
        and min(differences) * max(differences) > 0
        and abs(median(differences)) >= log(1.20)
        and abs(rank) >= 3.5 * sqrt(variance)
    )


def _cluster(h: History, arriving: bool) -> list[tuple[float, float]]:
    """Return all samples if the base positions form a tight cluster."""
    points = []
    days = set()
    for f in h.flights:
        if arriving:
            airport, lat, lon, time = f.destination, f.last_lat, f.last_lon, f.end
        else:
            airport, lat, lon, time = f.origin, f.first_lat, f.first_lon, f.start
        if airport != h.base:
            continue
        if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return []
        points.append((lat, lon))
        days.add(time // 86_400_000)
    if len(points) < 5 or len(days) < 3:
        return []
    center = tuple(map(median, zip(*points)))
    nearby = sum(distance_km(*center, *p) <= 0.3 for p in points)
    return points if nearby * 5 >= len(points) * 4 else []


def separate_sites(a: History, b: History) -> bool:
    """The same airport code can represent distinct sites, especially helipads.

    Compare departures with departures and arrivals with arrivals. Runway
    choice and gaps in reception can give either a wide spread. Require
    tight clusters and check every observation, including all outliers.
    """
    if not a.base or a.base != b.base:
        return False
    for arriving in (False, True):
        if not (left := _cluster(a, arriving)):
            continue
        right = _cluster(b, arriving)
        if right and all(distance_km(*x, *y) >= 0.4 for x in left for y in right):
            return True
    return False


def uncertain_without_model(e: Evidence, d: Decision, policy: Policy) -> bool:
    """Challenge an isolated history when there is no independent ranking.

    A round trip can fit a long gap at a common base without explaining
    any missing legs. Repeated changes can even add as many unexplained
    journeys as they repair. Count a handoff away from both bases, an
    equipment match or a variety of routes as additional evidence.
    """
    if e.shared_routes >= 3 or d.profile_adjustment > 0:
        return False
    missed = e.switches - e.matches
    if missed and e.switches > 2 and e.breaks <= missed:
        return True
    if e.breaks or e.away_switch_airports:
        return False
    if e.fast and d.competition_adjustment > 0:
        # A rapid change with very few viable alternatives over a long
        # window has separate scarcity evidence in the ordinary ranking.
        return False
    sparse = min(e.pia_flights, e.real_flights) <= 2
    return d.margin < 3 * policy.minimum_margin or (
        sparse and d.score < policy.minimum_score + policy.minimum_margin
    )


def _measured_route(e: Evidence, assessment: Assessment | None, policy: Policy) -> bool:
    """Require both strong measurements and a clear lead on a shared route.

    A high equipment score alone can be common in a fleet. Without
    another candidate we cannot measure separation from a rival.
    """
    return (
        e.shared_routes > 0
        and assessment is not None
        and assessment.evidence.real == e.real
        and assessment.signature >= 3
        and assessment.score >= policy.minimum_model_score
        and assessment.margin is not None
        and assessment.margin >= max(5, policy.minimum_model_margin)
    )


def weak_shuttle(e: Evidence, assessment: Assessment | None, policy: Policy) -> bool:
    """Check model support on a small set of routes.

    Several returns on the same shuttle can fit an unrelated aircraft.
    Without a LADD flag, require at least the minimum model score on
    a single route. For a short fragment, require an extra point and
    the full margin on up to two routes unless both rankings agree
    with strong measurements and a wider lead.
    """
    if e.ladd or e.shared_callsigns or e.fast >= 2 or e.away_switch_airports >= 2:
        return False
    narrow = e.shared_airports <= 2 and e.shared_routes <= 1
    short = min(e.pia_flights, e.real_flights) < 10 and e.shared_routes < 3
    if not (short or narrow):
        return False
    if assessment is None or assessment.evidence.real != e.real:
        return True
    if not short or _measured_route(e, assessment, policy):
        return assessment.score < policy.minimum_model_score
    return assessment.score < policy.minimum_model_score + 1 or not confident_match(
        assessment, policy
    )


def sparse_pair(e: Evidence, assessment: Assessment | None, policy: Policy) -> bool:
    """Flag a short, anonymous fragment with little independent support.

    With just a few legs on both sides, neither the speed estimates
    nor the equipment samples are reliable. With a longer reference,
    require a measured signature if both speed estimates disagree.
    A quick turn or a particularly strong model score can also help.
    """
    if e.shared_callsigns:
        return False
    agrees = assessment is not None and assessment.evidence.real == e.real
    # A nearby aircraft can use the same route and make a quick turn.
    # A handful of legs at just two airports is little evidence, even
    # for an aircraft on LADD.
    if (
        e.switches == 1
        and e.shared_airports <= 2
        and e.shared_routes <= 1
        and min(e.pia_flights, e.real_flights) < 5
        and (not agrees or assessment.score < policy.minimum_model_score + 1)
        and not _measured_route(e, assessment, policy)
    ):
        return True
    if e.switches == 1 and e.shared_airports <= 1 and not e.shared_routes:
        # A quick turn at the only shared field can come from two
        # neighbouring aircraft flying circuits with the same equipment.
        # Even a strong raw history needs the full lead over its rivals.
        if not agrees or (
            assessment.margin is not None
            and assessment.margin < policy.minimum_model_margin
        ):
            return True
        # One or two legs at a base cannot establish a travel pattern.
        # Apply the sparse score floor even on a short turnaround. Without
        # a LADD flag use the same floor as two short anonymous fragments.
        if min(e.pia_flights, e.real_flights) <= 2 and not e.away_switch_airports:
            extra = 1.5 if e.ladd else 3
            return assessment.score < policy.minimum_model_score + extra
    if e.pia_flights >= 5 or e.fast:
        return False
    if e.real_flights >= 5 and (
        e.speed_difference <= 0.15 or (agrees and assessment.signature >= 1)
    ):
        return False
    return not agrees or assessment.score < policy.minimum_model_score + 3


def confirmed_history(
    decision: Decision,
    flights: int,
    assessment: Assessment | None,
    policy: Policy,
    *,
    evidence: Evidence | None = None,
) -> bool:
    """The ordinary ranking has already passed both score thresholds."""
    d = decision
    repeated = d.matches >= 2 and d.switches - d.matches <= 1
    profile = d.profile_adjustment >= 1.5
    agrees = assessment is not None and assessment.evidence.real == d.predicted_icao
    if evidence is not None:
        if weak_shuttle(evidence, assessment, policy) or (
            d.matches <= 2 and sparse_pair(evidence, assessment, policy)
        ):
            return False
        # A single airport match cannot resolve an equipment conflict
        # without a positive measurement for the selected aircraft.
        if (
            d.matches <= 1
            and d.profile_adjustment < 0
            and (not agrees or assessment.signature <= 0)
        ):
            return False
        # Different aircraft can serve the same group of airports. If
        # both speed estimates disagree, require a close contact before
        # overruling a rival from the independent history ranking.
        if (
            assessment is not None
            and not agrees
            and not evidence.nearby
            and evidence.speed_difference > 0.15
        ):
            return False
        # Repeated returns to the same small group of airports can
        # accumulate a high score while many transitions are missing.
        # Do not override the independent ranking on that basis alone.
        if (
            not evidence.ladd
            and d.switches - d.matches >= 3
            and 4 * d.matches < 3 * d.switches
            and (not agrees or (assessment.score < 0 and assessment.signature <= 0))
        ):
            return False
        # Aircraft based at the same field can alternate on the same
        # routes for months. When all changes occur at home, a LADD
        # flag cannot resolve a disagreement between rankings.
        if (
            not agrees
            and repeated_base(evidence)
            and assessment is not None
            and assessment.evidence.matches
            and assessment.score > 0
            and assessment.signature > 0
            and assessment.margin is not None
            and assessment.margin >= policy.minimum_model_margin
        ):
            return False
        if d.switches > d.matches and (not agrees or assessment.score < 0):
            home_conflict = not agrees and not evidence.away_switch_airports
            if evidence.speed_difference > 0.2 or (
                d.shared_routes <= 2 and (not evidence.ladd or home_conflict)
            ):
                return False
        # Winning a weak field is insufficient when the daily measurements
        # disagree and very few routes link the two histories.
        if (
            agrees
            and assessment.score < 0
            and assessment.signature <= -2
            and d.shared_routes <= 2
        ):
            return False
        # At a shared base even a single quick turn can be coincidental.
        # A poor fit for every candidate needs corroboration from the
        # selected aircraft's measurements or a broader set of routes.
        if (
            d.switches >= 4
            and d.shared_routes <= 3
            and evidence.fast < 2
            and not (evidence.away_switch_airports or evidence.breaks)
            and assessment is not None
            and assessment.score < 0
            and (not agrees or assessment.signature < 0)
        ):
            return False
        if not (evidence.away_switch_airports or evidence.breaks or evidence.fast):
            if not agrees and d.shared_routes <= 2:
                return False
            if (
                d.matches < 5
                and d.shared_routes < 4
                and (not agrees or assessment.score < 0)
            ):
                return False
        # With no corroborating measurements, a very short block can
        # happen to fit both sides of another aircraft's gap. Keep the
        # same score floor as a sparse model-only assignment.
        if (
            flights < 5
            and d.matches <= 2
            and d.profile_adjustment <= 0
            and agrees
            and assessment.signature <= 0
            and assessment.score < policy.minimum_model_score + 1.5
        ):
            return False
    # After several well-aligned changes, an incomplete mask can
    # disagree with the ranking of the observed timeline.
    if (
        profile
        and d.shared_routes
        and d.matches >= 4
        and d.switches <= 1.5 * d.matches
        and flights >= 6
    ):
        return True
    if not agrees:
        return False
    e, score, lead, signature = assessment
    if lead is not None and lead <= 0:
        return False
    if confident_match(assessment, policy):
        return True
    # A short series of circuits may have no point-to-point routes.
    # Look for several quick returns and repaired gaps, including a
    # matched stop away from either base. Repetition at one hub is common.
    if (
        profile
        and (lead is None or lead >= policy.minimum_model_margin)
        and e.fast >= 4
        and e.breaks >= 3
        and e.away_switch_airports
        and e.shortest_hours <= 0.25
        and e.longest_hours <= 7 * 24
        and e.speed_difference <= 0.05
    ):
        return True
    if (
        d.profile_adjustment >= 0
        and signature >= 2
        and score >= max(2, policy.minimum_model_score)
        and d.shared_routes >= 5
    ):
        return True
    if (
        repeated
        and d.matches >= 4
        and flights >= 10
        and d.score >= policy.minimum_score + policy.minimum_margin
    ):
        return True
    clear = lead is None or lead >= 1
    if d.switches == 1:
        # Two aircraft in a fleet can use the same routes and change over
        # at home. Without a close contact or independent measurements,
        # require the full lead over the next aircraft.
        if (
            not (e.nearby or e.fast or e.away_switch_airports)
            and signature < 1
            and lead is not None
            and lead < policy.minimum_model_margin
        ):
            return False
        return flights >= 10 and (
            (clear and (profile or signature >= 1) and score >= 1)
            or (
                profile
                and e.nearby > 0
                and e.shortest_hours <= 12
                and e.shared_routes >= 2
                and e.footprint >= 0.35
                and score >= 0.5
                and (lead is None or lead >= policy.minimum_model_margin)
            )
        )
    if min(flights, e.real_flights) < 10:
        return (
            profile
            and clear
            and score >= 1
            and (flights >= 6 or (signature >= 1.5 and repeated and score >= 1.5))
        )
    return score >= 0.5 and (
        (clear and (profile or signature >= 1)) or (repeated and d.shared_routes > 0)
    )


class HistoryReview:
    """Use fixed flight observations to challenge or corroborate decisions."""

    def __init__(self, solver: IdentitySolver):
        self.solver = solver

    def competing_equipment(
        self,
        selected: list[Evidence],
        forbidden: Mapping[str, str],
    ) -> set[str]:
        """Check for a rival whose equipment fits at least as well.

        A long break can suppress the right aircraft's history score.
        For a few slow connections, compare the two sets of measurements
        independently of the gaps. A rival must share a route and meet
        the alias at every change. Score all pairs in one batch.
        """
        model = self.solver.history_model
        if not model or not model.signatures:
            return set()
        pairs = []
        proposed = {}
        for e in selected:
            if e.fast or e.switches > 3:
                continue
            for rival in self.solver.evidence.get(e.pia, ()):
                if (
                    rival.real not in (e.real, forbidden.get(e.pia))
                    and rival.matches == rival.switches > 0
                    and rival.shared_routes
                    and not self.solver._unreliable_history(rival)
                ):
                    if e.pia not in proposed:
                        proposed[e.pia] = len(pairs)
                        pairs.append(e)
                    pairs.append(rival)
        if not pairs:
            return set()
        scores = model.signatures.scores(pairs)
        return {
            e.pia
            for k, e in enumerate(pairs)
            if k != proposed[e.pia] and scores[k] >= max(3, scores[proposed[e.pia]])
        }

    def uncertain_returns(self, e: Evidence, winner: Assessment | None) -> bool:
        """Check repeated returns or a dispute about an incomplete timeline.

        Completely unrelated aircraft can both start and end every trip
        at their base. When using the trained ranker, require either a
        clear win there or consistent cruise measurements on multiple
        dates. Check the measurements also when slow, incomplete airport
        connections point to a different aircraft from the ranker.
        Never transfer the rival's measurements to the proposed aircraft.
        """
        model = self.solver.history_model
        if not model or (model.extended and not self.solver.model_pairs):
            return False
        disputed = (
            2 <= e.matches < e.switches
            and not e.fast
            and winner is not None
            and winner.evidence.real != e.real
        )
        if not (repeated_base(e) or disputed):
            return False
        if (
            winner
            and winner.evidence.real == e.real
            and confident_match(winner, Policy())
        ):
            return False
        altitudes = self.solver.altitudes
        return altitudes is None or not altitudes.supports_registration(
            self.solver.index.aliases[e.pia], e.real
        )

    def competing_returns(self, e: Evidence, forbidden: str | None) -> bool:
        """Challenge a single slow round trip when another history fits twice.

        A pair of distant contacts at a base and one shared route can look
        conclusive in isolation. A second aircraft that also shares a route
        and connects at every change leaves that interpretation in doubt.
        """
        if (
            e.switches != 2
            or e.matches != 2
            or e.same_base
            or e.shared_routes > 1
            or e.fast
            or e.nearby
            or e.breaks
            or e.away_switch_airports
            or e.shared_callsigns
        ):
            return False
        return any(
            rival.real not in (e.real, forbidden)
            and rival.matches == rival.switches >= 4
            and rival.shared_routes
            and not self.solver._unreliable_history(rival)
            for rival in self.solver.evidence[e.pia]
        )

    def assess(
        self,
        winners: Mapping[str, Assessment],
    ) -> dict[str, Assessment]:
        """Keep the best challenger even if it cannot win on its own."""
        return {
            i: found
            for i, found in winners.items()
            if i not in self.solver.known
            and (
                not self.solver.targets.get(i)
                or i in self.solver.corrections.shortened
                or i in self.solver.corrections.omitted_digit
            )
            and not self.solver._unreliable_history(found.evidence)
            and (
                self.solver.supported(found.evidence)
                or self._model_route(found)
                or (i, found.evidence.real) in self.solver.repeated_endpoints
            )
        }

    def _model_route(self, assessment: Assessment) -> bool:
        """Repeated routes need corroboration outside the flight history.

        Rotating fleet designators can share many routes and identical
        transponders. Do not infer these changes without a matching switch.
        """
        e = assessment.evidence
        return (
            self.solver.history_model is not None
            and self.solver.history_model.extended
            and e.switches <= 2
            and e.shared_routes >= 3
            and e.footprint >= 0.25
            and assessment.signature >= 1
            and not self.solver.index.aliases[e.pia].changing_designators
        )

    def competing_alias(
        self, e: Evidence, assessment: Assessment | None, policy: Policy
    ) -> bool:
        """Screen weak ordinary matches during a possible series of changes.

        An unmatched boundary in a short fragment needs either a close
        endpoint, or a credible model result and enough repaired gaps to
        account for it. For longer fragments, repeated aligned switches
        across a diverse route network can also establish continuity.
        """
        if e.pia not in self.solver.index.short_connections:
            return False
        agrees = assessment is not None and assessment.evidence.real == e.real
        alias = self.solver.index.aliases[e.pia]
        missing = e.switches - e.matches
        # If two thirds of the endpoints are at one base, circuits can
        # make several different aircraft look like a continuous history.
        local = alias.airports[alias.base] * 3 >= 4 * len(alias.flights)
        # Even without a common route, the other alias may explain a
        # gap better than a single airport, an unmatched boundary at
        # home or an ordinary address last seen many weeks ago.
        fragile = (
            (local and e.pia_flights < 10)
            or (e.shared_airports <= 1 and e.matches <= 1 and not e.nearby)
            or (e.matches <= 1 and e.shortest_hours >= 14 * 24)
            # Several ordinary fleet aircraft can fly the same schedule
            # with identical equipment. For a short non-LADD match, look
            # for a quick change or a longer block repairing a broken trip.
            or (
                not e.ladd
                and not e.fast
                and e.pia_flights < 10
                and e.matches <= 2
                and (e.pia_flights < 5 or not e.breaks)
            )
            or (
                missing
                and e.pia_flights < 10
                and (
                    (not e.nearby and not e.fast and not e.away_switch_airports)
                    # One quick, close handoff can occur even on unrelated
                    # aircraft. Check the measurements of this candidate,
                    # not the measurements of a different model winner.
                    or (e.matches == 1 and agrees and assessment.signature < 0)
                    # A rapid change on a shared route can explain several
                    # apparent switches with another local aircraft.
                    or (not e.ladd and e.pia in self.solver.index.rapid_alternatives)
                )
            )
        )
        if fragile and (
            not agrees or not confident_match(assessment, policy, extra=1.5)
        ):
            return True
        if e.pia not in self.solver.index.rapid_alternatives:
            return False
        confident = agrees and confident_match(assessment, policy)
        if missing and not e.nearby and min(e.pia_flights, e.real_flights) < 10:
            return not confident or e.breaks < missing
        if not missing and e.matches >= 4 and e.shared_routes >= 3:
            return False
        return not e.fast and e.breaks <= missing and not confident

    def _needs_corroboration(
        self, alias: str, decision: Decision, assessment: Assessment | None
    ) -> bool:
        """Flag a near tie between poor explanations of an incomplete timeline.

        Even a long sequence of local flights can fit more than one
        aircraft. In this case require consistent measurements across
        several dates or another independently confirmed alias.
        """
        if (
            decision.switches <= decision.matches
            or assessment is None
            or assessment.evidence.real != decision.predicted_icao
            or assessment.score >= 0
            or assessment.margin is None
            or assessment.margin >= 1
        ):
            return False
        altitudes = self.solver.altitudes
        return altitudes is None or not altitudes.supports_registration(
            self.solver.index.aliases[alias], decision.predicted_icao
        )

    def review(
        self,
        choices: dict[str, Decision],
        assessments: Mapping[str, Assessment] | None,
        policy: Policy,
    ) -> None:
        """Review isolated assignments with little independent support.

        None selects the flight-only check. With a model, an empty
        ranking means that no available pair passed its screening.
        """
        uncertain = []
        confirmed = set()
        for i, d in choices.items():
            if d.reason == "known" or (
                d.reason == "registration" and policy.use_registered_histories
            ):
                confirmed.add(d.predicted_icao)
            if (
                d.reason != "history"
                or d.supporting_alias
                or self.solver.targets.get(i)
                or d.predicted_icao in self.solver.seed_legs
            ):
                continue
            evidence = next(
                (
                    e
                    for e in self.solver.evidence.get(i, ())
                    if e.real == d.predicted_icao
                ),
                None,
            )
            assessment = assessments.get(i) if assessments is not None else None
            if d.shared_callsigns:
                # A single service number can rotate between several
                # aircraft. On short aliases respect a competing winner
                # from the flight model even after the callsign bonus.
                if (
                    evidence
                    and evidence.pia_flights < 10
                    and not evidence.scheduled_handoff
                    and assessment
                    and assessment.evidence.real != d.predicted_icao
                ):
                    d.reason = "uncertain_history"
                continue
            change = self.solver.model_changes.get((i, d.predicted_icao))
            if (
                change == "single_stop"
                and d.score >= max(18, policy.minimum_score)
                and d.margin >= max(4, policy.minimum_margin)
                and d.profile_adjustment >= 0
                and not d.joint
            ):
                continue
            if change in UNSUPPORTED_CHANGES:
                d.reason = change
                continue
            if evidence and evidence.shared_callsigns:
                evidence = self.solver._scoring_evidence(evidence, policy)
            if assessments is None:
                if evidence and uncertain_without_model(evidence, d, policy):
                    d.reason = "uncertain_history"
                continue
            if evidence and self.competing_alias(evidence, assessment, policy):
                # A rejected fragment cannot lend support to a second
                # uncertain alias at the same airport.
                d.reason = "competing_alias"
                continue
            if self._needs_corroboration(i, d, assessment) or not confirmed_history(
                d,
                len(self.solver.index.aliases[i].flights),
                assessment,
                policy,
                evidence=evidence,
            ):
                uncertain.append(d)
            elif (
                policy.use_history_anchors
                and d.matches >= 2
                and d.shared_routes
                and d.score >= policy.minimum_score + policy.minimum_margin
                and d.margin >= 2 * policy.minimum_margin
            ):
                confirmed.add(d.predicted_icao)
        # A second alias may independently establish use of this aircraft.
        # Never let two uncertain results corroborate each other.
        for d in uncertain:
            if (
                d.predicted_icao in confirmed
                and d.shared_routes
                and (
                    d.profile_adjustment >= 1.5
                    or (d.matches >= 2 and d.switches - d.matches <= 1)
                )
            ):
                continue
            d.reason = "uncertain_history"

    def reason(
        self,
        assessment: Assessment,
        policy: Policy,
        adjustment: float,
        recent: ChangeScores | None = None,
    ) -> str | None:
        """Use additional endpoint evidence only for the original winner.

        This cannot change the ranking or widen a margin. The diagnostic
        score and margin always show the unadjusted model result.
        """
        e, score, margin, signature = assessment
        if e.matches <= 2 and sparse_pair(e, assessment, policy):
            return None
        if self.competing_alias(e, assessment, policy):
            return None
        change = self.solver.model_changes.get((e.pia, e.real))
        if change in UNSUPPORTED_CHANGES or not (
            self.solver.supported(e) or self._model_route(assessment)
        ):
            return None
        # On sparse histories a large lead over unconvincing alternatives
        # does not establish the winner's absolute quality.
        n = min(e.pia_flights, e.real_flights)
        supported_route = e.shared_routes >= 3 and signature >= 2
        extra = (0.5 if supported_route else 1.5) if n < 10 else 0
        # A short block at one end of an unflagged history has only one
        # boundary. Without a quick turn, require the same additional
        # evidence over the runner-up as over the absolute cutoff.
        isolated = e.switches == 1 and not (e.fast or e.ladd or e.shared_callsigns)
        if (
            confident_match(assessment, policy, extra=extra if isolated else 0)
            and score >= policy.minimum_model_score + extra
        ):
            return "model_history"
        # Closing a gap away from both bases is much more distinctive
        # than two switches at a hub. Require both ends to agree and a
        # measured profile to back up any exception on a short history.
        if (
            e.switches == e.matches == 2
            and e.breaks
            and e.away_switch_airports
            and e.nearby
            and n >= 5
            and e.longest_hours <= 14 * 24
            and e.speed_difference <= 0.05
            and adjustment >= 1.5
            and signature >= 2
            and score >= max(2.5, policy.minimum_model_score + 0.5)
            and (
                margin is None or margin >= max(2.5, policy.minimum_model_margin - 0.5)
            )
            and not self.solver.index.aliases[e.pia].changing_designators
        ):
            return "away_repair"
        if change == "regional_change" and (
            signature >= 1.5
            and score >= max(1, policy.minimum_model_score - 1)
            and (margin is None or margin >= max(3, policy.minimum_model_margin))
        ):
            return change
        if change == "home_change" and (
            adjustment >= 1.5
            and signature >= 2
            and score >= max(-0.5, policy.minimum_model_score - 2.5)
            and (margin is None or margin >= max(4, policy.minimum_model_margin))
        ):
            return change
        if change == "measured_change" and (
            adjustment >= 2
            and signature >= -0.5
            and score >= max(-0.5, policy.minimum_model_score - 2.5)
            and (margin is None or margin >= max(2, policy.minimum_model_margin - 1))
            and self.solver.history_model is not None
            and self.solver.history_model.signatures is not None
            and self.solver.history_model.signatures.measurements.matches_performance(
                e,
                confirmed=(
                    recent is not None
                    and recent.confirms(2)
                    and e.relative_gap <= 0.5
                    and (margin is None or margin >= 4)
                ),
            )
        ):
            return change
        if change == "scheduled_block" and (
            adjustment >= 1.5
            and signature >= 3
            and score >= max(-0.5, policy.minimum_model_score - 2.5)
            and (margin is None or margin >= max(5, policy.minimum_model_margin))
            and self.solver.altitudes is not None
            and self.solver.altitudes.confirms_gap(
                self.solver.index.aliases[e.pia], e.real
            )
        ):
            return change
        return None

    def _confirm_endpoint(
        self,
        assessment: Assessment,
        policy: Policy,
        profiles: Mapping[str, Profile],
        recent: ChangeScores | None,
    ) -> bool:
        e, score, margin, signature = assessment
        if (
            (e.pia, e.real) not in self.solver.repeated_endpoints
            or not policy.profile_weight
            or not recent
            or not recent.confirms()
            or signature < 0
            or score < max(0, policy.minimum_model_score - 2)
        ):
            return False
        a, b = profiles.get(e.pia), profiles.get(e.real)
        if (
            not a
            or not b
            or None in (a.nic_baro, a.sda, a.nac_v, b.nac_v)
            or (a.nic_baro, a.sda, a.nav_modes, a.nav_qnh)
            != (b.nic_baro, b.sda, b.nav_modes, b.nav_qnh)
            or min(a.max_height, b.max_height) <= 0
            or abs(a.max_height - b.max_height) > 3000
        ):
            return False
        # An old zero velocity rating can coexist with agreement on the
        # dates closest to the change. Require a much wider lead and a
        # shorter gap for any conflict with the full-history profile.
        lead = max(3, policy.minimum_model_margin)
        if compatibility(a, b) < 0:
            if margin is None or 0 not in (a.nac_v, b.nac_v) or e.longest_hours > 24:
                return False
            lead = max(6, lead)
        return margin is None or margin >= lead

    def add(
        self,
        choices: dict[str, Decision],
        assessments: Mapping[str, Assessment],
        policy: Policy,
        profiles: Mapping[str, Profile],
    ) -> None:
        """A model assignment cannot support another, or displace an earlier one."""
        pending = {"weak_evidence", "ambiguous", "no_candidate"}
        pairs = [
            e
            for e, *_ in assessments.values()
            if choices[e.pia].reason in pending
            and (
                (e.pia, e.real) in self.solver.repeated_endpoints
                or self.solver.model_changes.get((e.pia, e.real)) == "measured_change"
            )
        ]
        signatures = self.solver.history_model.signatures if pairs else None
        checks = signatures.change_scores(pairs) if signatures else {}
        for i, assessment in assessments.items():
            if choices[i].reason not in pending:
                continue
            e, score, margin, _ = assessment
            adjustment = policy.profile_weight * compatibility(
                profiles.get(i), profiles.get(e.real)
            )
            recent = checks.get((i, e.real))
            reason = (
                self.reason(assessment, policy, adjustment, recent)
                if adjustment >= 0
                else None
            )
            if reason is None and self._confirm_endpoint(
                assessment, policy, profiles, recent
            ):
                reason = "repeated_endpoint"
            if reason is None:
                continue
            inconsistent = (
                self.solver.altitudes is not None
                and policy.profile_weight > 0
                and self.solver.altitudes.doubtful(self.solver.index.aliases[i], e.real)
            )
            choices[i] = Decision(
                e.real,
                "inconsistent_altitude" if inconsistent else reason,
                score,
                margin,
                e.switches,
                e.matches,
                e.shared_airports,
                e.shared_routes,
                e.shared_callsigns,
                profile_adjustment=adjustment,
            )
        self.solver._reject_overlaps(choices)
