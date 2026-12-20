"""Optional ranker for masked flight histories. No address or callsign features."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from itertools import pairwise
from math import isfinite, nan
from pathlib import Path
from typing import NamedTuple

import numpy as np

from aircraft.registration import n_number_to_icao
from pia.history import _DAY_MS, Evidence, History, _designator, _distance
from pia.scoring import history_score
from pia.signature_model import SignatureModel

UNSUPPORTED_CHANGES = frozenset(
    {"distant_gap", "fleet_gap", "conflicting_anchor", "inconsistent_speed"}
)

_COLUMNS = (
    "ladd",
    "switches",
    "matches",
    "breaks",
    "shared_airports",
    "footprint",
    "same_base",
    "longest_hours",
    "shortest_hours",
    "nearby",
    "close",
    "fast",
    "recency",
    "shared_routes",
    "route_footprint",
    "away_switch_airports",
    "relative_gap",
    "speed_difference",
    "pia_flights",
    "real_flights",
    "match_ratio",
    "net_repairs",
    "missing",
    "history_score",
)
_EXTENDED = _COLUMNS + (
    "pia_hours",
    "real_hours",
    "pia_airports",
    "real_airports",
    "pia_routes",
    "real_routes",
    "pia_home",
    "real_home",
    "pia_shared_stops",
    "real_shared_stops",
    "pia_shared_trips",
    "real_shared_trips",
    "real_at_pia_home",
    "pia_at_real_home",
    "median_speed_difference",
    "peak_speed_difference",
)


def features(e: Evidence) -> tuple[float, ...]:
    """Use the same fields for synthetic changes and actual observations."""
    anonymous = replace(
        e, shared_callsigns=0, recent_callsign=False, persistent_callsign=None
    )
    missing = e.switches - e.matches
    return (
        e.ladd,
        e.switches,
        e.matches,
        e.breaks,
        e.shared_airports,
        e.footprint,
        e.same_base,
        e.longest_hours,
        e.shortest_hours,
        e.nearby,
        e.close,
        e.fast,
        e.recency,
        e.shared_routes,
        e.route_footprint,
        e.away_switch_airports,
        e.relative_gap,
        e.speed_difference,
        e.pia_flights,
        e.real_flights,
        e.matches / e.switches,
        e.breaks - missing,
        missing,
        history_score(anonymous),
    )


def context(a: History, b: History) -> tuple[float, ...]:
    """Keep small summaries before the ordinary flight batch is released."""
    airports = a.airports.keys() & b.airports.keys()
    routes = a.routes.keys() & b.routes.keys()
    n, m = len(a.flights), len(b.flights)
    speeds = (nan, nan)
    if a.speeds and b.speeds:
        speeds = tuple(abs(x - y) for x, y in zip(a.speeds, b.speeds, strict=True))
    return (
        a.span_hours,
        b.span_hours,
        len(a.airports),
        len(b.airports),
        len(a.routes),
        len(b.routes),
        a.airports[a.base] / (2 * n),
        b.airports[b.base] / (2 * m),
        sum(a.airports[k] for k in airports) / (2 * n),
        sum(b.airports[k] for k in airports) / (2 * m),
        sum(a.routes[k] for k in routes) / n,
        sum(b.routes[k] for k in routes) / m,
        b.airports[a.base] / m,
        a.airports[b.base] / n,
        *speeds,
    )


def _gap_fraction(h: History) -> float:
    gaps = sum(
        1
        for x, y in pairwise(h.flights)
        if x.destination and y.origin and x.destination != y.origin
    )
    return gaps / len(h.flights)


def _regional_change(a: History, b: History, distance: float) -> bool:
    """Truncated tracks can snap to different airports.

    Allow a wider gap only when both histories already contain frequent
    gaps of their own. Unknown airports supply no support.
    """
    if distance <= 2:
        return True
    if distance > 100:
        return False
    return _gap_fraction(a) >= 0.25 and _gap_fraction(b) >= 0.25


def repeated_endpoint(alias: History, ordinary: History, e: Evidence) -> bool:
    """A missing return leg can leave two successive arrivals or departures.

    Restrict this explanation to two long, consistently labelled histories
    with frequent coverage gaps. Require an ordinary registration broadcast
    by the aircraft itself. A shared fleet designator is insufficient.
    """
    if (
        e.switches != 1
        or e.matches
        or e.longest_hours > 72
        or e.speed_difference > 0.06
        or e.shared_airports < 8
        or e.shared_routes < 4
        or e.footprint < 0.3
        or min(e.pia_flights, e.real_flights) < 25
        or alias.category != "A1"
        or ordinary.category != "A1"
        or len(ordinary.callsigns) != 1
        or n_number_to_icao(next(iter(ordinary.callsigns))) != ordinary.icao
    ):
        return False
    a, b = sorted((alias, ordinary), key=lambda h: h.starts[0])
    end, start = a.flights[-1], b.flights[0]
    if (
        not end.destination
        or not start.origin
        or (end.origin != start.origin and end.destination != start.destination)
        or _distance(end, start) > 300
    ):
        return False
    for h in (a, b):
        if (
            h.span_hours < 30 * 24
            or len(h.callsigns) != 1
            or sum(bool(f.callsign) for f in h.flights) < 0.8 * len(h.flights)
            or not h.speeds
            or h.speeds[0] < 300
        ):
            return False
    gaps = _gap_fraction(a), _gap_fraction(b)
    return min(gaps) >= 0.1 and max(gaps) >= 0.25


def _scheduled_block(a: History, b: History, e: Evidence) -> bool:
    """A busy operator's flight numbers identify a fleet, at most.

    Check for one uninterrupted block inside an observed gap between
    services. The solver separately checks measurements of the aircraft.
    """
    if (
        e.pia_flights < 300
        or e.real_flights < 600
        or not e.matches
        or e.longest_hours > 60 * 24
        or e.shortest_hours > 24
        or e.shared_airports < 60
        or e.shared_routes < 60
        or e.footprint < 0.65
        or e.speed_difference > 0.05
        or not a.speeds
        or not b.speeds
        or a.span_hours < 90 * 24
    ):
        return False
    common = a.changing_designators & b.changing_designators
    if len(common) != 1:
        return False
    calls = [{c for c in h.callsign_days if _designator(c) in common} for h in (a, b)]
    shared = len(calls[0] & calls[1])
    if shared < 200 or shared < 0.9 * min(map(len, calls)):
        return False
    k = bisect_left(b.starts, a.starts[0])
    if not 0 < k < len(b.flights) or b.starts[k] < a.flights[-1].end:
        return False
    ends = (b.flights[k - 1], a.flights[0]), (a.flights[-1], b.flights[k])
    return all(_distance(x, y) <= 50 for x, y in ends) and any(
        x.destination and x.destination == y.origin and 0 <= y.start - x.end <= _DAY_MS
        for x, y in ends
    )


def distant_gap(a: History, b: History, e: Evidence) -> bool:
    """Does a proposed change require a long, unobserved flight?

    Fleet aircraft can share routes and equipment. A single matching
    airport a week or more apart supplies little evidence for a second
    change hundreds of kilometres away. Missing positions are neutral.
    """
    if e.switches > 2 or e.matches == e.switches:
        return False
    outer, inner = (a, b) if a.starts[0] < b.starts[0] else (b, a)
    if e.switches == 1:
        distance = _distance(outer.flights[-1], inner.flights[0])
        return isfinite(distance) and distance >= 500
    if e.matches and e.longest_hours < 7 * 24:
        return False
    k = bisect_left(outer.starts, inner.starts[0])
    left = outer.flights[k - 1], inner.flights[0]
    right = inner.flights[-1], outer.flights[k]
    distant = False
    for landing, takeoff in (left, right):
        if landing.destination and landing.destination == takeoff.origin:
            if takeoff.start - landing.end < 7 * _DAY_MS:
                return False
        else:
            distance = _distance(landing, takeoff)
            distant |= isfinite(distance) and distance >= 500
    return distant


def _conflicting_anchor(b: History) -> bool:
    """Check whether the ordinary address repeatedly names several *other* aircraft.

    A registration can change before the transponder is reprogrammed. One
    alternative name or an isolated spelling error is insufficient to rule
    out the address. Several repeated names leave a single switch ambiguous.
    """
    names = {s: n_number_to_icao(s) for s in b.callsigns if s.startswith("N")}
    if b.icao in names.values() or len(set(names.values()) - {None}) < 2:
        return False
    days = defaultdict(set)
    for leg in b.flights:
        if code := names.get(leg.callsign):
            days[code].add(leg.start // _DAY_MS)
    return sum(len(v) >= 2 for v in days.values()) >= 2


def _fleet_gap(a: History, b: History, e: Evidence) -> bool:
    """Challenge a single change between two busy schedules.

    Aircraft in a fleet can fly many of the same routes with the same
    equipment. A matching airport can also be inferred from a truncated
    track. Require a plausible handoff at the actual change of address.
    """
    if (
        min(e.pia_flights, e.real_flights) < 100
        or e.shared_routes < 5
        or not b.specific
    ):
        return False
    first, second = (a, b) if a.starts[0] < b.starts[0] else (b, a)
    distance = _distance(first.flights[-1], second.flights[0])
    if e.matches and not (
        (isfinite(distance) and distance > 10 and not e.fast)
        or (e.longest_hours >= 7 * 24 and e.relative_gap >= 10)
    ):
        return False
    prefixes = Counter(
        prefix
        for f in b.flights
        if f.callsign in b.specific and (prefix := _designator(f.callsign))
    )
    return max(prefixes.values(), default=0) * 5 >= len(b.flights) * 4


def observed_change(a: History, b: History, e: Evidence) -> str | None:
    """Extra checks made while the complete ordinary timeline is available."""
    if e.switches == 2 and _scheduled_block(a, b, e):
        return "scheduled_block"
    if distant_gap(a, b, e):
        return "distant_gap"
    if e.switches == 1 and not e.shared_callsigns:
        if _conflicting_anchor(b):
            return "conflicting_anchor"
        if _fleet_gap(a, b, e):
            return "fleet_gap"
        # A matching airport can be inferred from widely separated
        # positions. With no LADD flag or shared call, challenge a lone
        # change after several days if *both* speed estimates disagree.
        if not e.ladd and e.longest_hours >= 72 and e.speed_difference >= 0.1:
            first, second = (a, b) if a.starts[0] < b.starts[0] else (b, a)
            distance = _distance(first.flights[-1], second.flights[0])
            if isfinite(distance) and distance > 10:
                return "inconsistent_speed"
    if (
        e.switches != 1
        or min(e.pia_flights, e.real_flights) < 10
        or e.shared_airports < 2
        or e.speed_difference > 0.05
        or a.changing_designators
    ):
        return None
    first, second = (a, b) if a.starts[0] < b.starts[0] else (b, a)
    arrival, departure = first.flights[-1], second.flights[0]
    if not arrival.destination or not departure.origin:
        return None
    # Both addresses visit this airport just once, connecting an arrival
    # and a departure. Many jets pass through a busy field in a day.
    # Only confirm an existing high-margin history at a very close stop.
    if (
        first is a
        and e.away_switch_airports
        and e.close
        and e.shortest_hours <= 2
        and a.span_hours >= 24
        and e.real_flights >= 100
        and a.category == b.category
        and a.category in {"A2", "A3"}
        and a.airports[arrival.destination] == b.airports[departure.origin] == 1
        and a.speeds
        and b.speeds
        and min(a.speeds[0], b.speeds[0]) >= 400
    ):
        return "single_stop"
    if e.footprint < 0.35 or b.changing_designators:
        return None
    distance = _distance(arrival, departure)
    if e.matches:
        if a.base != arrival.destination or a.base != b.base:
            return None
        days = min(a.span_hours, b.span_hours) / 24
        interval = min(a.span_hours / e.pia_flights, b.span_hours / e.real_flights) / 24
        # An infrequent flier may return to the same field without ever
        # repeating a route. Require a long observation period on each side
        # and agreement on both speed measures, even if one is noisy.
        if (
            e.shared_airports >= 4
            and distance <= 10
            and e.shortest_hours <= 30 * 24
            and e.relative_gap <= 2
            and days >= 240
            and interval >= 7
            and a.speeds
            and b.speeds
            and abs(a.speeds[0] - b.speeds[0]) <= 10
            and abs(a.speeds[1] - b.speeds[1]) <= 30
        ):
            return "home_change"
        # Local flights may have no long-distance speed estimate.
        # Use a direct measurement comparison over the two periods.
        if (
            a.category == b.category == "A1"
            and e.shared_routes
            and distance <= 3
            and e.shortest_hours <= 10 * 24
            and e.relative_gap <= 1
            and days >= 365
            and interval >= 6
        ):
            return "measured_change"
    elif (
        min(e.pia_flights, e.real_flights) >= 20
        and e.shared_airports >= 10
        and e.shared_routes >= 4
        and e.shortest_hours <= 7 * 24
        and a.speeds
        and b.speeds
        and _regional_change(a, b, distance)
    ):
        return "regional_change"
    return None


class ModelPair(NamedTuple):
    evidence: Evidence
    extra: tuple[float, ...]


class Assessment(NamedTuple):
    evidence: Evidence
    score: float
    margin: float | None
    signature: float = 0.0


class HistoryModel:
    """Score every competing ordinary history before applying any threshold.

    Scores are raw tree outputs. Their scale depends on training prevalence
    and masking strategy. They are not probabilities of a correct assignment.
    """

    def __init__(self, booster, signatures: SignatureModel | None = None):
        self.extended = booster.feature_name() == list(_EXTENDED)
        if (
            not self.extended
            and booster.feature_name() != list(_COLUMNS)
            or booster.num_model_per_iteration() != 1
        ):
            raise ValueError("Incompatible PIA history model")
        self._booster = booster
        self.signatures = signatures

    @classmethod
    def load(
        cls, path: Path, signatures: SignatureModel | None = None
    ) -> "HistoryModel":
        import lightgbm as lgb

        return cls(lgb.Booster(model_file=str(path)), signatures)

    def save(self, path: Path) -> None:
        self._booster.save_model(str(path))

    @classmethod
    def fit(cls, matrix: np.ndarray, labels: np.ndarray) -> "HistoryModel":
        import lightgbm as lgb

        columns = (
            _EXTENDED if matrix.shape == (len(labels), len(_EXTENDED)) else _COLUMNS
        )
        if matrix.shape != (len(labels), len(columns)) or set(np.unique(labels)) != {
            0,
            1,
        }:
            raise ValueError(
                "Expected masked history features with positive and negative pairs"
            )
        params = {
            "objective": "binary",
            "learning_rate": 0.075,
            "max_bin": 63,
            "num_leaves": 17,
            "min_data_in_leaf": 60,
            "lambda_l2": 3.0,
            "lambda_l1": 0.2,
            "feature_fraction": 0.75,
            "min_gain_to_split": 0.1,
            "num_threads": 3,
            "verbosity": -1,
            "max_delta_step": 2,
            "deterministic": True,
            "force_col_wise": True,
            "seed": 1937,
        }
        train = lgb.Dataset(
            matrix, label=labels, feature_name=list(columns), params=params
        )
        return cls(lgb.train(params, train, num_boost_round=182))

    def assess(
        self,
        evidence: Mapping[str, Iterable[Evidence]],
        forbidden: Mapping[str, str],
        *,
        pairs: list[ModelPair] | None = None,
    ) -> dict[str, Assessment]:
        # A stale timeline can cast doubt on a runner-up. The solver may
        # reject a winner with unreliable timing, but it must still compete.
        if self.extended and pairs is None:
            raise ValueError("Supply the extended model before adding flight batches")
        if not self.extended:
            pairs = [ModelPair(e, ()) for items in evidence.values() for e in items]
        selected = [
            p for p in pairs if p.evidence.real != forbidden.get(p.evidence.pia)
        ]
        rows = [p.evidence for p in selected]
        if not rows:
            return {}
        matrix = np.asarray(
            [features(e) + extra for e, extra in selected], dtype=np.float32
        )
        scores = self._booster.predict(matrix, raw_score=True, num_threads=3)
        signals = (
            self.signatures.scores(rows) if self.signatures else np.zeros(len(rows))
        )
        best = {}
        for e, value, signal in zip(rows, scores, signals, strict=True):
            score = float(value + 0.65 * signal)
            if not isfinite(score):
                raise ValueError("Nonfinite score in PIA history model")
            prior = best.get(e.pia)
            if prior is None:
                best[e.pia] = Assessment(e, score, None, float(signal))
            elif score > prior.score:
                best[e.pia] = Assessment(e, score, score - prior.score, float(signal))
            else:
                gap = prior.score - score
                if prior.margin is None or gap < prior.margin:
                    best[e.pia] = prior._replace(margin=gap)
        return best
