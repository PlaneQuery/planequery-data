"""Use independent cruise measurements to distinguish close fleet candidates."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from statistics import median, quantiles
from typing import NamedTuple

import polars as pl

from pia.equipment import Profile, compatibility
from pia.history import Evidence, History, Leg, canonical_flights, histories_overlap

_DAY = 86_400_000


class ChangeOffsets(NamedTuple):
    reference: float
    before: float
    after: float
    confirmed: bool


def distinct_changes(left: ChangeOffsets, right: ChangeOffsets) -> bool:
    """The jets must stay well separated in the same order at each check."""
    if not left.confirmed and not right.confirmed:
        return False
    for change in (left, right):
        if (
            abs(change.before - change.after) > 10
            or abs(change.before - change.reference) > 40
            or abs(change.after - change.reference) > 40
        ):
            return False
    low, high = sorted((left, right))
    return (
        high.reference - low.reference >= 70
        and high.before - low.before >= 65
        and high.after - low.after >= 65
    )


class _DayIndex(Mapping[str, dict[int, float]]):
    """Keep all observations in columns and unpack only queried aircraft.

    Validate the whole input up front, including addresses the solver
    never needs. Polars preserves the original observation order within
    a group.
    """

    def __init__(self, frame: pl.DataFrame) -> None:
        observations = canonical_flights(
            frame.select(
                "icao", pl.col("day").cast(pl.Date).cast(pl.Int32), "offset_ft"
            )
        )
        valid = pl.col("day").is_not_null() & pl.col("offset_ft").is_between(
            -300, 300, closed="none"
        ).fill_null(False)
        grouped = observations.group_by("icao", maintain_order=True).agg(
            "day", "offset_ft", pl.col("day").n_unique().alias("n")
        )
        if (
            grouped["n"].sum() != len(observations)
            or not observations.select(valid.all()).item()
        ):
            raise ValueError("Expected one valid cruise offset per address-day")
        self._index = {code: i for i, code in enumerate(grouped["icao"])}
        self._values = grouped.select("day", "offset_ft")

    def __iter__(self) -> Iterator[str]:
        return iter(self._index)

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, code: str) -> dict[int, float]:
        days, offsets = self._values.row(self._index[code])
        return dict(zip(days, offsets, strict=True))


class Altitudes:
    """Day-balanced offsets in feet, relative to nearby aircraft."""

    def __init__(self, frame: pl.DataFrame):
        self._days = _DayIndex(frame)

    def _typical(
        self, codes: Iterable[str], start: int, end: int, *, minimum: int = 10
    ) -> float | None:
        values = defaultdict(list)
        for code in codes:
            for day, offset in self._days.get(code, {}).items():
                if start <= day <= end:
                    values[day].append(offset)
        if len(values) < minimum:
            return None
        # Equipment can change. Give preference to observations near the
        # period of interest and count each day once, even across aliases.
        days = sorted(values, key=lambda d: (abs(2 * d - start - end), d))
        return median(median(values[d]) for d in days[:60])

    def consistent_legs(self, legs: tuple[Leg, Leg, Leg, Leg]) -> bool:
        """Require a separate, similar cruise measurement on every leg.

        A late departure may first reach cruise on the following UTC day.
        Do not reuse that day for another leg or select just the most
        favorable measurement of an overnight flight.
        """
        offsets = []
        last_day = None
        for leg in legs:
            first, last = leg.start // _DAY, leg.end // _DAY
            if last_day is not None and first <= last_day:
                return False
            value = self._typical([leg.icao], first, last, minimum=1)
            if value is None:
                return False
            offsets.append(value)
            last_day = last
        return len(offsets) == 4 and max(offsets) - min(offsets) <= 30

    def confirms_series(self, left: History, right: History, real: str) -> bool:
        """Check both aliases and contemporary ordinary measurements."""
        values = []
        for h in (left, right):
            start = h.starts[0] // _DAY
            end = h.flights[-1].end // _DAY
            observed = self._typical([h.icao], start, end, minimum=5)
            ordinary = self._typical([real], start - 365, end + 365, minimum=20)
            if observed is None or ordinary is None:
                return False
            values.extend([observed, ordinary])
        return max(values) - min(values) <= 15

    def confirms_relocation(
        self, first: History, second: History, after: History
    ) -> bool:
        """Require a distinctive cruise offset across a change of base."""
        values = []
        for h in (first, second, after):
            start = h.starts[0] // _DAY
            end = h.flights[-1].end // _DAY
            values.append(
                [v for d, v in self._days.get(h.icao, {}).items() if start <= d <= end]
            )
        left, right, current = values
        if (
            min(len(left), len(right)) < 2
            or len(left) + len(right) < 6
            or len(current) < 5
        ):
            return False
        reference = median(left + right)
        return (
            abs(reference) >= 50
            and abs(median(left) - median(right)) <= 20
            and abs(reference - median(current)) <= 12
            and all(abs(v - reference) <= 35 for v in current)
        )

    def change_offsets(
        self,
        alias: History,
        real: str,
        previous_day: int,
        lower: "Altitudes | None" = None,
    ) -> ChangeOffsets | None:
        """Measure the exact last and first flight days of a fleet change.

        The ordinary address supplies a longer independent reference. Use
        the lower band only if both flights stayed below the cruise sample.
        """
        start = alias.starts[0] // _DAY
        end = alias.flights[-1].end // _DAY
        ordinary = self._days.get(real, {})
        hidden = self._days.get(alias.icao, {})
        if not 7 <= start - previous_day <= 45:
            return None
        for readings in (self, lower):
            if readings and any(
                start <= day <= end for day in readings._days.get(real, {})
            ):
                return None
        before = ordinary.get(previous_day)
        after = hidden.get(start)
        if lower and before is None and after is None:
            before = lower._days.get(real, {}).get(previous_day)
            after = lower._days.get(alias.icao, {}).get(start)
        if before is None or after is None:
            return None
        days = sorted(
            day for day in ordinary if previous_day - 365 <= day <= previous_day
        )
        if len(days) < 6:
            return None
        reference = median(ordinary[day] for day in days[-60:])
        # A later high-altitude day must agree on at least one of the two
        # aircraft. Check the next such day, without searching for a fit.
        follow = min(
            (d for d in hidden if start + 7 <= d <= min(start + 120, end)), default=None
        )
        confirmed = follow is not None and abs(hidden[follow] - before) <= 20
        return ChangeOffsets(reference, before, after, confirmed)

    def _nearby(
        self, alias: History, real: str, radius: int = 120
    ) -> tuple[list[float], list[float]]:
        start, end = alias.starts[0] // _DAY, alias.flights[-1].end // _DAY
        actual = {
            t: v for t, v in self._days.get(alias.icao, {}).items() if start <= t <= end
        }
        if not actual:
            return [], []
        # Compare against contemporary observations. The aircraft's bias
        # can change abruptly after maintenance or a registration transfer.
        lo, hi = min(actual) - radius, max(actual) + radius
        days = self._days.get(real, {})
        reference = [days[t] for t in sorted(days) if lo <= t <= hi]
        return [actual[t] for t in sorted(actual)], reference

    def contradicts(self, alias: History, real: str) -> bool:
        return inconsistent_periods(*self._nearby(alias, real))

    def doubtful(self, alias: History, real: str) -> bool:
        """Screen a history-only prediction, never promote a competing address."""
        observed, reference = self._nearby(alias, real)
        if inconsistent_periods(observed, reference) or distinct_offsets(
            observed, reference
        ):
            return True
        if len(observed) >= 4:
            # A longer reference window can supply observations across a
            # coverage gap. Sparse aliases still need contemporary support.
            _, reference = self._nearby(alias, real, radius=240)
        return sustained_difference(observed, reference)

    def supports_registration(self, alias: History, real: str) -> bool:
        observed, reference = self._nearby(alias, real)
        return (
            len(observed) >= 5
            and len(reference) >= 10
            and abs(median(observed) - median(reference)) <= 30
        )

    def supports_return(
        self, alias: History, real: str, radius: int, *, min_alias_days: int = 10
    ) -> bool:
        """Require a measured gap and a similar offset on the surrounding flights."""
        start, end = alias.starts[0] // _DAY, alias.flights[-1].end // _DAY
        if any(start < day < end for day in self._days.get(real, {})):
            return False
        actual, reference = self._nearby(alias, real, radius)
        return (
            len(actual) >= min_alias_days
            and len(reference) >= 10
            and abs(median(actual) - median(reference)) <= 15
            and not self.doubtful(alias, real)
        )

    def confirms_route_series(
        self, prior: History, middle: list[History], last: History
    ) -> bool:
        """Compare a gap against distinctive measurements on both sides."""

        def typical(h: History, days: int) -> float | None:
            return self._typical(
                [h.icao], h.starts[0] // _DAY, h.flights[-1].end // _DAY, minimum=days
            )

        before, after = typical(prior, 3), typical(last, 10)
        if (
            before is None
            or after is None
            or abs(after) < 50
            or abs(before - after) > 20
            or not middle
        ):
            return False
        for h in middle:
            value = typical(h, 1)
            if value is None or abs(value - after) > 30:
                return False
        observed = self._typical(
            [h.icao for h in middle],
            middle[0].starts[0] // _DAY,
            middle[-1].flights[-1].end // _DAY,
            minimum=5,
        )
        return observed is not None and abs(observed - after) <= 20

    def confirms_trip(
        self,
        alias: History,
        real: str,
        previous: History,
        following: History,
        *,
        rich: bool,
    ) -> bool:
        """Check a distinctive offset against three disjoint reference periods.

        Keep ordinary observations on both sides. For trips without several
        independent routes the offset must agree more closely throughout.
        """
        start, end = alias.starts[0] // _DAY, alias.flights[-1].end // _DAY
        actual = [
            x for d, x in self._days.get(alias.icao, {}).items() if start <= d <= end
        ]
        if len(actual) < (5 if rich else 3) or abs(median(actual)) < 70:
            return False
        before, after = [], []
        for day, value in self._days.get(real, {}).items():
            if start < day < end:
                return False
            if start - 180 <= day < start:
                before.append(value)
            if end < day <= end + 180:
                after.append(value)
        if min(len(before), len(after)) < 5 or len(before) + len(after) < 15:
            return False
        center = median(actual)
        reference = median(before + after)
        tolerance = 20 if rich else 10
        if (
            abs(reference - center) > tolerance
            or max(abs(median(side) - center) for side in (before, after))
            > (35 if rich else 15)
            or median(abs(value - reference) for value in actual) > tolerance + 5
            or self.doubtful(alias, real)
        ):
            return False
        for peer in (previous, following):
            lo = max(start - 180, peer.starts[0] // _DAY)
            hi = min(end + 180, peer.flights[-1].end // _DAY)
            values = [
                x
                for d, x in self._days.get(peer.icao, {}).items()
                if lo <= d <= hi and not start <= d <= end
            ]
            if len(values) < 5 or abs(median(values) - center) > tolerance:
                return False
        return True

    def confirms_gap(self, alias: History, real: str) -> bool:
        """Check a sustained change of address in a high-frequency fleet.

        Measure the ordinary address on either side of the gap. Days at
        either boundary may contain a change and must never count on both
        sides. Any ordinary measurement strictly inside the gap vetoes it.
        """
        start, end = alias.starts[0] // _DAY, alias.flights[-1].end // _DAY
        observations = self._days.get(alias.icao, {})
        before, after = [], []
        for day, offset in self._days.get(real, {}).items():
            if start < day < end:
                return False
            if start - 240 <= day < start:
                before.append(offset)
            if end < day <= end + 240:
                after.append(offset)
        if min(len(before), len(after)) < 10:
            return False
        during = [x for d, x in observations.items() if start <= d <= end]
        return similar_distributions(during, before + after)

    def halves(self, icao: str, start: int, end: int) -> tuple[float, float] | None:
        """Summarize the earlier and later observed days in a single period."""
        days = self._days.get(icao, {})
        offsets = [days[day] for day in sorted(days) if start <= day <= end]
        if len(offsets) < 40:
            return None
        middle = len(offsets) // 2
        return median(offsets[:middle]), median(offsets[middle:])

    def period(
        self, icao: str, start: int, end: int, change: int
    ) -> tuple[float, float] | None:
        """Limit each comparison to a year on either side of the handover."""
        return self.halves(icao, max(start, change - 365), min(end, change + 365))

    def confirms_pair(
        self, left: History, right: History, first: History, second: History
    ) -> bool:
        group = (left, right, first, second)
        # Keep both alternatives on the very same dates. A distant change
        # of equipment should not influence the permutation of the pair.
        a, b, c, _ = sorted(group, key=lambda h: h.starts[0])
        end = max(a.flights[-1].end, b.flights[-1].end)
        if end > c.starts[0]:
            return False
        change = (end + c.starts[0]) // (2 * _DAY)
        return separated_pairs(
            *(
                self.period(
                    h.icao, h.starts[0] // _DAY, h.flights[-1].end // _DAY, change
                )
                for h in group
            )
        )

    def prefer(
        self,
        alias: History,
        roots: tuple[str, str],
        witnesses: Mapping[str, list[str]],
    ) -> str | None:
        """Require the ordinary address and independent aliases to agree."""
        start = alias.starts[0] // _DAY
        end = alias.flights[-1].end // _DAY
        observed = self._typical([alias.icao], start, end)
        if observed is None:
            return None
        winners = set()
        for streams, tolerance in (({r: [r] for r in roots}, 30), (witnesses, 20)):
            gaps = []
            for real in roots:
                ref = self._typical(streams[real], start - 365, end + 365)
                if ref is None:
                    return None
                gaps.append((abs(observed - ref), real))
            (best, winner), (other, _) = sorted(gaps)
            if best > tolerance or other - best < 30:
                return None
            winners.add(winner)
        return next(iter(winners)) if len(winners) == 1 else None


def similar_distributions(observed: list[float], reference: list[float]) -> bool:
    """Require a distinctive spread and agreement across the distribution.

    Two groups of readings can move the median substantially when just a
    few days are added. Compare all twentieths, excluding the extremes.
    Narrow distributions around the fleet average supply little evidence.
    """
    if min(len(observed), len(reference)) < 90:
        return False
    a, b = (quantiles(x, n=20, method="inclusive") for x in (observed, reference))
    # Difference between the 80th and 20th percentiles, in feet.
    if min(a[15] - a[3], b[15] - b[3]) < 60:
        return False
    differences = [abs(x - y) for x, y in zip(a, b, strict=True)]
    return sum(differences) <= 10 * len(differences) and max(differences) <= 25


def inconsistent_periods(observed: list[float], reference: list[float]) -> bool:
    """Disqualify only large, persistent differences in the same period."""
    return (
        len(observed) >= 3
        and len(reference) >= 8
        and abs(median(observed) - median(reference)) >= 90
        and (
            min(observed) - max(reference) >= 40 or min(reference) - max(observed) >= 40
        )
    )


def distinct_offsets(observed: list[float], reference: list[float]) -> bool:
    """Abstain when two stable series are separated even across time.

    Input values must be chronological day medians. Changes in equipment
    or isolated extremes can shift a median. Compare both halves and reject
    noisy samples. This weaker check cannot overrule a registration.
    """
    size = min(len(observed), len(reference))
    if size < 3:
        return False
    left, right = median(observed), median(reference)
    if abs(left - right) < (60 if size == 3 else 30):
        return False
    return _separated(observed, reference, gap=25, noise=20)


def sustained_difference(observed: list[float], reference: list[float]) -> bool:
    """Use both halves of a well sampled ordinary history.

    With few alias observations require a large difference in *both*
    periods. For long stable histories a smaller persistent separation
    is informative, provided neither series has drifted by that amount.
    """
    if len(observed) < 2 or len(reference) < 10:
        return False
    if _separated(observed, reference, gap=60, noise=25):
        return True
    return (
        len(observed) >= 10
        and len(reference) >= 20
        and _separated(observed, reference, gap=15, noise=20, stable=True)
    )


def _separated(observed, reference, *, gap, noise, stable=False):
    left, right = median(observed), median(reference)
    if abs(left - right) < gap:
        return False
    periods = []
    for series, center in ((observed, left), (reference, right)):
        if median(abs(x - center) for x in series) > noise:
            return False
        middle = len(series) // 2
        early, late = median(series[:middle]), median(series[-middle:])
        if stable and abs(early - late) >= gap:
            return False
        periods.append((early, late))
    low, high = periods if left < right else reversed(periods)
    return min(high) - max(low) >= gap


def separated_pairs(
    left: tuple[float, float] | None,
    right: tuple[float, float] | None,
    first: tuple[float, float] | None,
    second: tuple[float, float] | None,
) -> bool:
    """All four windows of each match must agree, far from the other pair."""
    if not (left and right and first and second):
        return False
    a, b = left + first, right + second
    return (
        max(a) - min(a) <= 10
        and max(b) - min(b) <= 10
        and (min(a) - max(b) >= 25 or min(b) - max(a) >= 25)
    )


def _transition(e: Evidence) -> bool:
    return (
        not e.stale_timing
        and e.same_base
        and e.switches == e.matches == 1
        and e.longest_hours <= 14 * 24
        and min(e.pia_flights, e.real_flights) >= 100
        and e.shared_routes >= 20
        and e.footprint >= 0.4
        and e.speed_difference <= 0.1
    )


def paired_transitions(
    aliases: Mapping[str, History],
    ordinary: Mapping[str, History],
    evidence: Mapping[str, list[Evidence]],
    preferred: Mapping[str, str],
    occupied: set[str],
    profiles: Mapping[str, Profile],
    altitudes: Altitudes,
) -> list[dict[str, tuple[Evidence, str]]]:
    """Confirm a narrow joint win when two aircraft switch at the same base.

    Neither a single distinctive reading nor the rejection of one candidate
    can assign the other. Both permutations need strong independent history
    support and each side must be in use simultaneously with its competitor.
    """
    pairs = defaultdict(dict)
    for i, real in preferred.items():
        options = {e.real: e for e in evidence.get(i, ()) if _transition(e)}
        if (
            len(options) != 2
            or real not in options
            or options.keys() & occupied
            or options.keys() - ordinary.keys()
            or any(compatibility(profiles.get(i), profiles.get(r)) < 3 for r in options)
        ):
            continue
        pairs[frozenset(options)][i] = options[real]

    groups = []
    for members in pairs.values():
        if len(members) != 2:
            continue
        i, j = sorted(members)
        a, b = aliases[i], aliases[j]
        r, s = ordinary[preferred[i]], ordinary[preferred[j]]
        if (
            r.icao != s.icao
            and histories_overlap(a, b)
            and histories_overlap(r, s)
            and altitudes.confirms_pair(a, b, r, s)
        ):
            groups.append({i: (members[i], j), j: (members[j], i)})
    return groups
