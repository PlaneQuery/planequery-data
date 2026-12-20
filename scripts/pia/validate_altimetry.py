"""Test the cruise tiebreaker on disjoint pairs sharing a base and model.

For the long histories each group contributes at most one pair. Split both aircraft at the same
date. Test both permutations and, where possible, substitute a third aircraft
for one of the two candidates. No history scores or measurements are used
to select aircraft or split dates. This isolates the measurement check.

With a second altitude band, also simulate synchronized address changes
in the same groups. Report counts for the first eligible change separately
from an exhaustive stress test with many correlated cuts per group.
"""

import argparse
import json
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import combinations, groupby
from pathlib import Path
from random import Random
from statistics import median
from typing import NamedTuple

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.altimetry import (
    Altitudes,
    ChangeOffsets,
    distinct_changes,
    distinct_offsets,
    inconsistent_periods,
    separated_pairs,
    sustained_difference,
)


class Reading(NamedTuple):
    day: int
    value: float
    lower: bool
    reference: float | None
    follow: float | None


def _readings(cruise, lower):
    """Use the last year before the split and the first later cruise day."""
    days = sorted(cruise)
    for day in sorted(cruise.keys() | lower.keys()):
        left = bisect_left(days, day - 365)
        right = bisect_right(days, day)
        reference = None
        if right - left >= 6:
            reference = median(cruise[d] for d in days[max(left, right - 60) : right])
        nxt = bisect_left(days, day + 7)
        follow = None
        if nxt < len(days) and days[nxt] <= day + 120:
            follow = cruise[days[nxt]]
        low = day not in cruise
        yield Reading(day, (lower if low else cruise)[day], low, reference, follow)


def _tested(a, b, c, d):
    """Fill the unobserved interval with a simulated reassignment."""
    if (
        a.lower != c.lower
        or b.lower != d.lower
        or not 7 <= c.day - a.day <= 45
        or not 7 <= d.day - b.day <= 45
    ):
        return False

    def change(pre, post):
        return ChangeOffsets(
            pre.reference,
            pre.value,
            post.value,
            post.follow is not None and abs(post.follow - pre.value) <= 20,
        )

    return distinct_changes(change(a, c), change(b, d))


def _changes(groups, counts):
    """Test both permutations of every time-matched pair.

    Select the first trial by aircraft and date using only the information
    available before the gap and the sampling dates. The other trials may
    reuse both aircraft and days. Count groups affected by any reversal.
    """
    first = True
    stats = Counter()
    for x, y in combinations(groups, 2):
        xt, yt = [r.day for r in x], [r.day for r in y]
        for a in x:
            if a.reference is None or abs(a.value - a.reference) > 40:
                continue
            for b in y[bisect_left(yt, a.day - 2) : bisect_right(yt, a.day + 2)]:
                if (
                    b.reference is None
                    or abs(b.value - b.reference) > 40
                    or abs(a.reference - b.reference) < 70
                    or abs(a.value - b.value) < 65
                    or (a.value - b.value) * (a.reference - b.reference) <= 0
                ):
                    continue
                for c in x[bisect_left(xt, a.day + 7) : bisect_right(xt, a.day + 45)]:
                    lo = bisect_left(yt, max(b.day + 7, c.day - 2))
                    hi = bisect_right(yt, min(b.day + 45, c.day + 2))
                    for d in y[lo:hi]:
                        if c.follow is None and d.follow is None:
                            continue
                        # Keep a pair with matching bands in either order,
                        # even when *only* the incorrect order has coverage.
                        if a.lower + b.lower != c.lower + d.lower:
                            continue
                        right = _tested(a, b, c, d)
                        wrong = _tested(a, b, d, c)
                        stats["trials"] += 1
                        stats["correct"] += right
                        stats["reversed"] += wrong
                        if a.lower or b.lower:
                            stats["lower_trials"] += 1
                            stats["lower_correct"] += right
                            stats["lower_reversed"] += wrong
                        if first:
                            counts["first_trials"] += 1
                            counts["first_correct"] += right
                            counts["first_reversed"] += wrong
                            first = False
    for key, count in stats.items():
        counts["changes_" + key] += count
        counts["groups_with_" + key] += count > 0


def split(days: dict[str, list[int]]) -> tuple[str, str, int] | None:
    """Maximize the smallest number of observed days across all four sides."""
    best = None
    size = 39
    for a, b in combinations(sorted(days), 2):
        x, y = days[a], days[b]
        for k in range(min(len(x), len(y)) // 2, size, -1):
            start, end = max(x[k - 1], y[k - 1]), min(x[-k], y[-k])
            if start < end:
                best = a, b, (start + end) // 2
                size = k
                break
    return best


def _screen(records, members, rng, counts, *, extended=False):
    """Hide one contiguous block per aircraft and test its nearest periods."""
    codes = [i for i in members if len(records[i]) >= 8]
    rng.shuffle(codes)
    for n, code in enumerate(codes):
        observations = records[code]
        length = rng.choice([2, 12, 24, 40] if extended else [3, 4, 6, 8, 10, 16])
        if len(observations) < length + 8:
            continue
        start = rng.choice(
            [
                0,
                len(observations) - length,
                rng.randrange(1, len(observations) - length),
            ]
        )
        end = start + length
        sample = observations[start:end]
        lo, hi = sample[0][0] - 120, sample[-1][0] + 120
        windows = {"same": observations[:start] + observations[end:]}
        if len(codes) > 1:
            windows["other"] = records[codes[(n + 1) % len(codes)]]
        for key, others in windows.items():
            remaining = [v for day, v in others if lo <= day <= hi]
            if extended:
                key = "additional_" + key
            values = [v for _, v in sample]
            extreme = inconsistent_periods(values, remaining)
            original = extreme or distinct_offsets(values, remaining)
            if len(remaining) >= 3:
                counts[key + "_screened"] += 1
                counts[key + "_doubtful"] += original
            wider = (
                [v for day, v in others if lo - 120 <= day <= hi + 120]
                if length >= 4
                else remaining
            )
            if len(remaining) >= 3 or len(wider) >= 10:
                counts[key + "_available"] += 1
                counts[key + "_withheld"] += original or sustained_difference(
                    values, wider
                )
            if len(remaining) < 8:
                continue
            counts[key + "_tested"] += 1
            counts[key + "_rejected"] += extreme


def validate(
    selection: Path,
    altitudes: Path,
    seed: int = 420535,
    lower_altitudes: Path | None = None,
):
    ids = pl.read_parquet(selection, columns=["group", "icao"]).sort("group", "icao")
    if (
        ids.is_empty()
        or ids.null_count().sum_horizontal().item()
        or ids["icao"].n_unique() != len(ids)
    ):
        raise ValueError("Select disjoint groups of ordinary aircraft")
    frame = pl.read_parquet(altitudes).filter(
        pl.col("icao").is_in(ids["icao"].implode())
    )
    if frame.is_empty():
        raise ValueError("No observations for the selected aircraft")
    data = Altitudes(frame)
    lower = None
    if lower_altitudes:
        lower = Altitudes(
            pl.read_parquet(lower_altitudes).filter(
                pl.col("icao").is_in(ids["icao"].implode())
            )
        )
    records = defaultdict(list)
    for i, t, v in (
        frame.select("icao", pl.col("day").cast(pl.Date).cast(pl.Int32), "offset_ft")
        .sort("day")
        .iter_rows()
    ):
        records[i].append((t, v))
    rng = Random(seed)
    additional = Random(seed + 1)
    totals = Counter(groups=0, pairs=0, correct=0, wrong=0, absent=0, substitutes=0)
    for _, rows in groupby(ids.iter_rows(), key=lambda r: r[0]):
        available = {i: [day for day, _ in records[i]] for _, i in rows if i in records}
        _screen(records, available, rng, totals)
        _screen(records, available, additional, totals, extended=True)
        totals["groups"] += 1
        if lower is not None:
            _changes(
                [
                    list(_readings(data._days[i], lower._days.get(i, {})))
                    for i, days in available.items()
                    if len(days) >= 6
                ],
                totals,
            )
        if not (trial := split(available)):
            continue
        a, b, day = trial
        x = data.period(a, available[a][0], day, day)
        y = data.period(b, available[b][0], day, day)
        r = data.period(a, day + 1, available[a][-1], day)
        s = data.period(b, day + 1, available[b][-1], day)
        if not all((x, y, r, s)):
            continue
        totals["pairs"] += 1
        totals["correct"] += separated_pairs(x, y, r, s)
        totals["wrong"] += separated_pairs(x, y, s, r)
        for i in sorted(available.keys() - {a, b}):
            if other := data.period(i, day + 1, available[i][-1], day):
                totals["absent"] += 1
                totals["substitutes"] += separated_pairs(
                    x, y, r, other
                ) or separated_pairs(x, y, other, r)
                break
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--altitudes", type=Path, required=True)
    parser.add_argument("--lower-altitudes", type=Path)
    parser.add_argument("--seed", type=int, default=420535)
    print(json.dumps(validate(**vars(parser.parse_args())), indent=2, sort_keys=True))
