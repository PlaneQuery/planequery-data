"""Check changes filed strictly after the last observed flight.

These results have an explicit date range. They do not identify the user
of the address in later filings or establish when a reassignment occurred.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import date, timedelta
from typing import NamedTuple

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.history import History, canonical_icao

_DAY = 86_400_000


class Span(NamedTuple):
    real: str
    start: date
    end: date
    every_day: bool
    isolated: frozenset[str]


def _reports(rows, field, selected):
    result = defaultdict(list)
    if rows is None or "day" not in rows:
        return result
    counts = (
        pl.col("observations").cast(pl.Int64, strict=False)
        if "observations" in rows
        else pl.lit(None)
    )
    for address, value, day, n in rows.select(
        "pia_icao", field, pl.col("day").cast(pl.Date, strict=False), counts
    ).iter_rows():
        if address and value and (i := canonical_icao(address)) in selected:
            result[i].append((n_number_to_icao(value), day, n))
    return result


def registration_spans(
    aliases: Mapping[str, History],
    candidates: Mapping[str, set[str]],
    callsigns: pl.DataFrame | None,
    registrations: pl.DataFrame | None,
) -> dict[str, Span]:
    """Nominate the sole registration observed on the flights themselves.

    A route match may be dated when it was confirmed, rather than when
    the flight occurred. Only direct filings can bound an assignment.
    """
    if not candidates or registrations is None:
        return {}
    if "via_route" in registrations:
        registrations = registrations.filter(~pl.col("via_route").fill_null(False))
    filed = _reports(registrations, "registration", candidates)
    calls = _reports(callsigns, "callsign", candidates)
    spans = {}
    for i, records in filed.items():
        h = aliases[i]
        if not h.valid or h.stale_timing:
            continue
        actual = [
            j for f in h.flights if (j := n_number_to_icao(f.callsign)) in candidates[i]
        ]
        if len(actual) < 2 or len(set(actual)) != 1:
            continue
        real = actual[0]
        days = {
            date(1970, 1, 1) + timedelta(days=t // _DAY)
            for f in h.flights
            for t in (f.start, f.end)
        }
        first, last = min(days), max(days)
        other = {(j, d) for j, d, _ in records if j in candidates[i] and j != real}
        if not other or any(d is None or (d - last).days < 14 for _, d in other):
            continue
        plans = {d for j, d, _ in records if j == real}
        if not plans or None in plans or max(plans) >= min(d for _, d in other):
            continue
        broadcasts = {d for j, d, _ in calls[i] if j == real}
        if (
            None in broadcasts
            or not broadcasts & days
            or max(broadcasts) >= min(d for _, d in other)
        ):
            continue
        # Only a tiny, isolated minority of raw messages can be set
        # aside, never a conflicting flight, filing or ordinary history.
        stray = [(j, d, n) for j, d, n in calls[i] if j in candidates[i] and j != real]
        isolated = frozenset(j for j, _, _ in stray)
        if candidates[i] != {real} | {j for j, _ in other} | isolated:
            continue
        if stray:
            totals = Counter()
            for _, day, n in calls[i]:
                if n and n > 0:
                    totals[day] += n
            if (
                len(isolated) != len(stray)
                or isolated.intersection(j for j, _ in other)
                or any(
                    d is None
                    or not first < d < last
                    or n is None
                    or not 0 < n <= 10
                    or 10 * n > totals[d]
                    for _, d, n in stray
                )
            ):
                continue
        every_day = (
            not isolated
            and len(days) >= 4
            and days <= broadcasts | plans
            and min(len(plans & days), len(broadcasts & days)) >= 2
        )
        if every_day or len(plans & days) >= 10:
            spans[i] = Span(real, first, last, every_day, isolated)
    return spans
