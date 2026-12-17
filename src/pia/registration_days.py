"""Date-specific evidence for conflicting registrations or flight times.

A whole-history decision stays unresolved. Report only directly observed
UTC dates, without extending a registration to gaps or overnight flights.
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import combinations, groupby

import polars as pl

from pia.history import (
    History,
    canonical_flights,
    canonical_icao,
    compatible_histories,
    histories,
    prepare_history,
)
from pia.solver import registration_target

_SCHEMA = {
    "pia_icao": pl.String,
    "day": pl.Date,
    "predicted_icao": pl.String,
    "source": pl.String,
    "support_days": pl.UInt32,
    "flight_rows": pl.UInt32,
    "conflict": pl.String,
}


def _day(ms: int) -> date:
    return date(1970, 1, 1) + timedelta(days=ms // 86_400_000)


def _observed_days(pia, candidates, excluded, callsigns, plans):
    signals = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))

    def observe(i, value, day, source):
        if not i or not value:
            return
        alias = canonical_icao(i)
        if alias not in candidates:
            return
        if real := registration_target(value, excluded):
            if day is None:
                raise ValueError("Missing observation day for a registration")
            signals[alias][day][real].add(source)

    if "callsign" in pia:
        for i, call, ms in pia.select(
            "icao", "callsign", pl.col("takeoff_time").dt.epoch("ms")
        ).iter_rows():
            observe(i, call, _day(ms), "callsign")
    for frame, column, source in (
        (callsigns, "callsign", "callsign"),
        (plans, "registration", "flight_plan"),
    ):
        if frame is None:
            continue
        # A route match is dated when sufficient evidence accumulated.
        # It cannot establish which registration applied on that date.
        if source == "flight_plan" and "via_route" in frame:
            frame = frame.filter(~pl.col("via_route").fill_null(False))
        if "day" not in frame:
            raise ValueError("The registration day report requires a day column")
        for i, value, day in frame.select(
            "pia_icao", column, pl.col("day").cast(pl.Date)
        ).iter_rows():
            observe(i, value, day, source)

    return signals


def _day_histories(history: History, dates: set[date]):
    """Exclude every date touched by a flight that crosses midnight."""
    legs = defaultdict(list)
    blocked = set()
    for f in history.flights:
        first, last = _day(f.start), _day(f.end)
        if first != last or f.start >= f.end:
            blocked.update(d for d in dates if first <= d <= last)
        elif first in dates:
            legs[first].append(f)
    for day, flights in legs.items():
        if day not in blocked:
            yield day, History(flights)


def _isolated_days(days, anchors: list[History], other_claims: set[date]):
    """Split a single registration's support at every use of another address.

    A previous overlap means that agreement with the registration alone
    cannot resolve the history. Require a clear interval from the first
    supporting day to the last. An empty day breaks a run even if the PIA
    had no observations that day.
    """
    observed = sorted(days)
    separated = dict(days)
    for day in other_claims:
        separated[day] = {}
    for anchor in anchors:
        for flight in anchor.flights:
            start, end = _day(flight.start), _day(flight.end)
            if end < observed[0] or start > observed[-1]:
                continue
            separated[start] = {}
            # A long or overnight record can block several observed days.
            for day in observed[
                bisect_right(observed, start) : bisect_right(observed, end)
            ]:
                separated[day] = {}
    return separated


def registration_days(
    pia: pl.DataFrame,
    ordinary: pl.LazyFrame,
    decisions: pl.DataFrame,
    *,
    excluded_icaos: set[str],
    callsigns: pl.DataFrame | None = None,
    plans: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Use the same flights and observations as an unseeded IdentitySolver run.

    Require a single target on each reported day and agreement on at least
    two distinct flight days. An intervening contradiction breaks the run,
    even if there is no flight on the date of the contradiction.
    """
    conflicts = decisions.filter(
        ~pl.col("accepted")
        & pl.col("reason").is_in(["conflicting_registrations", "registration_overlap"])
    )
    candidates = dict(
        conflicts.select("pia_icao", "registration_candidates").iter_rows()
    )
    reasons = dict(conflicts.select("pia_icao", "reason").iter_rows())
    if not candidates:
        return pl.DataFrame(schema=_SCHEMA)
    excluded = {canonical_icao(i) for i in excluded_icaos} | set(decisions["pia_icao"])
    pia = canonical_flights(pia)
    subset = pia.filter(pl.col("icao").is_in(sorted(candidates)))
    observed = _observed_days(subset, candidates, excluded, callsigns, plans)
    claimed = defaultdict(lambda: defaultdict(set))
    signals = {}
    targets = set()
    for i, days in observed.items():
        reported = set()
        for day, row in days.items():
            for target in row:
                claimed[target][i].add(day)
                reported.add(target)
        # A claim can interrupt another alias even when an undated competitor
        # prevents reporting any dates for this alias itself.
        if len(reported) == candidates[i]:
            signals[i] = days
            targets.update(reported)
    if not signals:
        return pl.DataFrame(schema=_SCHEMA)
    assigned = dict(
        decisions.filter(
            pl.col("accepted") & pl.col("predicted_icao").is_in(sorted(targets))
        )
        .select("pia_icao", "predicted_icao")
        .iter_rows()
    )
    anchors = defaultdict(list)
    # Normalize the lazy input as the solver did before adding each batch.
    # All registration targets here are ordinary six-digit hex addresses.
    ordinary_rows = (
        ordinary.with_columns(pl.col("icao").str.strip_chars().str.to_lowercase())
        .filter(pl.col("icao").is_in(sorted(targets)))
        .collect()
    )
    for h in histories(prepare_history(ordinary_rows)):
        anchors[h.icao].append(h)
    relevant = pia.filter(
        pl.col("icao").is_in(sorted(assigned.keys() | signals.keys()))
    )
    by_icao = {h.icao: h for h in histories(prepare_history(relevant))}
    for alias, real in assigned.items():
        if alias in by_icao:
            anchors[real].append(by_icao[alias])

    # Where a single registration failed the whole-window timing check,
    # separate its observations from other uses of that registration.
    # Keep conflicting callsign or filing targets on their own timelines.
    for target in targets:
        group = claimed[target]
        for i in group.keys() & signals.keys():
            if reasons[i] != "registration_overlap":
                continue
            others = set().union(*(v for k, v in group.items() if k != i))
            signals[i] = (
                _isolated_days(signals[i], anchors[target], others)
                if anchors[target] and candidates[i] == 1
                else {}
            )

    # Keep original row counts even if the history builder coalesced duplicates.
    counts = Counter(
        (i, _day(ms))
        for i, ms in subset.select(
            "icao", pl.col("takeoff_time").dt.epoch("ms")
        ).iter_rows()
    )
    claims = defaultdict(list)
    usable = set()
    blocked = set()
    for i, days in signals.items():
        h = by_icao.get(i)
        if not h or not h.valid or h.stale_timing:
            continue
        for day, local in _day_histories(h, set(days)):
            if len(days[day]) != 1:
                continue
            target = next(iter(days[day]))
            if any(
                not compatible_histories(local, anchor) for anchor in anchors[target]
            ):
                blocked.add((i, day))
                continue
            claims[day, target].append(local)
            usable.add((i, day))
    for (day, _), group in claims.items():
        for a, b in combinations(group, 2):
            if not compatible_histories(a, b):
                blocked.update([(a.icao, day), (b.icao, day)])

    rows = []
    for i, days in signals.items():
        labels = {
            day: next(iter(row)) if len(row) == 1 and (i, day) not in blocked else None
            for day, row in days.items()
        }
        for target, run in groupby(sorted(days), key=labels.get):
            dates = [day for day in run if (i, day) in usable]
            if not target or len(dates) < 2:
                continue
            for day in dates:
                source = "+".join(sorted(days[day][target]))
                rows.append(
                    (i, day, target, source, len(dates), counts[i, day], reasons[i])
                )
    return pl.DataFrame(rows, schema=_SCHEMA, orient="row").sort("pia_icao", "day")
