"""Date-specific evidence for conflicting registrations or flight times.

A whole-history decision stays unresolved. Report only directly observed
UTC dates, without extending a registration to gaps or overnight flights.
The separate airframe check can use an overnight flight's own callsign,
counting it exactly once on its departure date.
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import combinations, groupby
from typing import NamedTuple

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.airframes import _KEY, registered_airframes
from pia.history import (
    _DAY_MS,
    History,
    canonical_flights,
    canonical_icao,
    compatible_histories,
    histories,
    prepare_history,
)
from pia.rebroadcasts import neighbors

_SCHEMA = {
    "pia_icao": pl.String,
    "day": pl.Date,
    "predicted_icao": pl.String,
    "source": pl.String,
    "support_days": pl.UInt32,
    "flight_rows": pl.UInt32,
    "conflict": pl.String,
}


def registration_target(value: str, excluded: set[str]) -> str | None:
    """Exclude test callsigns and allocations corresponding to known aliases."""
    if value.strip().upper() in {"N12345", "N123AB"}:
        return None
    code = n_number_to_icao(value)
    return code if code and code not in excluded else None


def self_identified(h: History) -> bool:
    """The ordinary address transmitted its own registration on two dates."""
    codes = {call: registration_target(call, set()) for call in h.callsigns}
    if any(code and code != h.icao for code in codes.values()):
        return False
    return (
        len(
            {
                leg.start // _DAY_MS
                for leg in h.flights
                if codes.get(leg.callsign) == h.icao
            }
        )
        >= 2
    )


def conflicting_identity(h: History, excluded: set[str]) -> bool:
    """Does an ordinary address use another registration more than its own?

    An alternative alone may reflect a registration change. When it is
    one bit away, repeated broadcasts could also be reports of the same
    aircraft under two addresses. Neither case supplies a replacement.
    """
    codes = {
        call: address
        for call in h.callsigns
        if call.startswith("N") and (address := registration_target(call, excluded))
    }
    if not codes or all(code == h.icao for code in codes.values()):
        return False
    dates = defaultdict(set)
    for leg in h.flights:
        if code := codes.get(leg.callsign):
            dates[code].add(leg.start // _DAY_MS)
    own = dates.pop(h.icao, set())
    if not own:
        return any(
            len(days) >= 2 and code in neighbors(h.icao) for code, days in dates.items()
        )
    return len(own) >= 2 and any(
        len(days) > len(own) and len(days - own) >= 2 for days in dates.values()
    )


def transmitted_registrations(
    flights: pl.DataFrame,
    broadcasts: pl.DataFrame | None,
    catalogue: set[str],
    excluded: set[str],
    *,
    require_flights: bool = True,
) -> dict[str, dict[str, set[date]]]:
    """Deduplicate copies of the same registration by address and UTC date.

    An undated report can disagree with a label, but cannot supply an
    extra day of support. Keep its target even if its day set stays empty.
    """
    eligible = catalogue
    legs = None
    if require_flights:
        eligible = catalogue & set(flights["icao"]) if flights.height else set()
    if flights.height and "callsign" in flights:
        legs = flights.select(
            pl.col("icao").alias("pia_icao"),
            pl.col("callsign").cast(pl.String),
            (pl.col("takeoff_time").dt.epoch("ms") // 86_400_000)
            .cast(pl.Date)
            .alias("day"),
        )
    days = defaultdict(lambda: defaultdict(set))
    for observations in (legs, broadcasts):
        if observations is None:
            continue
        when = (
            pl.col("day").cast(pl.Date, strict=False)
            if "day" in observations
            else pl.lit(None, dtype=pl.Date)
        )
        for alias, call, day in (
            observations.select("pia_icao", "callsign", when)
            .drop_nulls(["pia_icao", "callsign"])
            .iter_rows()
        ):
            i = canonical_icao(alias)
            if i in eligible and (j := registration_target(call, excluded)):
                dates = days[i][j]
                if day is not None:
                    dates.add(day)
    return days


def _day(ms: int) -> date:
    return date(1970, 1, 1) + timedelta(days=ms // 86_400_000)


def certificate_broadcasts(
    aliases: dict[str, History],
    claims: dict[str, dict[str, set[date]]],
    register: pl.DataFrame,
    *,
    single_flights: set[str],
) -> set[tuple[str, str]]:
    """Check an isolated registration call against a dated certificate.

    On a long history require a later named flight, the exact issue date
    and a promptly recorded certificate. On a single flight require the
    certificate to have been on file before departure. Both cases require
    unique registration in both directions. The caller must also check
    for ordinary flights and competing broadcasts after the final batch.
    """
    columns = {"icao", "registration_number", "day", "certificate_issue_date", *_KEY}
    if not columns.issubset(register.columns):
        return set()
    users = Counter(j for targets in claims.values() for j in targets)
    starts = {}
    for i, targets in claims.items():
        h = aliases.get(i)
        if not h or len(targets) != 1:
            continue
        j, days = next(iter(targets.items()))
        if users[j] != 1 or len(days) != 1 or not h.category:
            continue
        if not h.valid or h.stale_timing or h.mixed_categories:
            continue
        first = _day(h.starts[0])
        when = next(iter(days))
        if i in single_flights:
            # Count the original rows. A coalesced history can hide two
            # overlapping records or a different ID on the same day.
            f = h.flights[0]
            if (
                when == first == _day(f.end)
                and f.start < f.end
                and h.callsigns == {f.callsign}
                and n_number_to_icao(f.callsign) == j
            ):
                starts[j] = i, first
        elif (
            len(h.flights) >= 10
            and (when - first).days >= 7
            and (_day(h.starts[-1]) - first).days >= 30
            and len({t // _DAY_MS for t in h.starts}) >= 3
            and any(
                _day(f.start) == when and n_number_to_icao(f.callsign) == j
                for f in h.flights
            )
        ):
            starts[j] = i, first
    if not starts:
        return set()
    selected = register.filter(pl.col("icao").is_in(list(starts)))
    valid = registered_airframes(selected, set(starts))
    related = register.join(selected.select(_KEY).unique(), on=list(_KEY), how="semi")
    unique = set(
        related.group_by(_KEY)
        .agg(pl.col("icao").n_unique())
        .filter(pl.col("icao") == 1)
        .select(_KEY)
        .rows()
    )
    confirmed = set()
    for j, key in valid.items():
        if key not in unique:
            continue
        i, first = starts[j]
        rows = selected.filter(pl.col("icao") == j)
        issue = rows["certificate_issue_date"].cast(pl.Date, strict=False)
        dates = rows["day"].cast(pl.Date, strict=False)
        if i in single_flights:
            if ((issue <= dates) & (dates < first)).any():
                confirmed.add((i, j))
            continue
        if set(issue) != {first} or dates.null_count():
            continue
        if 0 <= (dates.min() - first).days <= 14:
            confirmed.add((i, j))
    return confirmed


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


def unresolved_observations(
    pia: pl.DataFrame,
    decisions: pl.DataFrame,
    *,
    excluded_icaos: set[str],
    callsigns: pl.DataFrame | None = None,
    plans: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """List direct observations for review, including isolated or disputed dates.

    These are raw claims. They have passed neither the timeline checks nor the
    multi-day requirements in registration_days. A filing date can precede a
    flight, and even a correct registration need not apply to all flights.
    """
    reasons = dict(
        decisions.filter(~pl.col("accepted"), pl.col("registration_candidates") > 0)
        .select("pia_icao", "reason")
        .iter_rows()
    )
    excluded = {canonical_icao(i) for i in excluded_icaos} | set(decisions["pia_icao"])
    days = _observed_days(canonical_flights(pia), reasons, excluded, callsigns, plans)
    rows = [
        (i, day, j, "+".join(sorted(sources)), reasons[i])
        for i, dates in days.items()
        for day, signals in dates.items()
        for j, sources in signals.items()
    ]
    return pl.DataFrame(
        rows,
        orient="row",
        schema={
            "pia_icao": pl.String,
            "day": pl.Date,
            "observed_icao": pl.String,
            "source": pl.String,
            "reason": pl.String,
        },
    ).sort("pia_icao", "day", "observed_icao")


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


def _named_departures(history: History, days):
    """Only the registration actually carried by every departing flight.

    A daily observation alone cannot label a flight that crosses midnight.
    The callsign on the flight itself can corroborate a change of certificate.
    Check the complete flight interval, including claims on its arrival day.
    """
    for day, group in groupby(history.flights, key=lambda f: _day(f.start)):
        if len(days.get(day, {})) != 1:
            continue
        target = next(iter(days[day]))
        flights = list(group)
        if all(
            n_number_to_icao(f.callsign) == target
            and 0 < f.end - f.start < 86_400_000
            and not (days.get(_day(f.end), {}).keys() - {target})
            for f in flights
        ):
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
    return registration_reports(
        pia,
        ordinary,
        decisions,
        excluded_icaos=excluded_icaos,
        callsigns=callsigns,
        plans=plans,
    ).days


class RegistrationReports(NamedTuple):
    days: pl.DataFrame
    named_departures: pl.DataFrame


def registration_reports(
    pia: pl.DataFrame,
    ordinary: pl.LazyFrame,
    decisions: pl.DataFrame,
    *,
    excluded_icaos: set[str],
    callsigns: pl.DataFrame | None = None,
    plans: pl.DataFrame | None = None,
) -> RegistrationReports:
    """Check day and flight evidence against the same ordinary histories."""
    conflicts = decisions.filter(
        ~pl.col("accepted")
        & pl.col("reason").is_in(["conflicting_registrations", "registration_overlap"])
    )
    candidates = dict(
        conflicts.select("pia_icao", "registration_candidates").iter_rows()
    )
    reasons = dict(conflicts.select("pia_icao", "reason").iter_rows())
    if not candidates:
        return RegistrationReports(
            pl.DataFrame(schema=_SCHEMA), pl.DataFrame(schema=_SCHEMA)
        )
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
        return RegistrationReports(
            pl.DataFrame(schema=_SCHEMA), pl.DataFrame(schema=_SCHEMA)
        )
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
    # Normalize only the key while screening the cache. Materializing all
    # columns of the multi-year flight history here can consume several GB.
    address = pl.col("icao").str.strip_chars().str.to_lowercase()
    ordinary_rows = (
        ordinary.filter(address.is_in(sorted(targets)))
        .with_columns(address)
        .collect(engine="streaming")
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
    return RegistrationReports(
        _supported(signals, anchors, by_icao, reasons, counts),
        _supported(signals, anchors, by_icao, reasons, counts, named=True),
    )


def _supported(signals, anchors, by_icao, reasons, counts, *, named=False):
    claims = defaultdict(list)
    usable = set()
    blocked = set()
    for i, days in signals.items():
        h = by_icao.get(i)
        if not h or not h.valid or h.stale_timing:
            continue
        evidence = _named_departures(h, days) if named else _day_histories(h, set(days))
        for day, local in evidence:
            if len(days[day]) != 1:
                continue
            target = next(iter(days[day]))
            if any(
                not compatible_histories(local, anchor) for anchor in anchors[target]
            ):
                blocked.add((i, day))
                continue
            # Also screen an overnight flight against departures on the
            # following day, keeping its original date for the report.
            for touched in {day, _day(local.flights[-1].end)}:
                claims[touched, target].append((day, local))
            usable.add((i, day))
    for group in claims.values():
        for (first, a), (second, b) in combinations(group, 2):
            if not compatible_histories(a, b):
                blocked.update([(a.icao, first), (b.icao, second)])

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
                source = (
                    "flight_callsign" if named else "+".join(sorted(days[day][target]))
                )
                rows.append(
                    (i, day, target, source, len(dates), counts[i, day], reasons[i])
                )
    return pl.DataFrame(rows, schema=_SCHEMA, orient="row").sort("pia_icao", "day")
