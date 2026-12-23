"""Check the timing of a registration change and report links across it."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator, Mapping
from datetime import date, timedelta
from itertools import pairwise
from math import hypot
from pathlib import Path

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.airframes import (
    _KEY,
    CHANGE_SCHEMA,
    _identity,
    _ordered_registrations,
    _RegistrationChange,
)
from pia.handoffs import _path, recording
from pia.history import (
    _DAY_MS,
    Evidence,
    History,
    HistoryIndex,
    Leg,
    _distance,
    histories,
    prepare_history,
)
from pia.rebroadcasts import displacement

_EPOCH = date(1970, 1, 1)


def _multiple_addresses(register: pl.DataFrame, claims: set[str]) -> set[str]:
    """Flag a claimed address when a registered airframe has another code.

    More than two codes, overlapping snapshots or reuse can prevent
    ordering. They can still make a registration alone ambiguous. Require
    valid numbers and a complete matching airframe key on both rows.
    """
    if not claims:
        return set()
    keys = register.filter(pl.col("icao").is_in(sorted(claims))).select(_KEY).unique()
    rows = register.join(keys, on=list(_KEY), how="semi")
    codes = defaultdict(set)
    for code, tail, *fields in (
        rows.select("icao", "registration_number", *_KEY).unique().iter_rows()
    ):
        if key := _identity(code, tail, fields):
            codes[key].add(code)
    return {
        code for group in codes.values() if len(group) > 1 for code in claims & group
    }


def _observed_limits(
    register: pl.DataFrame, codes: set[str]
) -> dict[str, tuple[date, date]]:
    """Find the first and last reliable observations across *all* uses.

    A change recorded for one aircraft need not apply to another using
    the same address. Count every snapshot, including those outside the
    change. Leave incomplete and contradictory histories out of this test.
    """
    if not codes:
        return {}
    dates = defaultdict(dict)
    invalid = set()
    rows = register.filter(pl.col("icao").is_in(sorted(codes)))
    for code, tail, day, *fields in rows.select(
        "icao", "registration_number", "day", *_KEY
    ).iter_rows():
        identity = _identity(code, tail, fields)
        if not day or not identity or dates[code].setdefault(day, identity) != identity:
            invalid.add(code)
    return {
        code: (min(days), max(days))
        for code, days in dates.items()
        if code not in invalid
    }


class RegistrationPeriods:
    """Challenge a match to the wrong address of the right aircraft.

    The dated register establishes the order. Use actual flights on at
    least two days on each side for the boundary. A certificate date alone
    cannot tell us when the aircraft started flying under a new address.
    """

    def __init__(self, register: pl.DataFrame, claims: set[str] | None = None):
        columns = {"icao", "registration_number", "day", *_KEY}
        valid = columns.issubset(register.columns) and not register.is_empty()
        self._serials = (
            register.select("icao", "registration_number", "serial_number")
            if valid
            else None
        )
        self.previous: dict[str, str] = {}
        self._boundaries: dict[str, tuple[int, int]] = {}
        self._reused: dict[str, list[_RegistrationChange]] = defaultdict(list)
        if valid:
            self._read_changes(register)
        self._limits = _observed_limits(register, set(self._reused))
        self.following = {j: i for i, j in self.previous.items()}
        self.addresses = self.previous.keys() | self.following.keys()
        self.additional = (
            _multiple_addresses(register, claims - self.addresses)
            if valid and claims
            else set()
        )
        self.spans: dict[str, tuple[int, int]] = {}
        self._flights: dict[str, tuple[int, int]] = {}

    def _read_changes(self, register: pl.DataFrame) -> None:
        ambiguous = []
        for change in _ordered_registrations(register, allow_chains=True):
            if not change.unique:
                ambiguous.append(change)
                continue
            self.previous[change.new] = change.old
            self._boundaries[change.new] = (
                (change.last_old - _EPOCH).days,
                (change.first_new - _EPOCH).days,
            )
        codes = {c for pair in ambiguous for c in (pair.old, pair.new)}
        counts = self.serial_counts(codes)
        for pair in ambiguous:
            if counts.get(pair.old, 0) > 1 or counts.get(pair.new, 0) > 1:
                self._reused[pair.old].append(pair)
                self._reused[pair.new].append(pair)

    def serial_counts(self, targets: set[str]) -> dict[str, int]:
        """Count distinct serial numbers recorded for each matching address.

        An address can move between airframes. Repeated register snapshots
        or edits to a model name alone do not establish such a change.
        """
        if self._serials is None or not targets:
            return {}
        rows = self._serials.filter(pl.col("icao").is_in(sorted(targets)))
        serials = defaultdict(set)
        for code, tail, value in rows.drop_nulls().iter_rows():
            serial = str(value).strip().upper()
            if serial in {"", "NONE", "UNKNOWN", "N/A", "0"}:
                continue
            if n_number_to_icao(tail) == code:
                serials[code].add(serial)
        return {code: len(values) for code, values in serials.items()}

    def observe(self, legs: pl.DataFrame, ids: set[str]) -> None:
        if not (wanted := (self.addresses & ids) | (self._reused.keys() & ids)):
            return
        day = pl.col("start") // _DAY_MS
        dates = (
            legs.filter(pl.col("icao").is_in(sorted(wanted)))
            .group_by("icao")
            .agg(
                pl.col("start").min(),
                pl.col("end").max(),
                day.n_unique().alias("days"),
            )
        )
        for code, first, last, days in dates.iter_rows():
            self._flights[code] = first, last
            if days >= 2 and code in self.addresses:
                self.spans[code] = first // _DAY_MS, last // _DAY_MS

    def _crosses_reuse(
        self, target: str, first: int, last: int, start: int, end: int
    ) -> bool:
        """Check for an unsupported history at a change involving address reuse.

        Challenge a history entirely outside both the registered and
        observed flight dates on the wrong side of a switch. The change
        must account for that endpoint across all uses of the address.
        Also check for an exposed end on a history that spans the change.
        Neither case establishes an alternative address.
        """
        left, right = first // _DAY_MS, last // _DAY_MS
        limits = self._limits.get(target)
        for pair in self._reused.get(target, ()):
            after = (pair.first_new - _EPOCH).days
            if (
                target == pair.new
                and limits
                and pair.first_new == limits[0]
                and right < min(after, start // _DAY_MS)
            ):
                return True
            if (
                target == pair.old
                and limits
                and pair.last_old == limits[1]
                and left > max((pair.last_old - _EPOCH).days, end // _DAY_MS)
            ):
                return True
            if left < after < right:
                if target == pair.old:
                    if end // _DAY_MS <= after and end < last:
                        return True
                elif (
                    first < start and start // _DAY_MS >= (pair.last_old - _EPOCH).days
                ):
                    return True
        return False

    def uncertain(self, alias: History, target: str) -> bool:
        """Can the other registration explain a history at the changeover?

        When all alias flights fall between the two ordinary histories,
        even a perfect airport match can pick the wrong end. Require the
        proposed address to be closer in time than the alternative.
        If any part of the alias clearly falls on the other side of
        the registered change, withhold it. Where the register supports
        the match the gap must be at most half as long. Inside the
        unobserved interval require an order of magnitude difference.
        The one-hour allowance prevents very short gaps from dominating.
        """
        if target not in self._flights:
            return False
        start, end = self._flights[target]
        first, last = alias.starts[0], alias.flights[-1].end
        if self._crosses_reuse(target, first, last, start, end):
            return True
        old, new = self.previous.get(target), self.following.get(target)
        if old and last <= start:
            if old not in self.spans:
                return True
            gap, other = start - last, first - self._flights[old][1]
            later = target
        elif new and end <= first:
            if new not in self.spans:
                return True
            gap, other = first - end, self._flights[new][0] - last
            later = new
        else:
            return False
        # Observation days show the order of registrations. They can
        # precede or follow the actual change in transmitted address.
        before, after = self._boundaries[later]
        left, right = first // _DAY_MS, last // _DAY_MS
        # Even a same-day turn at one end cannot settle the registration
        # of an entire history extending into the other recorded period.
        if target == later:
            if left < before:
                return True
            supported = right >= after
        else:
            if right > after:
                return True
            supported = left <= before
        hour = _DAY_MS // 24
        return other + hour < (2 if supported else 10) * (gap + hour)

    def closer_aliases(
        self, targets: Mapping[str, str], histories: Mapping[str, History]
    ) -> Iterator[tuple[str, str]]:
        """Yield (subject, witness) for a split between successive registrations.

        The nearest flight on the other registration may itself be under
        an alias. Compare adjacent aliases in the gap between the two
        ordinary histories. The caller checks direct evidence on both links.
        """
        groups = defaultdict(list)
        for alias, target in targets.items():
            if target in self.spans and alias in histories:
                groups[target].append(histories[alias])

        hour = _DAY_MS // 24
        for later in groups:
            earlier = self.previous.get(later)
            if earlier is None or earlier not in groups:
                continue
            end = self._flights[earlier][1]
            start = self._flights[later][0]
            if end >= start:
                continue
            ordered = sorted(
                groups[earlier] + groups[later], key=lambda h: (h.starts[0], h.icao)
            )
            for left, right in pairwise(ordered):
                if targets[left.icao] != earlier or targets[right.icao] != later:
                    continue
                gap = right.starts[0] - left.flights[-1].end
                if not (
                    end <= left.starts[0] < right.starts[0]
                    and right.flights[-1].end <= start
                    and 0 <= gap <= 90 * _DAY_MS
                ):
                    continue
                # As in uncertain(), soften sub-hour differences. Require
                # the other alias to be more than twice as close.
                if 2 * (gap + hour) < left.starts[0] - end + hour:
                    yield left.icao, right.icao
                if 2 * (gap + hour) < start - right.flights[-1].end + hour:
                    yield right.icao, left.icao

    def contradicts(self, alias: History, target: str) -> bool:
        if target not in self.spans:
            return False
        first = alias.starts[0] // _DAY_MS
        last = alias.flights[-1].end // _DAY_MS
        # The proposed ordinary address must have stopped before the
        # alternative started. Do not guess during the unobserved gap.
        start, end = self.spans[target]
        new = self.following.get(target)
        if new and new in self.spans and end < first:
            return end < self.spans[new][0] < last
        old = self.previous.get(target)
        if old and old in self.spans:
            return last < start and first < self.spans[old][1] < start
        return False


def _candidates(index, evidence, decisions):
    occupied = set(decisions.filter("accepted")["predicted_icao"])
    for i in decisions.filter(
        ~pl.col("accepted"),
        pl.col("registration_candidates") == 0,
        pl.col("reason").is_in(["weak_evidence", "no_candidate", "ambiguous"]),
    )["pia_icao"]:
        a = index.aliases.get(i)
        if (
            not a
            or not a.valid
            or a.stale_timing
            or a.category not in {"A2", "A3"}
            or len(a.flights) < 3
            or len(a.specific) != 1
            or any(f.callsign not in a.specific for f in a.flights)
        ):
            continue
        call = a.flights[0].callsign
        if index.by_callsign[call] != {i} or index.ordinary_by_callsign.get(call):
            continue
        possible = {
            e.real
            for e in evidence.get(i, ())
            if e.same_base
            and e.matches >= 2
            and e.shared_routes >= 2
            and e.real_flights >= 20
            and not e.stale_timing
        } - occupied
        if len(possible) >= 2:
            yield i, possible


def _changes(register: pl.DataFrame, codes: set[str]):
    """Join on the complete airframe key and reject overlapping or ambiguous use."""
    wanted = register.filter(pl.col("icao").is_in(sorted(codes)))
    others = register.filter(~pl.col("icao").is_in(sorted(codes))).join(
        wanted.select(_KEY).unique(), on=list(_KEY), how="semi"
    )
    observations = defaultdict(lambda: defaultdict(list))
    by_code = defaultdict(list)
    for code, reg, day, cert, *fields in (
        pl.concat([wanted, others])
        .select("icao", "registration_number", "day", "certificate_issue_date", *_KEY)
        .iter_rows()
    ):
        key = _identity(code, reg, fields)
        observations[key][code].append(day)
        by_code[code].append((key, day, cert))
    for key, records in observations.items():
        if not key or len(records) != 2 or not records.keys() <= codes:
            continue
        if any(None in days for days in records.values()):
            continue
        x, y = sorted(records, key=lambda k: min(records[k]))
        change = min(records[y])
        if max(records[x]) >= change or any(k != key for k, _, _ in by_code[y]):
            continue
        # The former address can later be reassigned. Only use the history
        # before another certificate and the observation of that certificate.
        later = [t for k, d, cert in by_code[x] if k != key for t in (d, cert)]
        if None not in later:
            yield x, y, min(records[x]), change, min(later, default=date.max)


def _bracketed(block: list[Leg], ordinary: History, base: str) -> bool:
    """Check both sides of an uninterrupted trip using the same registration."""
    first, last = block[0], block[-1]
    pos = bisect_left(ordinary.starts, first.start)
    if not 0 < pos < len(ordinary.flights):
        return False
    before, after = ordinary.flights[pos - 1 : pos + 1]
    return (
        ordinary.valid
        and ordinary.category == first.category
        and ordinary.base == base
        and len(ordinary.flights) >= 20
        and sum(n_number_to_icao(f.callsign) == ordinary.icao for f in ordinary.flights)
        >= 0.9 * len(ordinary.flights)
        and first.origin == base
        and all(
            x.destination and x.destination == y.origin
            for x, y in pairwise([before, *block, after])
        )
        and all(n_number_to_icao(f.callsign) == ordinary.icao for f in (before, after))
        and 0 <= first.start - before.end <= 7 * _DAY_MS
        and 0 <= after.start - last.end <= 30 * _DAY_MS
        and max(_distance(before, first), _distance(last, after)) <= 2
        and all(
            f.origin
            and f.destination
            and tuple(sorted((f.origin, f.destination))) in ordinary.routes
            for f in block
        )
    )


def _parked(last: Leg, following: Leg, root: Path) -> bool:
    """Require repeated direct, stationary reports at the final address change."""
    code = following.icao
    # Bound the search by a flight in the selected horizon, including when
    # the one-hour search window crosses midnight on the last available day.
    through = min(last.end + 3_600_000, following.start)
    left = recording(
        last._replace(end=min(through, (last.end // _DAY_MS + 1) * _DAY_MS - 1)), root
    )
    if not left or len(left.points) < 2 or left.calls.keys() != {last.callsign}:
        return False
    a, b = left.points[-2:]
    if not last.end <= b.time <= last.end + 900_000:
        return False
    for day in range(last.end // _DAY_MS, through // _DAY_MS + 1):
        if not _path(root, day, code).is_file():
            continue
        right = recording(
            last._replace(
                icao=code,
                start=max(day * _DAY_MS, last.end),
                end=min(through, (day + 1) * _DAY_MS - 1),
            ),
            root,
        )
        if (
            not right
            or len(right.points) < 2
            or any(n_number_to_icao(c) != code for c in right.calls)
        ):
            return False
        c, d = right.points[:2]
        return a.time + 5000 <= b.time < c.time <= d.time - 5000 and all(
            p.altitude == 0
            and p.speed == 0
            and hypot(*displacement(b.report(), p.report())) <= 10
            for p in (a, b, c, d)
        )
    return False


def linked_transfers(
    index: HistoryIndex,
    evidence: Mapping[str, list[Evidence]],
    decisions: pl.DataFrame,
    register: pl.DataFrame,
    ordinary: pl.LazyFrame,
    root: Path,
) -> pl.DataFrame:
    """Report two distinct targets only when both periods are independently supported.

    A register snapshot nominates a gap, never an exact transfer time. The
    ordinary histories must change within a fortnight of one another around
    that snapshot. Neither address can identify the full alias history.
    """
    pairs = dict(_candidates(index, evidence, decisions))
    empty = pl.DataFrame(schema=CHANGE_SCHEMA)
    if not pairs or not {"day", "certificate_issue_date"} <= set(register.columns):
        return empty
    changes = list(_changes(register, set().union(*pairs.values())))
    targets = {j for x, y, *_ in changes for j in (x, y)}
    if not targets:
        return empty
    data = ordinary.filter(pl.col("icao").is_in(sorted(targets))).collect(
        engine="streaming"
    )
    observed = {h.icao: h for h in histories(prepare_history(data))}
    rows = []
    for i, options in pairs.items():
        a = index.aliases[i]
        days = [_EPOCH + timedelta(days=t // _DAY_MS) for t in a.starts]
        for x, y, start, change, reuse in changes:
            if (
                not {x, y} <= options & observed.keys()
                or not start <= days[0] < change < days[-1] < reuse
            ):
                continue
            old, new = observed[x], observed[y]
            pivot = (change - _EPOCH).days * _DAY_MS
            split = bisect_left(a.starts, pivot)
            cut = bisect_left(old.starts, pivot)
            if not cut or not old.valid or not new.valid:
                continue
            # Do not let a later aircraft flying under a recycled address
            # supply the earlier base, routes, or return flight.
            prior = History(old.flights[:cut])
            earlier = prior.flights[-1]
            end = a.flights[-1].end
            if (
                not pivot - 14 * _DAY_MS
                <= earlier.end
                <= pivot
                <= new.starts[0]
                <= earlier.end + 14 * _DAY_MS
                or (cut < len(old.starts) and old.starts[cut] <= end)
                or not _bracketed(a.flights[:split], prior, a.base)
                or not _bracketed(a.flights[split:], new, a.base)
            ):
                continue
            following = new.flights[bisect_left(new.starts, a.starts[-1])]
            if not _parked(a.flights[-1], following, root):
                continue
            rows.append(
                (i, x, y, days[split - 1], days[split], len(set(days)), len(days))
            )
    return (
        pl.DataFrame(rows, schema=CHANGE_SCHEMA, orient="row")
        .filter(
            pl.len().over("pia_icao") == 1,
            pl.len().over("earlier_icao") == 1,
            pl.len().over("later_icao") == 1,
        )
        .sort("pia_icao")
    )
