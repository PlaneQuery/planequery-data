"""Match partial SFDPS updates to flights using both endpoints and actual times."""

import re
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from typing import NamedTuple
from xml.etree import ElementTree as ET

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.history import Evidence, compare, histories, prepare_history, specific_callsign

# The namespace declarations are on the enclosing message, outside <flight>.
_WRAPPER = (
    b'<root xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
    b'xmlns:ns2="urn:ns2" xmlns:ns3="urn:ns3" xmlns:ns4="urn:ns4" xmlns:ns5="urn:ns5">'
)
_IDENT = b'aircraftIdentification="'
_TOLERANCE = timedelta(minutes=15)
_PRECISE = timedelta(minutes=2)


class Update(NamedTuple):
    """One flight update. GUFI is the unique flight identifier across messages."""

    gufi: str
    callsign: str
    registration: str
    address: str
    origin: str
    destination: str
    departure: str
    arrival: str


def _attribute(flight, path, name):
    node = flight.find(path)
    return node.get(name, "").strip().upper() if node is not None else ""


def _extract(fragment: bytes) -> Update | None:
    try:
        root = ET.fromstring(_WRAPPER + fragment + b"</root>")
    except ET.ParseError:
        return None
    if len(root) != 1 or root[0].tag != "flight":
        return None
    flight = root[0]
    gufi = flight.findtext("gufi", "").strip()
    if not gufi:
        return None
    runway = "/runwayPositionAndTime/runwayTime/actual"
    return Update(
        gufi,
        _attribute(flight, "flightIdentification", "aircraftIdentification"),
        _attribute(flight, "aircraftDescription", "registration"),
        _attribute(flight, "aircraftDescription", "aircraftAddress").lower(),
        _attribute(flight, "departure", "departurePoint"),
        _attribute(flight, "arrival", "arrivalPoint"),
        _attribute(flight, "departure" + runway, "time"),
        _attribute(flight, "arrival" + runway, "time"),
    )


def updates(
    data: bytes, calls: set[bytes], reported_calls: set[str] | None = None
) -> set[Update]:
    """Parse only complete flight elements with a relevant identification."""
    rows = set()
    pos = 0
    while (index := data.find(_IDENT, pos)) >= 0:
        pos = index + len(_IDENT)
        quote = data.find(b'"', pos, pos + 12)
        if quote < 0:
            continue
        value = data[pos:quote].strip().upper()
        if reported_calls is not None and value.startswith(b"N") and value.isalnum():
            reported_calls.add(value.decode("ascii"))
        if value not in calls:
            continue
        # Skip inner siblings such as <flightIdentification> and <flightStatus>.
        start = data.rfind(b"<flight", 0, index)
        while start >= 0 and data[start + 7] not in b" \t\n\r>":
            start = data.rfind(b"<flight", 0, start)
        end = data.find(b"</flight>", quote)
        if start < 0 or end < 0:
            continue
        row = _extract(data[start : end + len(b"</flight>")])
        if row and row.callsign.encode() in calls:
            rows.add(row)
    return rows


def _utc(value: datetime) -> datetime:
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


def _one(values: set[str]) -> str | None:
    return next(iter(values)) if len(values) == 1 else None


def _actual(values: set[str]) -> datetime | None:
    """An actual runway time can be repeated with or without milliseconds."""
    try:
        times = {_utc(datetime.fromisoformat(v)) for v in values}
    except ValueError:
        return None
    return times.pop() if len(times) == 1 else None


class _Filing(NamedTuple):
    day: date
    call: str
    registration: str | None
    address: str | None
    origins: set[str]
    destinations: set[str]
    departure: datetime | None
    arrival: datetime | None
    paired_dates: frozenset[date]


def _filings(rows: Iterable[tuple[date, Update]], *, include_untimed=False):
    """Combine amendments to a single flight, never two distinct flights."""
    by_id = defaultdict(list)
    for d, update in rows:
        by_id[update.gufi].append((d, update))
    for group in by_id.values():
        fields = [
            {v for v in column if v} for column in zip(*(row for _, row in group))
        ]
        _, calls, regs, addresses, origins, destinations, departures, arrivals = fields
        if len(calls) != 1 or len(regs) > 1 or len(addresses) > 1:
            continue
        departure, arrival = _actual(departures), _actual(arrivals)
        if (departures and not departure) or (arrivals and not arrival):
            continue
        if (not include_untimed and not departure and not arrival) or (
            departure and arrival and departure >= arrival
        ):
            continue
        yield _Filing(
            max(d for d, _ in group),
            calls.pop(),
            _one(regs),
            _one(addresses),
            origins,
            destinations,
            departure,
            arrival,
            frozenset(d for d, row in group if row.registration and row.address),
        )


class _Match(NamedTuple):
    day: date
    both_times: bool
    precise_times: bool
    confirmed_address: bool


def _corroborated(e: Evidence, matches: dict[datetime, _Match]) -> bool:
    """Use the observed history independently of the filed registration.

    An isolated filing normally needs two matching changes of address.
    A precise filing that also specifies the ordinary transponder code,
    or precise timing within a set of distinct flights, gives a second
    way to check a change near the edge of the history.
    """
    if e.stale_timing or e.shared_airports < 3 or e.shortest_hours > 90 * 24:
        return False
    if e.matches >= 2 and e.matches == e.switches and e.shared_routes >= 2:
        return True
    if (
        min(e.real_flights, e.pia_flights) < 10
        or e.shortest_hours > 7 * 24
        or e.longest_hours > 30 * 24
        or e.speed_difference > 0.15
        or e.shared_routes < 1
        or e.footprint < 0.3
        or e.route_footprint < 0.1
    ):
        return False
    flights = matches.values()
    if any(m.confirmed_address for m in flights):
        # If the airport itself changed across the gap, require much
        # stronger agreement across the full distribution of routes.
        return e.matches == e.switches or (
            e.switches == 1 and e.footprint >= 0.5 and e.route_footprint >= 0.25
        )
    return (
        e.matches >= 1
        and e.shared_routes >= 4
        and sum(m.both_times for m in flights) >= 2
        and any(m.precise_times for m in flights)
    )


class _Visit(NamedTuple):
    start: datetime
    end: datetime
    origin: str
    destination: str
    exact_route: bool
    precise: bool
    both_times: bool
    with_address: bool


def _visit(report: _Filing, legs: Iterable[tuple]) -> _Visit | None:
    """Compare time before inspecting a revised route for a stable callsign."""
    candidates = []
    for start, end, origin, destination in legs:
        errors = [
            abs(observed - actual)
            for observed, actual in ((start, report.departure), (end, report.arrival))
            if actual is not None
        ]
        if max(errors) <= _TOLERANCE:
            candidates.append((start, end, origin, destination, max(errors)))
    if len(candidates) != 1:
        return None
    start, end, origin, destination, error = candidates[0]
    both = bool(report.departure and report.arrival)
    exact = report.origins == {origin} and report.destinations == {destination}
    if exact:
        if error > timedelta(minutes=6):
            return None
    elif error > _PRECISE or not (
        (origin in report.origins and destination in report.destinations)
        or (
            both
            and (report.origins == {origin} or report.destinations == {destination})
        )
    ):
        return None
    return _Visit(
        start,
        end,
        origin,
        destination,
        exact,
        error <= _PRECISE,
        both,
        bool(report.address),
    )


def _repeated_visits(visits: list[_Visit]) -> bool:
    """Require a complete flight with independent support or a connected trip."""
    complete = [v for v in visits if v.exact_route and v.precise and v.both_times]
    for a in complete:
        for b in visits:
            if not b.precise or (a.start < b.end and b.start < a.end):
                continue
            if a.start.date() != b.start.date() or (
                a.with_address and b.with_address and b.both_times
            ):
                return True

    # Two flights with only one actual time each must agree on both
    # endpoint pairs, including the short stop between them.
    routes = sorted(v for v in visits if v.exact_route)
    return any(
        a.destination == b.origin
        and a.origin != a.destination
        and b.destination != b.origin
        and timedelta(0) <= b.start - a.end <= timedelta(hours=3)
        and (a.precise or b.precise)
        for a, b in pairwise(routes)
    )


def _filed_stop(legs: list[tuple], filings: list[_Filing]) -> set[datetime]:
    """Check a stop across separate days when a route was amended.

    Both filings must explicitly pair the same registration with its
    address. One must report departure from the stop at the observed
    time. The previous arrival needs a separate filing on its own date.
    """
    if len(filings) < 2:
        return set()
    starts = set()
    ordered = sorted(legs)
    for first, second in pairwise(ordered):
        start, end, origin, stop = first
        depart, land, airport, dest = second
        if (
            stop != airport
            or origin == stop
            or dest == stop
            or end.date() == depart.date()
            or not timedelta(0) <= depart - end <= timedelta(days=2)
        ):
            continue
        for onward in filings:
            if (
                onward.origins != {stop}
                or not onward.departure
                or abs(onward.departure - depart) > timedelta(minutes=1)
                or (onward.arrival and abs(onward.arrival - land) > _PRECISE)
                or not any(
                    abs(d - depart.date()).days <= 1 for d in onward.paired_dates
                )
                or sum(abs(s - onward.departure) <= _TOLERANCE for s, *_ in ordered)
                != 1
            ):
                continue
            if any(
                prior is not onward
                and prior.destinations == {stop}
                and end.date() in prior.paired_dates
                and (not prior.departure or abs(prior.departure - start) <= _PRECISE)
                and (not prior.arrival or abs(prior.arrival - end) <= _PRECISE)
                for prior in filings
            ):
                starts.update([start, depart])
    return starts


class Routes:
    """Index observed PIA legs and reject non-unique flight plan matches."""

    def __init__(self, flights: pl.DataFrame, excluded: set[str]):
        self.flights = flights
        self.excluded = excluded | set(flights["icao"])
        self.calls = defaultdict(set)
        self.legs = defaultdict(set)
        for code, call, origin, destination, start, end in (
            flights.select(
                "icao",
                "callsign",
                "takeoff_airport_ident",
                "landing_airport_ident",
                "takeoff_time",
                "landing_time",
            )
            .drop_nulls()
            .iter_rows()
        ):
            call = call.strip().upper()
            if not specific_callsign(call):
                continue
            start, end = _utc(start), _utc(end)
            if not origin or not destination or start >= end:
                continue
            self.legs[call, origin.strip().upper(), destination.strip().upper()].add(
                (code, start, end)
            )
            for d in {start.date(), end.date()}:
                for delta in (-1, 0, 1):
                    self.calls[d + timedelta(days=delta)].add(call.encode())

    def _matched_flights(
        self, rows: Iterable[tuple[date, Update]], *, allow_partial=False
    ):
        """Return only unambiguous routes, combining times within one GUFI."""
        for filing in _filings(rows):
            departure, arrival = filing.departure, filing.arrival
            partial = departure is None or arrival is None
            if partial and not allow_partial:
                continue
            key = filing.call, _one(filing.origins), _one(filing.destinations)
            candidates = [
                leg
                for leg in self.legs.get(key, ())
                if (not departure or abs(leg[1] - departure) <= _TOLERANCE)
                and (not arrival or abs(leg[2] - arrival) <= _TOLERANCE)
            ]
            if len(candidates) != 1:
                continue
            alias, start, end = candidates[0]
            # Require uniqueness in the full window before tightening it.
            precise = (not departure or abs(start - departure) <= _PRECISE) and (
                not arrival or abs(end - arrival) <= _PRECISE
            )
            if partial and not precise:
                continue
            day = max(filing.day, end.date(), (arrival or departure).date())
            reg, address = filing.registration, filing.address
            code = n_number_to_icao(reg)
            match = _Match(
                day,
                not partial,
                precise and not partial,
                precise and bool(code) and address == code,
            )
            yield alias, start, reg, address, match

    def _matches(self, rows: Iterable[tuple[date, Update]], *, allow_partial=False):
        """Count each departure once, rejecting contrary filed addresses."""
        matches = defaultdict(lambda: defaultdict(dict))
        for alias, start, reg, address, match in self._matched_flights(
            rows, allow_partial=allow_partial
        ):
            code = n_number_to_icao(reg)
            if not code or code in self.excluded or (address and address != code):
                continue
            days = matches[alias][reg]
            # Messages and even multiple filings of the same leg count
            # once. Never synthesize two runway times across GUFIs.
            old = days.get(start, match)
            days[start] = _Match(
                max(old.day, match.day),
                old.both_times or match.both_times,
                old.precise_times or match.precise_times,
                old.confirmed_address or match.confirmed_address,
            )

        for alias, registrations in matches.items():
            if len(registrations) == 1:
                reg, days = next(iter(registrations.items()))
                yield alias, reg, days

    def address_links(self, rows: Iterable[tuple[date, Update]]) -> pl.DataFrame:
        """Find repeated use of a different transponder address in filings.

        A flight plan can keep an earlier address after a change. This can
        corroborate an independently identified aircraft. It is never a
        registration on its own. Keep any third address as a constraint.
        """
        departures = defaultdict(set)
        precise = defaultdict(set)
        through = {}
        registrations = defaultdict(set)
        for alias, start, reg, address, match in self._matched_flights(rows):
            # A filing may give the previous PIA in the registration
            # field only. Never override a supplied transponder code or
            # treat a derived ordinary address as a filed address.
            if not address and (code := n_number_to_icao(reg)) in self.excluded:
                address = code
            if address == alias or not re.fullmatch("[a-f0-9]{6}", address or ""):
                continue
            pair = alias, address
            if reg and (code := n_number_to_icao(reg)) not in pair:
                registrations[pair].add(code)
            departures[pair].add(start)
            through[pair] = max(through.get(pair, match.day), match.day)
            if match.precise_times:
                precise[pair].add(start)
        links = []
        for pair, starts in sorted(departures.items()):
            dates = {t.date() for t in starts}
            codes = registrations[pair]
            if len(codes) > 1 or None in codes:
                continue
            if len(starts) >= 3 and len(dates) >= 2 and precise[pair]:
                links.append(
                    (
                        through[pair],
                        *pair,
                        _one(codes),
                        len(starts),
                        len(dates),
                        len(precise[pair]),
                    )
                )
        return pl.DataFrame(
            links,
            schema={
                "day": pl.Date,
                "pia_icao": pl.String,
                "filed_icao": pl.String,
                "registered_icao": pl.String,
                "departures": pl.UInt32,
                "dates": pl.UInt32,
                "precise": pl.UInt32,
            },
            orient="row",
        )

    def registrations(self, rows: Iterable[tuple[date, Update]]) -> list[tuple]:
        """Require both actual times on two takeoff dates and one registration."""
        return sorted(
            (max(m.day for m in days.values()), alias, reg, len(days))
            for alias, reg, days in self._matches(rows)
            if len({t.date() for t in days}) >= 2
        )

    def _persistent_calls(self, already_matched: set[str]) -> dict[str, str]:
        """One callsign, one alias, at least ten departure dates over three months."""
        owners = defaultdict(set)
        by_alias = defaultdict(set)
        for alias, call in (
            self.flights.select("icao", "callsign").drop_nulls().unique().iter_rows()
        ):
            if call := call.strip().upper():
                owners[call].add(alias)
                by_alias[alias].add(call)
        kept = {
            call: alias
            for alias, calls in by_alias.items()
            if alias not in already_matched and len(calls) == 1
            for call in calls
            if len(owners[call]) == 1 and specific_callsign(call)
        }
        days = defaultdict(set)
        for (call, _, _), flights in self.legs.items():
            if call in kept:
                days[call].update(s.date() for _, s, _ in flights)
        return {
            call: kept[call]
            for call, dates in days.items()
            if len(dates) >= 10 and (max(dates) - min(dates)).days >= 90
        }

    def persistent_registrations(
        self,
        rows: Iterable[tuple[date, Update]],
        ordinary: pl.LazyFrame,
        already_matched: set[str],
    ) -> list[tuple]:
        """Check repeated registrations when no ordinary history is available.

        Any competing use of the callsign, conflicting registration or
        different ordinary address rules it out. If the ordinary address
        has flights, leave that case to the full history comparison.
        """
        kept = self._persistent_calls(already_matched)
        if not kept:
            return []
        legs = defaultdict(list)
        histories_by_call = defaultdict(list)
        latest = {}
        for (call, origin, destination), flights in self.legs.items():
            if call not in kept:
                continue
            for _, start, end in flights:
                latest[call] = max(end.date(), latest.get(call, end.date()))
                histories_by_call[call].append((start, end, origin, destination))
                for day in {start.date(), end.date()}:
                    legs[call, day].append((start, end, origin, destination))

        reports = list(rows)
        claims = defaultdict(set)
        for day, row in reports:
            if row.callsign not in kept:
                continue
            call = row.callsign
            latest[call] = max(day, latest[call])
            if row.registration:
                claims[call].add(n_number_to_icao(row.registration))
            if row.address and row.address != kept[call]:
                claims[call].add(row.address)

        visits = defaultdict(list)
        paired = defaultdict(list)
        registrations = {}
        for report in _filings(reports, include_untimed=True):
            call, reg = report.call, report.registration
            if call not in kept:
                continue
            code = n_number_to_icao(reg)
            if not code or code in self.excluded or claims[call] != {code}:
                continue
            if report.address and report.address != code:
                continue
            if report.paired_dates:
                paired[call].append(report)
                registrations[call] = reg
            instant = report.departure or report.arrival
            if not instant:
                continue
            latest[call] = max(latest[call], (report.arrival or instant).date())
            window = {(instant + shift).date() for shift in (-_TOLERANCE, _TOLERANCE)}
            candidates = {leg for day in window for leg in legs.get((call, day), ())}
            if visit := _visit(report, candidates):
                visits[call].append(visit)
                registrations[call] = reg

        departures = {
            call: {v.start for v in matches}
            for call, matches in visits.items()
            if _repeated_visits(matches)
        }
        for call in paired.keys() - departures.keys():
            if starts := _filed_stop(histories_by_call[call], paired[call]):
                departures[call] = starts
        pending = {call: n_number_to_icao(registrations[call]) for call in departures}
        if not pending:
            return []
        blocked = (
            ordinary.select(
                "icao", pl.col("callsign").str.strip_chars().str.to_uppercase()
            )
            .filter(
                pl.col("icao").is_in(sorted(pending.values()))
                | pl.col("callsign").is_in(sorted(pending))
            )
            .unique()
            .collect(engine="streaming")
        )
        codes, calls = set(blocked["icao"]), set(blocked["callsign"])
        return sorted(
            (
                latest[call],
                kept[call],
                registrations[call],
                len(departures[call]),
            )
            for call, code in pending.items()
            if call not in calls and code not in codes
        )

    def corroborated_registrations(
        self,
        rows: Iterable[tuple[date, Update]],
        ordinary: pl.LazyFrame,
        already_matched: set[str],
    ) -> list[tuple]:
        """Check sparse filings against complete, independently observed histories.

        A flight with only one actual time cannot add to or undo a two-day
        match. An isolated filing has to agree with the aircraft's route
        history. The registration is dated no earlier than
        the last observation used in either timeline.
        """
        pending = {
            alias: (reg, days)
            for alias, reg, days in self._matches(rows, allow_partial=True)
            if alias not in already_matched
        }
        if not pending:
            return []
        codes = {i: n_number_to_icao(reg) for i, (reg, _) in pending.items()}
        kept = ordinary.filter(
            pl.col("icao").is_in(sorted(set(codes.values())))
        ).collect()
        targets = {h.icao: h for h in histories(prepare_history(kept))}
        candidates = self.flights.filter(pl.col("icao").is_in(sorted(pending)))
        results = []
        for alias in histories(prepare_history(candidates)):
            target = targets.get(codes[alias.icao])
            if not target or not alias.sustained:
                continue
            evidence = compare(alias, target)
            reg, days = pending[alias.icao]
            if not evidence or not _corroborated(evidence, days):
                continue
            end = max(alias.flights[-1].end, target.flights[-1].end)
            last = datetime.fromtimestamp(end / 1000, UTC).date()
            observed = max(m.day for m in days.values())
            results.append((max(last, observed), alias.icao, reg, len(days)))
        return sorted(results)
