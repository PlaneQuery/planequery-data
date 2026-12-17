"""Match partial SFDPS updates to flights using both endpoints and actual times."""

from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from typing import NamedTuple
from xml.etree import ElementTree as ET

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.history import compare, histories, prepare_history, specific_callsign

# The namespace declarations are on the enclosing message, outside <flight>.
_WRAPPER = (
    b'<root xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
    b'xmlns:ns2="urn:ns2" xmlns:ns3="urn:ns3" xmlns:ns4="urn:ns4" xmlns:ns5="urn:ns5">'
)
_IDENT = b'aircraftIdentification="'
_TOLERANCE = timedelta(minutes=15)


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


def updates(data: bytes, calls: set[bytes]) -> set[Update]:
    """Parse only complete flight elements with a relevant identification."""
    rows = set()
    pos = 0
    while (index := data.find(_IDENT, pos)) >= 0:
        pos = index + len(_IDENT)
        quote = data.find(b'"', pos, pos + 12)
        if quote < 0 or data[pos:quote].strip().upper() not in calls:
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

    def _matches(self, rows: Iterable[tuple[date, Update]], *, allow_partial=False):
        """Group updates of the same flight and count each departure once."""
        by_id = defaultdict(list)
        for d, update in rows:
            by_id[update.gufi].append((d, update))

        matches = defaultdict(lambda: defaultdict(dict))
        for group in by_id.values():
            fields = [
                {v for v in column if v} for column in zip(*(row for _, row in group))
            ]
            _, calls, regs, addresses, origins, destinations, departures, arrivals = (
                fields
            )
            reg = _one(regs)
            code = n_number_to_icao(reg)
            if reg is None or not code or code in self.excluded or addresses - {code}:
                continue
            departure, arrival = _actual(departures), _actual(arrivals)
            if (departures and not departure) or (arrivals and not arrival):
                continue  # Conflicting or invalid actual times.
            partial = departure is None or arrival is None
            if partial:
                if not allow_partial or (departure is None and arrival is None):
                    continue
            elif departure >= arrival:
                continue
            key = _one(calls), _one(origins), _one(destinations)
            candidates = [
                leg
                for leg in self.legs.get(key, ())
                if (not departure or abs(leg[1] - departure) <= _TOLERANCE)
                and (not arrival or abs(leg[2] - arrival) <= _TOLERANCE)
            ]
            if len(candidates) != 1:
                continue
            alias, start, end = candidates[0]
            if partial:
                # Require uniqueness in the full window before tightening it.
                error = abs(start - departure) if departure else abs(end - arrival)
                if error > timedelta(minutes=2):
                    continue
            day = max(
                max(d for d, _ in group), end.date(), (arrival or departure).date()
            )
            days = matches[alias][reg]
            days[start] = max(days.get(start, day), day)

        for alias, registrations in matches.items():
            if len(registrations) == 1:
                reg, days = next(iter(registrations.items()))
                yield alias, reg, days

    def registrations(self, rows: Iterable[tuple[date, Update]]) -> list[tuple]:
        """Require both actual times on two takeoff dates and one registration."""
        return sorted(
            (max(days.values()), alias, reg, len(days))
            for alias, reg, days in self._matches(rows)
            if len({t.date() for t in days}) >= 2
        )

    def corroborated_registrations(
        self,
        rows: Iterable[tuple[date, Update]],
        ordinary: pl.LazyFrame,
        already_matched: set[str],
    ) -> list[tuple]:
        """Check sparse filings against complete, independently observed histories.

        A flight with only one actual time cannot add to or undo a two-day
        match. An isolated filing has to agree with repeated address changes
        over a sustained history. The registration is dated no earlier than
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
            if (
                not evidence
                or evidence.stale_timing
                or evidence.matches < 2
                or evidence.matches != evidence.switches
                or evidence.shared_airports < 3
                or evidence.shared_routes < 2
                or evidence.shortest_hours > 90 * 24
            ):
                continue
            end = max(alias.flights[-1].end, target.flights[-1].end)
            last = datetime.fromtimestamp(end / 1000, UTC).date()
            reg, days = pending[alias.icao]
            results.append((max(last, max(days.values())), alias.icao, reg, len(days)))
        return sorted(results)
