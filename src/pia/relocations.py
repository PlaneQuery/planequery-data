"""Check moves between two bases that coincided with a new certificate.

For a constant service number, check an onward flight and its reverse.
For changing numbers, require the same service on the first ordinary
flight, followed by repeated broadcasts of the registration. Check the
equipment at the change because it can vary over the whole history.
"""

from collections import Counter, defaultdict
from itertools import chain
from math import isfinite
from pathlib import Path

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.airframes import _KEY, registered_codes
from pia.altimetry import Altitudes
from pia.handoffs import Recording, recording
from pia.history import (
    _DAY_MS,
    _HOUR_MS,
    Evidence,
    History,
    HistoryIndex,
    Leg,
    _designator,
    _distance,
    distance_km,
    specific_callsign,
)
from pia.scoring import Decision
from pia.track_conflicts import _positions, _separate


def _arrival(h: History) -> bool:
    if len(h.flights) < 20 or h.span_hours < 90 * 24:
        return False
    transfer, last = h.flights[-2:]
    service = last.callsign
    length = _distance(transfer, transfer)
    return bool(
        h.category in {"A1", "A2", "A3"}
        and h.valid
        and not h.mixed_categories
        and not h.stale_timing
        and specific_callsign(service)
        and _designator(service)
        and all(f.callsign == service for f in h.flights)
        and h.base
        and transfer.origin == h.base
        and h.airports[h.base] >= len(h.flights) / 2
        and transfer.destination == last.origin
        and last.origin
        and last.destination
        and len({h.base, last.origin, last.destination}) == 3
        and h.airports[last.origin] == 2
        and h.airports[last.destination] == 1
        and isfinite(length)
        and length >= 500
        and 25 <= _distance(last, last) < length / 2
        and last.start - transfer.end <= 6 * _HOUR_MS
        and _distance(transfer, last) <= 30
    )


def _return_trip(a: History, b: History) -> bool:
    """Include rivals before checking which one has a certificate or traces."""
    last, first = a.flights[-1], b.flights[0]
    return bool(
        (not b.category or a.category == b.category)
        and first.origin
        and first.destination
        and 0 <= first.start - last.end <= 60 * _DAY_MS
        and (first.origin, first.destination) == (last.destination, last.origin)
    )


def _similar_speeds(a: History, b: History) -> bool:
    return bool(
        a.speeds
        and b.speeds
        and all(
            min(x, y) > 0 and max(x, y) <= 1.15 * min(x, y)
            for x, y in zip(a.speeds, b.speeds, strict=True)
        )
    )


def _new_base(a: History, b: History) -> bool:
    first = b.flights[0]
    route = tuple(sorted((first.origin, first.destination)))
    return bool(
        b.valid
        and a.category == b.category
        and not b.mixed_categories
        and not b.stale_timing
        and len(b.flights) >= 20
        and b.span_hours >= 90 * 24
        and first.destination == b.base
        and _distance(a.flights[-1], first) <= 5
        and first.ladd
        and n_number_to_icao(first.callsign) == b.icao
        and all(f.callsign == first.callsign for f in b.flights)
        and b.airports[b.base] >= len(b.flights) / 2
        and b.routes[route] >= 3
        and a.airports.keys() & b.airports.keys() == set(route)
        and _similar_speeds(a, b)
    )


def _renewed(
    register: pl.DataFrame, a: History, b: History, *, within_days: int = 14
) -> bool:
    """The same identifiable aircraft had certificates before and after the move."""
    required = {"icao", "day", "registration_number", "certificate_issue_date", *_KEY}
    if not required <= set(register.columns):
        return False
    code = b.icao
    rows = register.filter(pl.col("icao") == code)
    if code not in registered_codes(rows, {code}):
        return False
    key = rows.select(_KEY).unique()
    if (
        not register.filter(pl.col("icao") != code)
        .join(key, on=list(_KEY), how="semi")
        .is_empty()
    ):
        return False
    start = a.starts[0] // _DAY_MS
    end = a.flights[-1].end // _DAY_MS
    first = b.starts[0] // _DAY_MS
    dates = rows.select(
        pl.col("day", "certificate_issue_date")
        .cast(pl.Date, strict=False)
        .cast(pl.Int32)
    )
    certificates: dict[int, int] = {}
    for day, issue in dates.iter_rows():
        if day is None or issue is None or issue > day:
            return False
        certificates[issue] = min(day, certificates.get(issue, day))
    return any(recorded < start for recorded in certificates.values()) and any(
        issue >= end and abs(issue - first) <= within_days and recorded - issue <= 14
        for issue, recorded in certificates.items()
    )


def _approach(leg: Leg, root: Path) -> Recording | None:
    """Allow a short final relay after a directly observed approach.

    A relay may extend the positions but cannot supply either the flight
    number or the equipment. Require one continuous change of source and
    the same flight ID throughout the relayed part.
    """
    sample = recording(leg, root, ("adsb_icao", "tisb_icao"))
    if not sample or not sample.covers(leg):
        return None
    points = sample.points
    k = next((k for k, p in enumerate(points) if p.source != "adsb_icao"), len(points))
    if k == len(points):
        return sample
    if (
        k < 20
        or k * 10 < 9 * len(points)
        or any(p.source != "tisb_icao" or p.call != leg.callsign for p in points[k:])
    ):
        return None
    last, relay = points[k - 1], points[k]
    elapsed = relay.time - last.time
    if (
        not 0 < elapsed <= 120_000
        or leg.end - last.time > 300_000
        or distance_km(last.lat, last.lon, relay.lat, relay.lon)
        > 1 + 1_000 * elapsed / _HOUR_MS
    ):
        return None
    direct = recording(leg._replace(end=last.time), root)
    return direct._replace(points=points) if direct else None


def _same_equipment(
    a: History, b: History, root: Path, *, allow_relay: bool = False
) -> bool:
    """Check the two flights on each side of the gap, including their IDs."""
    settings = set()
    for leg in chain(a.flights[-2:], b.flights[:2]):
        sample = (
            _approach(leg, root)
            if allow_relay and leg is a.flights[-1]
            else recording(leg, root)
        )
        if (
            sample is None
            or not sample.covers(leg)
            or len(sample.points) < 20
            or sample.calls.keys() != {leg.callsign}
            or sample.calls[leg.callsign] < 3
        ):
            return False
        p = sample.profile
        fields = (p.nic_baro, p.sda, p.nac_v, p.nav_qnh, p.nav_modes)
        if None in fields:
            return False
        settings.add(fields)
        # The other address can still be transmitting without an extracted
        # flight that day. Do not mistake a second aircraft for a handoff.
        other = a.icao if leg.icao == b.icao else b.icao
        points = [(p.time, p.lat, p.lon) for p in sample.points]
        if any(
            _separate(points, _positions(root, day, other))
            for day in range(leg.start // _DAY_MS, leg.end // _DAY_MS + 1)
        ):
            return False
    return len(settings) == 1


def _last_service(h: History) -> str | None:
    """The changing service ends on the first visit to a new airport."""
    last = h.flights[-1]
    service = _designator(last.callsign)
    if (
        service
        and len(h.flights) >= 20
        and h.span_hours >= 30 * 24
        and h.category in {"A1", "A2", "A3"}
        and h.valid
        and not h.mixed_categories
        and not h.stale_timing
        and service in h.changing_designators
        and all(_designator(f.callsign) == service for f in h.flights)
        and last.destination
        and last.origin == h.base
        and h.base
        and h.airports[h.base] >= len(h.flights) / 2
        and h.airports[last.destination] == 1
        and 500 <= _distance(last, last) < float("inf")
    ):
        return service
    return None


def _resumes_registration(a: History, b: History, e: Evidence) -> bool:
    """The first flight keeps the service, then the aircraft identifies itself."""
    last, first = a.flights[-1], b.flights[0]
    return bool(
        b.valid
        and b.category == a.category
        and not b.mixed_categories
        and not b.stale_timing
        and len(b.flights) >= 20
        and b.span_hours >= 90 * 24
        and b.base
        and b.base != a.base
        and first.ladd
        and all(n_number_to_icao(f.callsign) == b.icao for f in b.flights[1:11])
        and e.switches == e.matches == 1
        and not (e.implausible_switch or e.unconfirmed_stop)
        and e.shared_airports >= 5
        and 0 <= first.start - last.end <= 60 * _DAY_MS
        and _distance(last, first) <= 10
        and _similar_speeds(a, b)
    )


class Relocations:
    def __init__(self, index: HistoryIndex, register: pl.DataFrame, traces: Path):
        self.arrivals = {i for i, h in index.aliases.items() if _arrival(h)}
        self.options: dict[str, list[tuple[History, Evidence]]] = defaultdict(list)
        self.services = {
            i: call for i, h in index.aliases.items() if (call := _last_service(h))
        }
        self.transfers: dict[str, list[tuple[History, Evidence]]] = defaultdict(list)
        self.register = register if self.arrivals or self.services else register.clear()
        self.traces = traces

    def observe(self, a: History, b: History, e: Evidence) -> None:
        if a.icao in self.arrivals and _return_trip(a, b):
            self.options[a.icao].append((b, e))
        # Count competing departures before looking at their new
        # certificate, subsequent broadcasts or measured equipment.
        if (
            a.icao in self.services
            and b.flights[0].origin == a.flights[-1].destination
            and _designator(b.flights[0].callsign) == self.services[a.icao]
            and 0 <= b.starts[0] - a.flights[-1].end <= 90 * _DAY_MS
        ):
            self.transfers[a.icao].append((b, e))

    def confirmations(self, index: HistoryIndex, altitudes: Altitudes | None = None):
        users = Counter(b.icao for pairs in self.options.values() for b, _ in pairs)
        for i, pairs in self.options.items():
            if len(pairs) != 1:
                continue
            b, e = pairs[0]
            a = index.aliases[i]
            call = a.flights[-1].callsign
            if (
                users[b.icao] == 1
                and index.by_callsign.get(call) == {i}
                and not index.ordinary_by_callsign.get(call)
                and e.switches == e.matches == 1
                and not e.implausible_switch
                and not e.unconfirmed_stop
                and _new_base(a, b)
                and _renewed(self.register, a, b)
                and _same_equipment(a, b, self.traces)
            ):
                yield (
                    i,
                    Decision(
                        b.icao,
                        "relocation",
                        switches=e.switches,
                        matches=e.matches,
                        shared_airports=e.shared_airports,
                        shared_routes=e.shared_routes,
                    ),
                )
        if altitudes is None:
            return
        users = Counter(b.icao for pairs in self.transfers.values() for b, _ in pairs)
        for i, pairs in self.transfers.items():
            if len(pairs) != 1:
                continue
            b, e = pairs[0]
            a = index.aliases[i]
            if (
                users[b.icao] == 1
                and _resumes_registration(a, b, e)
                and _renewed(self.register, a, b, within_days=30)
                and altitudes.supports_return(a, b.icao, 120)
                and _same_equipment(a, b, self.traces, allow_relay=True)
            ):
                yield (
                    i,
                    Decision(
                        b.icao,
                        "service_transfer",
                        switches=e.switches,
                        matches=e.matches,
                        shared_airports=e.shared_airports,
                        shared_routes=e.shared_routes,
                    ),
                )
