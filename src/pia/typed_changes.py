"""A short self-identified trip adjacent to a long service-ID history.

The service flight plans and the ordinary flight rows must independently
supply the same aircraft type. A model designator is shared by many
aircraft, so neither a model match nor a shared base is sufficient.
"""

from collections import defaultdict
from itertools import pairwise

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.history import (
    _DAY_MS,
    Evidence,
    History,
    HistoryIndex,
    _distance,
    specific_callsign,
)
from pia.scoring import Decision
from pia.transfers import RegistrationPeriods


def service_history(h: History) -> bool:
    """A long, stable history repeatedly returning to its main airport."""
    first = h.flights[0]
    return bool(
        len(h.flights) >= 60
        and h.span_hours >= 180 * 24
        and h.valid
        and not h.stale_timing
        and not h.mixed_categories
        and h.category in {"A1", "A2", "A3"}
        and h.base
        and h.airports[h.base] >= 0.6 * len(h.flights)
        and sum(f.origin == h.base for f in h.flights) >= 10
        and sum(f.destination == h.base for f in h.flights) >= 10
        and specific_callsign(first.callsign)
        and all(f.callsign == first.callsign for f in h.flights)
        and h.speeds
        and h.speeds[0] >= 400
    )


def short_trip(h: History) -> bool:
    """One continuous trip by a blocked aircraft using its own registration."""
    return bool(
        2 <= len(h.flights) <= 10
        and h.valid
        and not h.stale_timing
        and not h.mixed_categories
        and h.span_hours <= 7 * 24
        and h.flights[0].origin
        and h.flights[0].origin == h.flights[-1].destination
        and all(f.ladd and n_number_to_icao(f.callsign) == h.icao for f in h.flights)
        and all(
            a.destination and a.destination == b.origin for a, b in pairwise(h.flights)
        )
        and h.speeds
        and h.speeds[0] >= 400
    )


def adjacent(a: History, b: History) -> bool:
    """Check the transition between a service_history and a short_trip."""
    if (
        a.category != b.category
        or a.base != b.flights[0].origin
        or not a.speeds
        or not b.speeds
        or min(a.speeds[0], b.speeds[0]) < 0.7 * max(a.speeds[0], b.speeds[0])
    ):
        return False
    first, second = (a, b) if a.starts[0] < b.starts[0] else (b, a)
    x, y = first.flights[-1], second.flights[0]
    return (
        x.destination == y.origin == a.base
        and 0 < y.start - x.end <= 21 * _DAY_MS
        and _distance(x, y) <= 5
    )


class AircraftTypes:
    """Check model reports against the actual flights in this solve."""

    def __init__(self, observations: pl.DataFrame, index: HistoryIndex):
        self.reports = defaultdict(set)
        self.trips = set()
        # Also check potential competitors with no filed type. A missing
        # observation cannot rule out the same ordinary aircraft.
        self.services = {i for i, h in index.aliases.items() if service_history(h)}
        self.possible: dict[str, list[tuple[History, Evidence]]] = defaultdict(list)
        for i, start, call, model, source in observations.select(
            "icao",
            pl.col("takeoff_time").dt.epoch("ms"),
            "callsign",
            "aircraft_type",
            "source",
        ).iter_rows():
            self.reports[i].add((start, call, model, source))
            if source == "flight":
                self.trips.add(i)

    def observe(self, a: History, b: History, e: Evidence) -> None:
        """Keep competing trips even when their types are unavailable."""
        if (
            a.icao in self.services
            and e.switches == e.matches == 1
            and not e.implausible_switch
            and not e.unconfirmed_stop
            and short_trip(b)
            and adjacent(a, b)
        ):
            self.possible[a.icao].append((b, e))

    def confirmations(self, index: HistoryIndex, register: RegistrationPeriods):
        """Do not select between aliases, services, or ordinary addresses."""
        users = defaultdict(set)
        for i, options in self.possible.items():
            for b, _ in options:
                users[b.icao].add(i)
        counts = register.serial_counts(set(users))
        for i, options in self.possible.items():
            if len(options) != 1:
                continue
            a = index.aliases[i]
            b, e = options[0]
            call = a.flights[0].callsign
            if (
                users[b.icao] == {i}
                and index.by_callsign.get(call) == {i}
                and not index.ordinary_by_callsign.get(call)
                and counts.get(b.icao) == 1
                and b.icao not in register.addresses
                and b.icao not in register.additional
                and self.supports(a, b)
            ):
                yield (
                    i,
                    Decision(
                        b.icao,
                        "filed_type_change",
                        switches=e.switches,
                        matches=e.matches,
                        shared_airports=e.shared_airports,
                        shared_routes=e.shared_routes,
                    ),
                )

    def supports(self, a: History, b: History) -> bool:
        """Require an exact, consistent designator, independently on each side."""
        ordinary = self.reports.get(b.icao)
        filed = self.reports.get(a.icao)
        if not ordinary or not filed:
            return False
        models = {row[2] for row in ordinary | filed}
        if len(models) != 1:
            return False
        model = next(iter(models))
        if (
            not model
            or not 2 <= len(model) <= 4
            or not model.isascii()
            or not model.isalnum()
            or model in {"ZZZZ", "UNKN", "NONE", "XXXX"}
        ):
            return False
        if ordinary != {(f.start, f.callsign, model, "flight") for f in b.flights}:
            return False
        flights = {(f.start, f.callsign) for f in a.flights}
        if any(
            (t, call) not in flights or kind not in {"partial", "both", "precise"}
            for t, call, _, kind in filed
        ):
            return False
        # Counting departure dates prevents duplicated amendments or
        # repeated observations across midnight from creating support.
        days = {t // _DAY_MS for t, *_ in filed}
        both = {t // _DAY_MS for t, _, _, kind in filed if kind != "partial"}
        return (
            len(days) >= 3
            and max(days) - min(days) >= 60
            and len(both) >= 2
            and any(kind == "precise" for _, _, _, kind in filed)
        )
