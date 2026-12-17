"""Independent checks on proposed flight mappings, including missing anchors."""

from collections import defaultdict
from itertools import pairwise

from flights.flight_type import Flight, FlightIndex
from pia.history import canonical_icao


def flight_overlaps(flight_a: Flight, flight_b: Flight) -> bool:
    """Treat equal landing and takeoff times as a legal boundary."""
    return max(flight_a.takeoff_time, flight_b.takeoff_time) < min(
        flight_a.landing_time, flight_b.landing_time
    )


def same_airport(a: Flight, b: Flight) -> bool:
    if a.landing_airport_id is not None and b.takeoff_airport_id is not None:
        return a.landing_airport_id == b.takeoff_airport_id
    ident = (a.landing_airport_ident or "").strip().upper()
    return bool(ident) and ident == (b.takeoff_airport_ident or "").strip().upper()


def icao_mapping_from_flight_mapping(mapping: dict[Flight, str]) -> dict[str, str]:
    result = {}
    for flight, real in mapping.items():
        alias, real = canonical_icao(flight.icao), canonical_icao(real)
        if result.setdefault(alias, real) != real:
            raise ValueError(f"Conflicting assignments for {flight.icao}")
    return result


def real_icao_to_pia_icaos_from_flight_mapping(
    mapping: dict[Flight, str],
) -> dict[str, set[str]]:
    groups: dict[str, set[str]] = {}
    for alias, real in icao_mapping_from_flight_mapping(mapping).items():
        if alias != real:
            groups.setdefault(real, set()).add(alias)
    return groups


def _joined_histories(index: FlightIndex, groups: dict[str, set[str]]):
    # A registration can identify an ordinary aircraft with no recorded flights.
    relevant = set(groups).union(*groups.values())
    observed = defaultdict(list)
    for code, history in index.flights_by_icao.items():
        code = canonical_icao(code)
        if code in relevant:
            observed[code].extend(history)
    for real, aliases in groups.items():
        flights = sorted(
            (f for code in (real, *aliases) for f in observed[code]),
            key=lambda f: (f.takeoff_time, f.icao),
        )
        yield real, aliases, flights


def check_overlap_in_mappings(
    flight_index: FlightIndex, mapping: dict[Flight, str]
) -> set[str]:
    """Check the original intervals before any cache deduplication."""
    failed = set()
    groups = real_icao_to_pia_icaos_from_flight_mapping(mapping)
    for real, aliases, flights in _joined_histories(flight_index, groups):
        intervals = (f for f in flights if f.takeoff_time < f.landing_time)
        if any(flight_overlaps(a, b) for a, b in pairwise(intervals)):
            failed.update({real, *aliases})
    return failed


def check_flights_are_continuous(
    flight_index: FlightIndex, mapping: dict[Flight, str]
) -> set[str]:
    """Require airport continuity at every address change for a strict audit."""
    failed = set()
    groups = real_icao_to_pia_icaos_from_flight_mapping(mapping)
    for real, aliases, flights in _joined_histories(flight_index, groups):
        if any(
            canonical_icao(a.icao) != canonical_icao(b.icao) and not same_airport(a, b)
            for a, b in pairwise(flights)
        ):
            failed.update({real, *aliases})
    return failed


def remove_failed_icaos(
    real_icao_to_pia_icaos: dict[str, set[str]], failed_icaos: set[str]
):
    for code in failed_icaos:
        real_icao_to_pia_icaos.pop(code, None)
    for aliases in real_icao_to_pia_icaos.values():
        aliases.difference_update(failed_icaos)


def stats_on_mappings(
    flight_index: FlightIndex, real_icao_to_pia_icaos: dict[str, set[str]]
):
    return {
        real: {
            "num_transitions": sum(
                canonical_icao(a.icao) != canonical_icao(b.icao)
                for a, b in pairwise(flights)
            ),
            "num_flights": len(flights),
        }
        for real, _, flights in _joined_histories(flight_index, real_icao_to_pia_icaos)
    }


def check_mappings(flight_index: FlightIndex, mapping: dict[Flight, str]) -> set[str]:
    return check_overlap_in_mappings(
        flight_index, mapping
    ) | check_flights_are_continuous(flight_index, mapping)
