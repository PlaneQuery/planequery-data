"""Make one synthetic PIA per eligible interior flight in a short window."""

import hashlib
from itertools import groupby

import polars as pl

from flights.flight_type import Flight, flights_df_to_flights, flights_to_flights_df

NUMBER_OF_PIA_PLANES = 10


def make_pia_icao(flight_id: str) -> str:
    return "pia_" + hashlib.md5(flight_id.encode()).hexdigest()[:8]


def flight_is_in_united_states_airspace(flight: Flight) -> bool:
    from airports.runtime import airport_catalog_for_date
    from flights.airport_reference import airport_from_reference

    airport_catalog = airport_catalog_for_date(flight.takeoff_time.date())
    takeoff_airport = airport_from_reference(airport_catalog, flight.takeoff_airport_id)
    landing_airport = airport_from_reference(airport_catalog, flight.landing_airport_id)
    return (
        takeoff_airport is not None
        and landing_airport is not None
        and takeoff_airport.is_in_us_faa_airspace
        and landing_airport.is_in_us_faa_airspace
    )


def simulate_pia_flights(df: pl.DataFrame) -> tuple[pl.DataFrame, dict[Flight, str]]:
    """Keep ordinary anchors at both ends and hide all obvious identity fields."""
    eligible = (
        df.group_by("icao").len().filter(pl.col("len") > 2).get_column("icao").sort()
    )
    selected = set(eligible.sample(n=min(NUMBER_OF_PIA_PLANES, len(eligible)), seed=20))
    flights = flights_df_to_flights(df.sort(["icao", "takeoff_time"]))
    gold = {}
    for code, group in groupby(flights, key=lambda f: f.icao):
        if code not in selected:
            continue
        for flight in list(group)[1:-1]:
            if not flight_is_in_united_states_airspace(flight):
                continue
            flight.icao = make_pia_icao(flight.flight_id)
            flight.ladd = False
            flight.pia = True
            # The original callsign often spells out the real registration.
            flight.callsign = flight.registration = ""
            flight.aircraft_type = flight.aircraft_description = flight.owner = ""
            gold[flight] = code
    return flights_to_flights_df(flights), gold
