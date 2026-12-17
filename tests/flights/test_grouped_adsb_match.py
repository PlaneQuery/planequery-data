"""Track grouping for large PIA simulator inputs. No external data required."""

from datetime import UTC, datetime

import polars as pl

import flights.flights_match_adsb as flights_match_adsb_module
from flights.flights_match_adsb import add_adsb_match_column


def test_grouped_adsb_match_preserves_flight_order_and_missing_tracks(monkeypatch):
    dt = datetime(2026, 3, 1, tzinfo=UTC)
    flights = pl.DataFrame({"icao": ["a", "b", "c", "a", None], "leg": range(5)})
    tracks = pl.DataFrame(
        {"icao": ["a", "b", "a", "unused", None], "time": [3, 2, 1, 0, 0]}
    )
    seen = {}

    def match(legs, positions, start):
        assert start == dt
        code = legs["icao"][0]
        assert set(positions["icao"]) == {code}
        seen[code] = (legs["leg"].to_list(), positions["time"].to_list())
        return "unknown" if code == "b" else True

    monkeypatch.setattr(flights_match_adsb_module, "flights_match_adsb", match)
    result = add_adsb_match_column(flights, tracks, dt)
    assert result.drop("adsb_matched").equals(flights)
    assert result["adsb_matched"].to_list() == [True, None, False, True, False]
    assert seen == {"a": ([0, 3], [1, 3]), "b": ([1], [2])}
    assert not add_adsb_match_column(flights, tracks.clear(), dt)["adsb_matched"].any()
