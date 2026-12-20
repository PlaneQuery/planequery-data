import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from pia.local import COLUMNS, prepared_parts
from scripts.pia.prepare_range_control import add_range, selections


def flights(code, *, origin="home", dest="away", n=22, ladd=False, category="A1"):
    times = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=7 * k) for k in range(n)]
    return pl.DataFrame(
        {
            "icao": code,
            "takeoff_time": times,
            "landing_time": [t + timedelta(hours=1) for t in times],
            "takeoff_airport_ident": origin,
            "landing_airport_ident": dest,
            "category": category,
            "ladd": ladd,
            "pia": False,
            "first_lat": 42.0,
            "last_lat": 43.0,
            "first_lon": 10.0,
            "last_lon": 12.0,
            "callsign": "",
            "last_message_time": times,
        }
    ).select(COLUMNS)


def test_add_range_keeps_every_flight_and_excludes_ever_flagged_addresses(tmp_path):
    prepared = tmp_path / "original"
    parts = prepared / "parts"
    parts.mkdir(parents=True)
    ordinary = flights("a00001")
    ordinary.write_parquet(parts / "part=0.parquet")
    flagged = flights("c00002").with_columns(pia=pl.lit(True))
    flagged.write_parquet(prepared / "pia.parquet")
    inputs = []
    for k in range(2):
        path = tmp_path / f"{k}.parquet"
        inputs.append(str(path))
        records = pl.concat(
            [
                ordinary,
                flights(" C0AB12 "),
                flights("c00002"),
                flights("b00001"),
                flights("c1234"),
            ]
        )
        if k:
            records = records.with_columns(first_baro_altitude_ft=pl.lit(250))
        records.write_parquet(path)
    (prepared / "manifest.json").write_text(
        json.dumps({"input_files": inputs, "days": 2})
    )
    other = tmp_path / "control"
    extra = add_range(prepared, other)
    assert len(extra) == 1
    rows = pl.read_parquet(extra[0], hive_partitioning=False)
    assert rows["icao"].to_list() == ["c0ab12"] * 44
    assert rows["first_baro_altitude_ft"].null_count() == 22
    assert len(prepared_parts(other)) == 2
    assert pl.read_parquet(other / "pia.parquet").equals(flagged)
    with pytest.raises(ValueError, match="original US study"):
        add_range(other, tmp_path / "duplicate")
    assert pl.read_parquet(extra[0], hive_partitioning=False).equals(rows)


def test_select_only_visitors_to_shared_airports_and_split_deterministically(tmp_path):
    us = [tmp_path / f"us{k}.parquet" for k in range(2)]
    flights("a00001").write_parquet(us[0])
    pl.concat(
        [
            flights("a00002"),
            flights("a00003", origin="remote"),
            flights("a00004", origin="remote", category="A3"),
            flights("a00005", origin="remote", n=9),
        ]
    ).write_parquet(us[1])
    new = tmp_path / "other.parquet"
    fleet = [flights(f"c{i:05d}") for i in range(12)]
    rows = pl.concat(
        [
            *fleet,
            flights("c01234", ladd=True, origin="away", dest="home"),
            flights("c02500", n=19),
            flights("c02501", origin="remote"),
            flights("c02502", category="A6"),
            pl.concat([flights("c02503", n=9), flights("c02503", origin="other")]),
        ]
    )
    rows.write_parquet(new)
    first = selections(us, [new])
    rows.reverse().write_parquet(new)
    second = selections(us[::-1], [new])
    assert all(z.equals(second[n]) for n, z in first.items())
    assert first["ladd"]["icao"].to_list() == ["c01234"]
    chosen = pl.concat([first[f"regular{k}"] for k in range(4)])
    assert sorted(chosen["icao"]) == [f"c{i:05d}" for i in range(12)]
