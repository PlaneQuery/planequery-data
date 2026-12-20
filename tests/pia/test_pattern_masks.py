"""The shape of a PIA schedule can be replayed without its labels."""

import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from flights.flight_type import Flight, flights_to_flights_df
from pia.local import prepare, prepared_parts
from scripts.pia.masked_benchmark import benchmark, pool, strip_identity
from scripts.pia.pattern_masks import activity, move_patterns, patterns, select

START = datetime(2026, 1, 1, tzinfo=UTC)


def legs(code, slots):
    return flights_to_flights_df(
        [
            Flight(
                code,
                START + timedelta(hours=2 * k),
                START + timedelta(hours=2 * k + 1),
                "AAA",
                "BBB",
                callsign="N1",
                category="A2",
                ladd=True,
            )
            for k in slots
        ]
    )


def templates():
    flights = legs("a11111", [0, 2, 5])
    aliases = pl.concat([legs("p", [1, 4]), legs("q", [3])])
    decisions = pl.DataFrame(
        {
            "pia_icao": ["p", "q"],
            "predicted_icao": ["a11111", "a11111"],
            "reason": ["history", "registration"],
            "registration_candidates": [0, 1],
            "shared_callsigns": [0, 0],
            "supporting_alias": [None, None],
            "in_catalogue": [True, False],
            "timeline_compatible": [True, True],
        }
    )
    return patterns(flights.lazy(), aliases, decisions, decisions)


def test_repeats_preserve_other_aliases_and_mask_real_source_ids():
    tpl = templates()
    assert tpl["pattern"].to_list() == [[0, 1, 0, 2, 1, 0]]
    assert tpl["groups"].to_list() == [["ordinary", "repeated", "other"]]
    candidates = pl.DataFrame(
        {
            "icao": ["a11111", "a11112", "a11113", "a11114", "a11115", "a11116"],
            "cat": ["A2", "A2", "A2", "A2", "A3", "A2"],
            "ladd": [True, True, True, True, True, False],
            "len": [6, 6, 7, 8, 6, 6],
            "days": [0] * 6,
        }
    )
    result = select(candidates, tpl, {"a11112"}, repeats=2, seed=11)
    assert result["icao"].to_list() == ["a11113", "a11114"]
    assert select(candidates.reverse(), tpl, {"a11112"}, repeats=2, seed=11).equals(
        result
    )
    source = pl.concat([legs("a11113", range(7)), legs("a11114", range(8))])
    marked, answers = move_patterns(source.reverse(), result)
    masked = strip_identity(marked)
    assert len(masked) == len(source)
    assert answers["real"].to_list() == ["a11113", "a11113", "a11114", "a11114"]
    assert len(masked.filter("pia")) == 6
    assert not masked.filter("pia")["ladd"].any()
    assert set(masked.filter("pia")["callsign"]) == {""}
    assert set(masked.filter(~pl.col("pia"))["callsign"]) == {"N1"}
    with pytest.raises(ValueError, match="eligible histories"):
        short = candidates.with_columns(len=pl.lit(5))
        select(short, tpl, {"a11112"}, repeats=2, seed=11)
    with pytest.raises(ValueError, match="Invalid schedule"):
        move_patterns(source.head(14), result)


def test_patterns_count_errors_by_aircraft_and_bind_reports_to_masks(tmp_path):
    raw = pl.concat([legs(code, range(6)) for code in ("a11111", "a11112", "a11113")])
    path = tmp_path / "flights.parquet"
    raw.write_parquet(path)
    prepared = tmp_path / "prepared"
    prepare({START.date(): path}, prepared, set())
    schedules = select(
        activity(prepared_parts(prepared)), templates(), set(), repeats=2, seed=4
    )
    selection = tmp_path / "schedules.parquet"
    schedules.write_parquet(selection)
    result = benchmark(
        prepared,
        selection=selection,
        patterns=True,
        check_absence=True,
        missing_percent=(50,),
    )
    assert result["all"]["cases"] == 4
    assert result["all"]["aircraft"]["cases"] == 2
    assert result["repeated"]["cases"] == result["other"]["cases"] == 2
    assert result["single"]["cases"] == 0
    assert result["mixed_absence"]["50"]["missing"]["cases"] == 2
    report = tmp_path / "report.json"
    report.write_text(json.dumps(result))
    combined = pool([(selection, report)], set())
    assert combined["all"] == result["all"]
    assert combined["repeated"]["cases"] == 2
    with pytest.raises(ValueError, match="excluded"):
        benchmark(prepared, selection=selection, patterns=True, excluded={"a11112"})
    with pytest.raises(ValueError, match="own selection"):
        benchmark(prepared, selection=selection, patterns=True, multiple=True)
    schedules.with_columns(pl.col("pattern").list.reverse()).write_parquet(selection)
    with pytest.raises(ValueError, match="patterns do not match"):
        pool([(selection, report)], set())
