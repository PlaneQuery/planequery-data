from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from scripts.pia.pattern_masks import move_patterns
from scripts.pia.stress_masks import breaks, selections


def flights(code, count, gaps=None, category="A1"):
    now = datetime(2025, 1, 1, tzinfo=UTC)
    rows = []
    for i in range(count):
        now += (gaps or {}).get(i, timedelta(hours=1))
        end = now + timedelta(hours=1)
        rows.append((code, now, end, category, False, False))
        now = end
    return pl.DataFrame(
        rows,
        schema=["icao", "takeoff_time", "landing_time", "category", "pia", "ladd"],
        orient="row",
    )


def test_breaks_have_enough_history_and_use_landing_to_takeoff():
    week = timedelta(days=7)
    rows = pl.concat(
        [
            flights("a", 20, {10: 2 * week}),
            flights("b", 19, {10: 3 * week}),
            flights("c", 20, {10: 2 * week - timedelta(seconds=1)}),
            flights("d", 32, {9: 5 * week, 10: 2 * week, 14: 4 * week, 22: 4 * week}),
        ]
    )
    assert breaks(rows.reverse()).rows() == [("a", 20, 10), ("d", 32, 14)]


def test_stress_controls_partition_without_reusing_aircraft(tmp_path):
    group = pl.concat(
        [
            flights("a", 20, {10: timedelta(days=14)}),
            flights("b", 1),
            flights("c", 2),
            flights("d", 19),
            flights("e", 20),
            flights("f", 1000, {750: timedelta(days=24)}),
            flights("g", 5),
            flights("h", 8, category="A0"),
        ]
    )
    path = tmp_path / "part.parquet"
    group.reverse().write_parquet(path)
    parts = selections([path], {"g"}, 42)
    assert set(parts) == {"absent", "short", "active", "gap0", "gap2"}
    assert parts["absent"]["icao"].to_list() == ["b"]
    assert parts["short"]["icao"].to_list() == ["c", "d"]
    assert parts["active"]["icao"].to_list() == ["e"]
    assert parts["gap0"]["icao"].to_list() == ["a"]
    assert parts["gap2"]["icao"].to_list() == ["f"]
    for label, selection in parts.items():
        if label == "absent":
            continue
        chosen = group.filter(pl.col("icao").is_in(selection["icao"].implode()))
        masked, answers = move_patterns(chosen, selection)
        assert set(answers["real"]) == set(selection["icao"])
        if label.startswith("gap"):
            assert masked["pia"].sum() in ({10} if label == "gap0" else {250, 750})
        else:
            assert masked["pia"].sum() == len(selection)
    group.write_parquet(path)
    again = selections([path], {"g"}, 42)
    assert all(t.equals(again[name]) for name, t in parts.items())
    with pytest.raises(ValueError, match="distinct"):
        selections([path, path], set(), 42)


def test_no_breaks_and_empty_exclusions(tmp_path):
    path = tmp_path / "part.parquet"
    flights("a", 4).write_parquet(path)
    assert set(selections([path], set(), 42)) == {"short"}
    with pytest.raises(ValueError, match="distinct"):
        selections([path], {"a"}, 42)
