import random
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from scripts.pia.service_masks import blocks, window


def test_count_users_before_excluding_aircraft_and_split_only_service_ids(tmp_path):
    def batch(name, histories):
        path = tmp_path / f"{name}.parquet"
        rows = []
        for icao, category, calls in histories:
            for day, call in enumerate(calls):
                start = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=day)
                rows.append(
                    {
                        "icao": icao,
                        "category": category,
                        "callsign": call,
                        "takeoff_time": start,
                        "landing_time": start + timedelta(hours=1),
                    }
                )
        pl.DataFrame(rows[::-1]).write_parquet(path)
        return path

    first = batch(
        "first",
        [
            ("one", "A1", ["N987", "ABX42", "N987"]),
            ("two", "A2", ["OPR1", "OPR1", "N987"]),
            ("three", "A7", [" xyz42 ", "OPR1", "XYZ42"]),
        ],
    )
    second = batch(
        "second",
        [
            ("excluded", "A2", ["XYZ42", "XYZ42"]),
            ("large", "A5", ["XYZ42", "XYZ42"]),
            ("unstable", "A5", ["XYZ42", "ABC1"]),
            ("empty", "A1", ["N987", "N987"]),
        ],
    )
    for mode, expected in (
        ("unique", "one"),
        ("pair", "two"),
        ("common", "three"),
        ("extended", "large"),
    ):
        frame = blocks([first, second], mode, {"excluded"}, seed=13)
        assert frame.equals(blocks([second, first], mode, {"excluded"}, seed=13))
        assert frame["icao"].to_list() == [expected]
        assert frame["repeated"].item() == (mode != "unique")
        if mode == "unique":
            start = frame["offset"].item()
            assert start <= 1 < start + frame["length"].item()
    with pytest.raises(ValueError, match="No eligible"):
        blocks([first, second], "pair", {"two"}, seed=13)


@pytest.mark.parametrize(
    "calls", [["A", "A"], ["A", "", "A"], [""] * 15 + ["A", "A", "A"]]
)
def test_short_window_keeps_repeated_number_on_both_sides(calls):
    rng = random.Random(42)
    for _ in range(100):
        start, length, _, repeated = window(calls, {"A"}, rng)
        assert repeated and 1 <= length <= 9
        assert "A" in calls[start : start + length]
        assert "A" in calls[:start] + calls[start + length :]
