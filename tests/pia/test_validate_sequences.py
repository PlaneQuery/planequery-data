"""Checks for the local paired-aircraft sequence benchmark."""

from datetime import UTC, datetime, timedelta
from random import Random
from types import SimpleNamespace

import polars as pl
import pytest

from pia.history import History, Leg
from scripts.pia import validate_sequences as benchmark


def test_memory_limit_preserves_trial_numbers_and_large_pairs():
    pairs = [("f", "e"), ("d", "c"), ("b", "a"), ("g", "h")]
    rows = pl.DataFrame({"icao": list("abcdefgghhhhh")})
    assert list(benchmark._batches(pairs, rows, max_legs=4)) == [
        (0, pairs[:2]),
        (2, pairs[2:3]),
        (3, pairs[3:]),
    ]
    assert list(benchmark._batches([], rows)) == []


def history(code):
    return History(
        [
            Leg(
                code,
                day * benchmark.DAY,
                day * benchmark.DAY + 3_600_000,
                "X",
                "Y",
                None,
                None,
                None,
                None,
                "",
                "A2",
                True,
            )
            for day in range(0, 1000, 2)
        ]
    )


def test_sample_pairs_share_a_base_and_category_and_never_repeat_aircraft():
    start = datetime(2024, 1, 1, tzinfo=UTC).replace(tzinfo=None)
    data = pl.DataFrame(
        [
            (code, base, category, start + timedelta(days=d * 7))
            for code, base, category in (
                ("one", "H", "A2"),
                ("two", "H", "A2"),
                ("three", "H", "A3"),
                ("four", "G", "A3"),
                ("five", "G", "A3"),
                ("six", "G", "A7"),
            )
            for d in range(100)
        ],
        schema=["icao", "takeoff_airport_ident", "category", "takeoff_time"],
        orient="row",
    ).with_columns(landing_time=pl.col("takeoff_time") + pl.duration(hours=1))
    pairs = benchmark.choose_pairs(data.lazy(), 22, 2)
    assert sorted(sorted(pair) for pair in pairs) == [["five", "four"], ["one", "two"]]
    assert benchmark.choose_pairs(data.reverse().lazy(), 22, 1) == pairs[:1]
    short = data.filter(pl.col("takeoff_time") < start + timedelta(days=350))
    assert not benchmark.choose_pairs(short.lazy(), 22, 10)
    selected = benchmark.choose_pairs(
        short.lazy(), 22, 10, leg_range=(20, 50), min_span_days=180, categories=["A2"]
    )
    assert len(selected) == 1
    assert set(selected[0]) == {"one", "two"}


def test_a_rotation_hides_whole_legs_and_preserves_the_ordinary_timeline():
    source = history("one")
    first, last = 100 * benchmark.DAY, 800 * benchmark.DAY
    ordinary, rotated = benchmark.rotate(source, first, last, 0, Random(4), "both")
    covered = {f.start for f in source.flights if not first <= f.start < last}
    assert covered <= set(ordinary.starts)
    assert rotated
    assert all(h.valid and not h.ladd for h in rotated.values())
    times = [t for h in rotated.values() for t in h.starts]
    assert all(first <= t < last for t in times)
    assert len(times) == len(set(times))
    assert set(times).isdisjoint(ordinary.starts)
    assert all(leg.icao == "one" and leg.ladd for leg in source.flights)


def test_absence_check_counts_only_substitutions_for_the_missing_aircraft(monkeypatch):
    seen = []

    def always_assign(anchors, aliases, *args, **kwargs):
        seen.append(set(anchors))
        return {i: SimpleNamespace(evidence=SimpleNamespace(real="b")) for i in aliases}

    monkeypatch.setattr(benchmark, "sequence_matches", always_assign)
    counts = benchmark.trial((history("a"), history("b")), 0, "both", 1)
    assert seen == [{"a", "b"}, {"b"}]
    assert 0 < counts["absent_aliases"] < counts["aliases"]
    assert counts["assigned"] == counts["aliases"]
    assert counts["wrong"] == counts["wrong_if_absent"] == counts["absent_aliases"]
    assert counts["pairs_with_error"] == counts["pairs_with_substitution"] == 1


def test_pattern_replays_alias_runs_even_when_an_address_returns():
    pattern = (0, 0, 1, 1, 0, 2, 1, 0, 0)
    assert benchmark.resize_pattern(pattern, 9) == list(pattern)
    assert benchmark.resize_pattern(pattern, 7) == [0, 1, 1, 0, 2, 1, 0]
    assert not benchmark.resize_pattern(pattern, 6)
    singleton = (0, 1, 0, 2)
    assert benchmark.resize_pattern(singleton, 6) == [0, 0, 1, 0, 0, 2]
    source = history("one")
    ordinary, hidden = benchmark.replay_pattern(source, pattern, 3, Random(1), "both")
    assert len(ordinary.flights) == len(source.flights) - 4
    assert len(hidden["masked-3-1"].flights) == 3
    assert len(hidden["masked-3-2"].flights) == 1
    assert all(not h.ladd for h in hidden.values())
    assert sorted(
        [*ordinary.starts, *(t for h in hidden.values() for t in h.starts)]
    ) == list(source.starts)


def test_largest_rotation_uses_only_order_and_rejects_overlapping_records():
    start = datetime(2024, 1, 2, tzinfo=UTC).replace(tzinfo=None)
    assignments = pl.DataFrame(
        {
            "pia_icao": ["a", "b", "c", "d"],
            "predicted_icao": ["one", "one", "two", "two"],
            "in_catalogue": [True, True, True, False],
        }
    )
    data = pl.DataFrame(
        {
            "icao": ["one", "b", "one", "a", "b"],
            "takeoff_time": [start + timedelta(days=i) for i in range(5)],
        }
    ).with_columns(landing_time=pl.col("takeoff_time") + pl.duration(hours=1))
    ordinary = data.filter(pl.col("icao") == "one").lazy()
    aliases = data.filter(pl.col("icao") != "one")
    assert benchmark.rotation_pattern(ordinary, aliases.reverse(), assignments) == (
        0,
        2,
        0,
        1,
        2,
    )
    with pytest.raises(ValueError, match="overlapping"):
        benchmark.rotation_pattern(
            ordinary,
            aliases.with_columns(
                landing_time=pl.col("landing_time") + pl.duration(days=1)
            ),
            assignments,
        )
    with pytest.raises(ValueError, match="Missing flights"):
        benchmark.rotation_pattern(ordinary, aliases.head(1), assignments)
