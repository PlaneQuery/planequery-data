"""Invariants for the offline concurrent-aircraft challenge."""

from random import Random

import polars as pl
import pytest

from pia.history import History, Leg
from scripts.pia import validate_fleets as benchmark


def history(name, offset):
    return History(
        [
            Leg(
                name,
                day * benchmark.DAY + offset,
                day * benchmark.DAY + offset + 100,
                "H" if day % 2 == 0 else "A",
                "A" if day % 2 == 0 else "H",
                None,
                None,
                None,
                None,
                "N123",
                "A2",
                True,
            )
            for day in range(1000)
        ]
    )


def test_mask_does_not_leave_copies_or_original_callsigns():
    original = history("base", 0)
    raw, parts, known = benchmark._split(
        original, [200, 400, 600, 800], Random(13), 0, True
    )
    assert 1 <= len(known) < len(parts)
    assert not raw.callsigns
    seen = list(raw.starts)
    for h in parts.values():
        assert not h.ladd
        assert h.callsigns.isdisjoint(original.callsigns)
        assert h.changing_designators
        seen.extend(h.starts)
    assert sorted(seen) == original.starts


def test_challenges_hide_the_correct_aircraft_and_do_not_seed_the_extra():
    roots = {j: history(j, k * 1000) for k, j in enumerate("abc")}
    aliases = {f"{j}/{k}": history(f"{j}/{k}", 5000) for j in roots for k in range(4)}
    truth = {i: i[0] for i in aliases}
    known = {f"{j}/0": j for j in roots}
    modes = set()
    for mode, group, ordinary, anchors, tests in benchmark.variants(
        aliases, roots, known, truth, Random(38)
    ):
        modes.add(mode)
        assert tests.isdisjoint(anchors)
        assert tests <= group.keys()
        assert anchors.keys() <= group.keys()
        assert set(anchors.values()) <= ordinary.keys()
        assert sum(truth[i] != j for i, j in anchors.items()) == int(
            mode == "bad_anchor"
        )
        if mode in {"absent", "added", "replaced"}:
            assert all(truth[i] not in ordinary for i in tests)
            assert len(tests) == (4 if mode == "absent" else 1)
    assert modes == {"complete", "absent", "added", "replaced", "bad_anchor"}


def test_selection_cannot_reuse_aircraft(tmp_path):
    path = tmp_path / "selection.parquet"
    pl.DataFrame({"group": [1, 2], "icao": ["same", "same"]}).write_parquet(path)
    with pytest.raises(ValueError, match="disjoint"):
        benchmark.validate(tmp_path, path, 1)


def test_exclusive_callsign_trials_include_feasible_impostors():
    first, second = history("a", 0), history("b", 1000)
    ordinary, aliases = benchmark._fixed_split(first, Random(12))
    assert not ordinary.callsigns
    assert all(h.specific == {"SYN91"} for h in aliases)
    assert all(not h.ladd for h in aliases)
    assert aliases[0].flights[-1].end <= aliases[1].starts[0]
    assert (
        sorted(ordinary.starts + aliases[0].starts + aliases[1].starts) == first.starts
    )
    cases = list(benchmark.paired_trial([first, second], Random(19)))
    assert sorted(m for m, _ in cases) == [
        "complete",
        "complete",
        "replaced",
        "replaced",
    ]
    assert not any(stats["wrong"] for _, stats in cases)


def test_filed_split_hides_names_and_exercises_both_kinds_of_substitution():
    def mixed(name):
        visits = "HAHB" * 250 + "H"
        return History(
            [
                f._replace(origin=visits[i], destination=visits[i + 1])
                for i, f in enumerate(history(name, 0).flights)
            ]
        )

    first, second = mixed("a"), mixed("b")
    root, early, late = benchmark._filed_split(first, Random(12))
    assert not root.callsigns
    assert early.specific == {"SYN90"}
    assert late.specific == {"SYN91"}
    assert root.starts + early.starts + late.starts == first.starts
    assert root.flights[-1].destination != first.base
    assert not early.ladd and not late.ladd
    cases = list(benchmark.filed_trial([first, second], Random(23)))
    assert {mode for mode, _ in cases} == {"complete", "wrong_root", "wrong_successor"}
    assert not any(stats["assigned"] for _, stats in cases)


def test_challenges_are_mutually_exclusive(tmp_path):
    with pytest.raises(ValueError, match="only one"):
        benchmark.validate(tmp_path, tmp_path, 1, paired_calls=True, filed_pairs=True)
    with pytest.raises(ValueError, match="altitudes"):
        benchmark.validate(tmp_path, tmp_path, 1, bracketed=True)
    with pytest.raises(ValueError, match="only one"):
        benchmark.validate(
            tmp_path, tmp_path, 1, callsign_groups=True, connected_stops=True
        )


def series_history(name, offset=0):
    legs = []
    for day in range(150):
        dest = f"field{day % 6}"
        t = day * benchmark.DAY + offset
        for a, b in (("base", dest), (dest, "base")):
            legs.append(
                Leg(
                    name,
                    t,
                    t + 3_600_000,
                    a,
                    b,
                    None,
                    None,
                    None,
                    None,
                    "N123",
                    "A2",
                    True,
                )
            )
            t += 7_200_000
    return History(legs)


@pytest.mark.parametrize("fixed", [False, True])
def test_series_masks_keep_dates_and_supply_two_distinct_anchors(fixed):
    h = series_history("a")
    cuts = benchmark._series_split(h, Random(1))
    ordinary, parts = benchmark._series_parts(h, cuts, fixed)
    assert len(parts) == 4
    assert ordinary.icao == h.icao
    assert "N123" not in ordinary.callsigns
    seen = ordinary.starts.copy()
    for i, part in parts.items():
        assert not part.ladd and part.icao != h.icao
        assert part.specific.isdisjoint(h.callsigns)
        assert len(part.specific) == (1 if fixed else 3)
        assert min(map(len, part.callsign_days.values())) >= (10 if fixed else 3)
        assert cuts[i] <= min(part.starts) <= max(part.starts) < cuts[i + 1]
        seen.extend(part.starts)
    assert sorted(seen) == h.starts
    assert benchmark._series_predictions(ordinary, parts) == {"alias-2", "alias-3"}
    assert benchmark._series_split(History(h.flights[:82]), Random(1)) is None


def test_lookalikes_with_the_same_history_are_counted_as_false_matches():
    group = [series_history("a"), series_history("b", 500)]
    trials = list(benchmark.series_trial(group, Random(4)))
    assert len(trials) == 12
    for name, counts in trials:
        assert counts["cases"] == (1 if name.endswith("_intruder") else 2)
        assert counts["cases"] == counts["assigned"]
        assert counts["wrong" if "_" in name else "correct"] == counts["assigned"]


def test_series_skips_unobserved_intruders_and_does_not_invent_a_second_target():
    first = series_history("a")
    later = series_history("b", 200 * benchmark.DAY)
    trials = list(benchmark.series_trial([first, later], Random(1)))
    assert len(trials) == 4
    assert {name for name, _ in trials} == {"fixed", "rotating"}


def test_bracketed_challenge_withholds_both_the_trip_and_its_measurements(monkeypatch):
    jets = [history("a", 0), history("b", 2000)]
    measurements = {
        (h.icao, f.start // benchmark.DAY): 80.0 for h in jets for f in h.flights
    }

    def inspect(
        roots, aliases, known, accepted, eligible, forbidden, profiles, offsets
    ):
        assert eligible == {"masked"}
        assert set(aliases) == known.keys() | eligible
        assert accepted == known and not forbidden
        assert all(h.changing_designators for h in aliases.values())
        test = aliases["masked"]
        assert offsets._days["masked"]
        for code, ordinary in roots.items():
            assert not ordinary.callsigns
            remaining = list(ordinary.starts)
            for i in known:
                assert offsets._days[i].keys().isdisjoint(offsets._days["masked"])
                remaining.extend(aliases[i].starts)
            assert offsets._days[code].keys().isdisjoint(offsets._days["masked"])
            original = next(h for h in jets if h.icao == code)
            assert sorted(remaining + test.starts) == original.starts
        return {}

    monkeypatch.setattr(benchmark, "bracketed_trips", inspect)
    tests = list(benchmark.bracketed_trial(jets, Random(14), measurements, limit=2))
    assert [mode for mode, _ in tests] == ["complete", "absent"] * 4


def test_two_masked_periods_stay_disjoint_and_admit_three_kinds_of_rival():
    source = history("a", 0)
    root, first, last = benchmark._stop_split(source, Random(42))
    assert not root.callsigns
    assert first.specific.isdisjoint(last.specific)
    assert first.flights[-1].end < last.starts[0]
    assert sorted(root.starts + first.starts + last.starts) == source.starts
    assert not (first.ladd or last.ladd)
    attempts = list(
        benchmark.connected_trial([source, history("b", 0)], Random(42), set())
    )
    assert {mode for mode, _ in attempts} == {
        "complete",
        "wrong_first",
        "wrong_root",
        "wrong_last",
    }
    assert not any(stats["assigned"] for _, stats in attempts)
