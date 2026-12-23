from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from pia.altimetry import Altitudes, distinct_offsets, sustained_difference
from pia.equipment import Profile
from pia.solver import IdentitySolver, Policy, Proposal
from scripts.pia.validate_altimetry import split, validate

ROOTS = ("a00001", "a00002")
ALIASES = ("left", "right")
PROFILE = Profile(1, 2, 1, True, True, 450, 39000)


def observations(*, separation=40, drift=0, days=60, swap=False):
    rows = []
    for period, codes in enumerate((ALIASES, ROOTS)):
        for side, code in enumerate(codes):
            offset = separation * (side if not swap or not period else 1 - side)
            for day in range(days if code == "left" else 60):
                t = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(
                    days=122 * period + day
                )
                adjustment = drift if day >= 30 and code == "right" else 0
                rows.append((code, t.date(), offset + adjustment))
    return pl.DataFrame(rows, schema=["icao", "day", "offset_ft"], orient="row")


def build(*, extra=False, missing=False, single=False, registration=None, **limits):
    rows = []
    for period, codes in enumerate((ALIASES, ROOTS)):
        for side, code in enumerate(codes):
            for k in range(120):
                day = 122 * period + k
                start = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=day)
                airport = f"A{k // 2 % 24}"
                if airport == "A2" and side:
                    airport = "X"
                rows.append(
                    {
                        "icao": code,
                        "takeoff_time": start,
                        "landing_time": start + timedelta(hours=2),
                        "takeoff_airport_ident": "H" if k % 2 == 0 else airport,
                        "landing_airport_ident": "H" if k % 2 else airport,
                        "category": "A2",
                        "ladd": True,
                    }
                )
    flights = pl.DataFrame(rows)
    if single:
        flights = flights.filter(~pl.col("icao").is_in(["right", ROOTS[1]]))
    solver = IdentitySolver(
        flights.filter(pl.col("icao").is_in(ALIASES)),
        altitude_observations=None if missing else observations(**limits),
        registration_observations=registration,
    )
    ordinary = flights.filter(pl.col("icao").is_in(ROOTS))
    if extra:
        ordinary = pl.concat(
            [
                ordinary,
                ordinary.filter(pl.col("icao") == ROOTS[0]).with_columns(
                    icao=pl.lit("a00003")
                ),
            ]
        )
    solver.add_batch(ordinary)
    profiles = dict.fromkeys(flights["icao"], PROFILE)
    return solver, profiles


def solve(*, forbidden=None, policy=None, **options):
    solver, profiles = build(**options)
    return solver.resolve(policy, profiles=profiles, forbidden_mapping=forbidden)


def test_joint_history_and_two_independent_altitude_matches_are_required():
    raw = solve(missing=True)
    assert raw["joint"].all()
    assert set(raw["reason"]) == {"ambiguous"}
    result = solve().sort("pia_icao")
    assert result["accepted"].all() and result["joint"].all()
    assert set(result["reason"]) == {"paired_transition"}
    assert result["predicted_icao"].to_list() == list(ROOTS)
    assert result["supporting_alias"].to_list() == list(reversed(ALIASES))


@pytest.mark.parametrize(
    "options",
    [
        {"days": 39},
        {"separation": 24},
        {"drift": 12},
        {"swap": True},
        {"extra": True},
        {"forbidden": {"left": ROOTS[0]}},
        {"policy": Policy(joint=False)},
        {"policy": Policy(use_sequences=False)},
        {"policy": Policy(profile_weight=0)},
    ],
)
def test_a_failed_check_cannot_confirm_either_side(options):
    assert "paired_transition" not in solve(**options)["reason"]


def test_disagreement_also_vetoes_a_model_winner():
    from pia.history_model import Assessment

    solver, profiles = build(single=True, swap=True, separation=110)
    evidence = solver.evidence["left"][0]

    class Confident:
        extended = False

        def assess(self, *args, **kwargs):
            return {"left": Assessment(evidence, 6, 5)}

    solver.history_model = Confident()
    policy = Policy(minimum_score=500)
    assert solver.resolve(policy, profiles)["reason"].item() == "inconsistent_altitude"
    solver.altitudes = None
    assert solver.resolve(policy, profiles)["reason"].item() == "model_history"


def test_moderate_differences_require_stable_independent_periods():
    assert distinct_offsets([2, 2, 3, 4], [39, 40, 42, 40])
    assert distinct_offsets([39, 40, 42, 40], [2, 2, 3, 4])
    assert not distinct_offsets([1, 2], [81, 82, 80, 80])
    assert not distinct_offsets([1, 2, 3], [41, 42, 40, 40])
    assert distinct_offsets([1, 2, 3], [81, 82, 80, 80])
    assert not distinct_offsets([2] * 4, [80, 82, 20, 20])
    assert not distinct_offsets([2] * 4, [30, 100, 30, 100])
    assert not distinct_offsets([2] * 4, [40, 40, 25, 25])


def test_moderate_difference_can_only_withhold_a_history():
    options = {"single": True, "swap": True, "separation": 40}
    solver, profiles = build(**options)
    alias = solver.index.aliases["left"]
    assert not solver.altitudes.contradicts(alias, ROOTS[0])
    assert solver.altitudes.doubtful(alias, ROOTS[0])
    assert solver.resolve(profiles=profiles)["reason"].item() == "inconsistent_altitude"
    filed = pl.DataFrame({"pia_icao": ["left"], "registration": ["N1"]})
    result = solve(registration=filed, **options)
    assert result["accepted"].item()
    assert result["reason"].item() == "registration"


def test_sparse_offset_series_needs_two_consistent_days_and_ten_comparisons():
    assert sustained_difference([3, 7], [80] * 10)
    assert not sustained_difference([3], [80] * 10)
    assert not sustained_difference([3, 7], [80] * 9)
    assert not sustained_difference([3, 26], [80] * 10)
    assert not sustained_difference([3, 7], [80] * 5 + [12] * 5)


def test_sustained_difference_requires_stable_halves_and_sufficient_days():
    assert sustained_difference([2] * 10, [22] * 20)
    assert sustained_difference([22] * 10, [2] * 20)
    assert not sustained_difference([2] * 9, [22] * 20)
    assert not sustained_difference([2] * 10, [22] * 19)
    assert not sustained_difference([2] * 10, [22] * 10 + [42] * 10)
    assert not sustained_difference([2] * 10, [6] * 20)


def test_offset_screen_uses_time_order_even_with_scrambled_rows():
    solver, _ = build(single=True)
    rows = observations(separation=0).filter(pl.col("icao").is_in(["left", ROOTS[0]]))
    series = rows.with_columns(
        offset_ft=pl.when(pl.col("icao") == ROOTS[0])
        .then(pl.when(pl.col("day") < date(2025, 6, 2)).then(50).otherwise(20))
        .otherwise(0)
    )
    alias = solver.index.aliases["left"]
    assert not Altitudes(series.sample(fraction=1, shuffle=True, seed=5)).doubtful(
        alias, ROOTS[0]
    )


def test_extreme_contemporaneous_disagreement_vetoes_a_history_winner():
    options = {"single": True, "swap": True, "separation": 110}
    assert solve(**options)["reason"].item() == "inconsistent_altitude"
    assert solve(**options, days=2)["accepted"].item()
    assert solve(**options, policy=Policy(profile_weight=0))["accepted"].item()
    solver, _ = build(**options)
    history = solver.index.aliases["left"]
    # An older offset alone cannot disqualify a contemporary match.
    old = observations(swap=True, separation=110).with_columns(
        pl.when(pl.col("icao") == ROOTS[0])
        .then(pl.col("day") - pl.duration(days=730))
        .otherwise(pl.col("day"))
        .alias("day")
    )
    assert not Altitudes(old).contradicts(history, ROOTS[0])


def test_competing_filed_registration_needs_repeated_switches_and_independent_support():
    def attempt(*, matches=6, via=False, days=60, third=False, shift=120):
        filed = pl.DataFrame(
            {"pia_icao": ["left"], "registration": ["N1"], "via_route": [via]}
        )
        solver, _ = build(registration=filed, separation=shift, days=days)
        e = next(x for x in solver.evidence["left"] if x.real == ROOTS[0])
        other = replace(e, real=ROOTS[1])
        ranking = [
            Proposal(22, other, 2),
            Proposal(8, replace(e, matches=matches, switches=6), 2),
        ]
        if third:
            ranking.insert(1, Proposal(14, replace(e, real="other"), 2))
        return solver._decide("left", ranking, Policy(), None)

    verified = attempt()
    assert verified.accepted and verified.predicted_icao == ROOTS[0]
    assert verified.reason == "registration" and verified.margin is None
    assert not attempt(shift=40).accepted
    assert not attempt(days=4).accepted
    assert not attempt(matches=5).accepted
    assert not attempt(via=True).accepted
    assert not attempt(third=True).accepted


def test_pair_controls_choose_one_common_cut_and_hold_out_a_third(tmp_path):
    assert split({"a": list(range(80)), "b": list(range(2, 82))}) is None
    assert split({"a": list(range(80)), "b": list(range(80))}) == ("a", "b", 39)
    selection = tmp_path / "select.parquet"
    altitudes = tmp_path / "days.parquet"
    pl.DataFrame({"group": [0, 0, 0], "icao": ["a", "b", "c"]}).write_parquet(selection)
    pl.DataFrame(
        [(i, t, bias) for i, bias in zip("abc", (0, 50, 51)) for t in range(100)],
        schema=["icao", "day", "offset_ft"],
        orient="row",
    ).write_parquet(altitudes)
    result = validate(selection, altitudes)
    assert result["correct"] == 1
    assert result["wrong"] == 0
    assert result["absent"] == result["substitutes"] == 1


@pytest.mark.parametrize("swap", [False, True])
def test_synchronized_change_control_counts_wrong_band_permutations(tmp_path, swap):
    selection, high, low = (tmp_path / f"{s}.parquet" for s in ("ids", "high", "low"))
    pl.DataFrame({"group": [0, 0], "icao": ["a", "b"]}).write_parquet(selection)
    first, second = ("b", "a") if swap else ("a", "b")
    fields = ["icao", "day", "offset_ft"]
    initial = [(i, t, bias) for i, bias in zip("ab", (0, 95)) for t in range(6)]
    # Only one aircraft has high altitude observations at the boundary.
    # Swap both the bias and the observed band to simulate a reversal.
    pl.DataFrame(
        initial + [("a", 12, 2), (first, 40, 1), (first, 125, 5)],
        schema=fields,
        orient="row",
    ).write_parquet(high)
    pl.DataFrame(
        [("b", 13, 94), (second, 39, 96)], schema=fields, orient="row"
    ).write_parquet(low)
    result = validate(selection, high, lower_altitudes=low)
    assert result["first_trials"] == result["changes_trials"] == 1
    assert result["first_correct"] == result["changes_lower_correct"] == int(not swap)
    assert result["first_reversed"] == result["groups_with_lower_reversed"] == int(swap)


@pytest.mark.parametrize(
    "offset", [None, float("nan"), float("inf"), -float("inf"), -300, 300, 305]
)
def test_invalid_cruise_day_fails_before_query(offset):
    data = pl.DataFrame(
        {"icao": ["sample", "unused"], "day": [1, 2], "offset_ft": [11.0, offset]},
        strict=False,
    )
    with pytest.raises(ValueError, match="one valid cruise offset"):
        Altitudes(data)


def test_altitude_history_groups_canonical_addresses_without_reordering():
    data = pl.DataFrame(
        {
            "icao": [" A00001 ", "SAMPLE", "a00001", "sample"],
            "day": [2, 3, -1, 3],
            "offset_ft": [11.0, -2.0, 4.0, 7.0],
        }
    )
    measurements = Altitudes(data)._days
    assert len(measurements) == 3
    assert list(measurements) == ["a00001", "SAMPLE", "sample"]
    assert list(measurements["a00001"].items()) == [(2, 11.0), (-1, 4.0)]
    assert measurements["SAMPLE"] == {3: -2.0}
    assert measurements["sample"] == {3: 7.0}
    assert measurements.get("absent", {}) == {}
    assert not Altitudes(data.clear())._days


def test_cruise_day_cannot_be_missing_or_duplicated_after_normalization():
    for dates in [[1, 1], [1, None]]:
        data = pl.DataFrame(
            {"icao": [" A00001 ", "a00001"], "day": dates, "offset_ft": [11.0, 13.0]}
        )
        with pytest.raises(ValueError, match="one valid cruise offset"):
            Altitudes(data)
