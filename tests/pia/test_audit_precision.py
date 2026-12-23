import json

import polars as pl
import pytest
from scipy.stats import hypergeom

from scripts.pia.audit_precision import (
    _group_plan,
    assignments,
    check,
    draw,
    extend,
    frozen_baseline,
    lookup_groups,
    required_sample,
)


@pytest.mark.parametrize("sampled,sufficient", [(202, False), (203, True)])
def test_group_test_accounts_for_the_realized_sample_size(sampled, sufficient):
    group = pl.DataFrame(
        {
            "pia_icao": [f"{i:06x}" for i in range(534)],
            "predicted_icao": "a00000",
            "scope_start": None,
            "scope_end": None,
        }
    )
    original = group.head(517)
    selected = pl.concat([original.head(sampled), group.tail(17)])
    result = _group_plan(group, original, selected)
    assert result["sampled_population"] == 517
    assert result["additions"] == 17
    assert result["random_sample"] == sampled
    expected = hypergeom.cdf(0, 517, 6, sampled)
    assert result["miss_probability_at_boundary"] == pytest.approx(expected)
    assert result["sufficient_sample"] is sufficient


def test_lookup_boundary_cannot_hide_errors_in_an_exhaustive_review():
    # The additions alone contain the entire selected subgroup.
    group = pl.DataFrame(
        {
            "pia_icao": ["a00001"],
            "predicted_icao": ["a00002"],
            "scope_start": [None],
            "scope_end": [None],
        }
    )
    plan = _group_plan(group, group.head(0), group)
    assert plan["random_sample"] == 0 and plan["additions"] == 1
    assert plan["sufficient_sample"]
    assert plan["miss_probability_at_boundary"] == 0
    assert not _group_plan(group.head(0), group, group.head(0))["sufficient_sample"]


def test_filtered_lookup_audit_preserves_the_entire_review(tmp_path):
    ids = [f"{i:06x}" for i in range(14)]
    full = pl.DataFrame(
        {
            "pia_icao": ids,
            "predicted_icao": "a000aa",
            "scope_start": None,
            "scope_end": None,
            "in_catalogue": [True] * 13 + [False],
            "timeline_compatible": [True] * 12 + [False, True],
        }
    )
    initial = tmp_path / "original.csv"
    identities = tmp_path / "identities.csv"
    lookups = tmp_path / "uncontested.csv"
    full.head(12).write_csv(initial)
    full.write_csv(identities)
    full.slice(1).write_csv(lookups)
    prior, current = tmp_path / "prior", tmp_path / "current"
    base = assignments(initial)
    rows = assignments(identities, include_outside=True)
    draw(base, prior)
    extend(rows, current, base, prior)
    args = rows, current, lookups, initial, prior
    blank = current / "sample.csv"
    before = blank.read_bytes()
    with pytest.raises(ValueError, match="frozen lookup"):
        lookup_groups(*args, answers=blank)
    report = lookup_groups(*args)
    assert blank.read_bytes() == before
    assert not report["passed"]
    plans = report["lookup_groups"]
    assert plans["catalogue"]["unverified"] == 12
    assert plans["catalogue_timelines"]["unverified"] == 11
    assert plans["including_outside"]["unverified"] == 13
    assert not any(r["passed"] for r in plans.values())
    with pytest.raises(FileExistsError):
        lookup_groups(*args)

    answers = tmp_path / "answers.csv"
    # The only error is outside the prespecified lookup list.
    review = pl.read_csv(blank, infer_schema=False).with_columns(
        verified_icao=pl.when(pl.col("pia_icao") == ids[0])
        .then(pl.lit("abc123"))
        .otherwise(pl.lit("a000aa"))
    )
    review.reverse().write_csv(answers)
    result = lookup_groups(*args, answers=answers)
    assert not result["passed"]
    assert result["disagreements"] == 1
    assert all(g["passed"] for g in result["lookup_groups"].values())
    review.with_columns(
        verified_icao=pl.when(pl.col("pia_icao") != ids[12]).then("verified_icao")
    ).write_csv(answers)
    report = lookup_groups(*args, answers=answers)["lookup_groups"]
    assert report["catalogue_timelines"]["passed"]
    assert not report["catalogue"]["passed"]
    assert report["catalogue"]["unverified"] == 1
    review.filter(pl.col("pia_icao") != ids[0]).write_csv(answers)
    with pytest.raises(ValueError, match="sample"):
        lookup_groups(*args, answers=answers)
    review.write_csv(answers)
    full.slice(1).with_columns(timeline_compatible=True).write_csv(lookups)
    with pytest.raises(ValueError, match="frozen lookup"):
        lookup_groups(*args, answers=answers)
    full.slice(1).with_columns(predicted_icao=pl.lit("123456")).write_csv(lookups)
    with pytest.raises(ValueError, match="subset"):
        lookup_groups(*args, answers=answers)


def test_retained_groups_never_redraw_or_erase_a_sampled_error(tmp_path):
    full = pl.DataFrame(
        {
            "pia_icao": [f"{i:06x}" for i in range(101)],
            "predicted_icao": "a000aa",
            "scope_start": None,
            "scope_end": None,
            "in_catalogue": True,
            "timeline_compatible": True,
        }
    )
    # One sampled assignment and 100 additions make this review exhaustive.
    initial = tmp_path / "base.csv"
    lookups = tmp_path / "lookups.csv"
    smaller = tmp_path / "smaller.csv"
    verified = tmp_path / "answers.csv"
    prior = tmp_path / "prior"
    current = tmp_path / "complete"
    full.head(1).write_csv(initial)
    full.write_csv(lookups)
    full.slice(1).reverse().write_csv(smaller)
    base = assignments(initial)
    rows = assignments(lookups)
    draw(base, prior)
    extend(rows, current, base, prior)
    args = rows, current, lookups, initial, prior
    with pytest.raises(ValueError, match="frozen lookup groups"):
        lookup_groups(*args, retained=smaller)
    assert not (current / "lookup-groups.json").exists()
    lookup_groups(*args)
    frozen = {f: f.read_bytes() for f in current.iterdir()}

    def inspect(answers=None):
        return lookup_groups(*args, retained=smaller, answers=answers)[
            "retained_groups"
        ]["catalogue"]

    assert not inspect()["passed"]
    answer = pl.read_csv(current / "sample.csv", infer_schema=False).with_columns(
        verified_icao=pl.lit("a000aa")
    )
    answer.write_csv(verified)
    result = inspect(verified)
    assert result["population"] == 100 and result["removed"] == 1
    assert result["passed"] and result["original_bound_applies"]
    assert result["max_errors"] == result["original_max_errors"] == 1
    # Dropping below 100 requires a stronger guarantee on the number of errors.
    full.slice(2).write_csv(smaller)
    result = inspect(verified)
    assert not result["original_bound_applies"] and not result["passed"]
    assert result["max_errors"] == 0
    full.head(0).write_csv(smaller)
    assert not inspect(verified)["passed"]
    full.slice(1).write_csv(smaller)
    answer.with_columns(
        verified_icao=pl.when(pl.col("pia_icao") == "000000")
        .then(pl.lit("bc0123"))
        .otherwise("verified_icao")
    ).write_csv(verified)
    assert not inspect(verified)["passed"]
    answer.filter(pl.col("pia_icao") != "000000").write_csv(verified)
    with pytest.raises(ValueError, match="sample"):
        inspect(verified)
    assert all(f.read_bytes() == old for f, old in frozen.items())
    for edit in [
        {"scope_end": "2026-10-23"},
        {"in_catalogue": False},
        {"predicted_icao": "a000ab"},
        {"timeline_compatible": False},
        {"pia_icao": "ab0001"},
    ]:
        full.head(1).with_columns(**{k: pl.lit(v) for k, v in edit.items()}).write_csv(
            smaller
        )
        with pytest.raises(ValueError, match="preserve"):
            inspect()


@pytest.mark.parametrize("n", [1, 20, 99, 100, 200, 520, 521, 530, 531, 741])
def test_smallest_zero_error_sample(n):
    size = required_sample(n)
    boundary = n // 100 + 1
    assert hypergeom.cdf(0, n, boundary, size) <= 0.05 + 1e-12
    assert hypergeom.cdf(0, n, boundary, size - 1) > 0.05


def test_extend_keeps_blind_sample_and_checks_every_addition(tmp_path):
    data = pl.DataFrame(
        {
            "pia_icao": [f"{i:06x}" for i in range(203)],
            "predicted_icao": ["a0000a"] * 203,
            "scope_start": [None] * 203,
            "scope_end": [None] * 203,
            "in_catalogue": [True] * 203,
        }
    )
    source = tmp_path / "assignments.csv"
    data.write_csv(source)
    rows = assignments(source)
    base = rows.head(200)
    prior, current = tmp_path / "prior", tmp_path / "current"
    plan = draw(base, prior)
    # A plan from before the extension option recorded only the population.
    plan.pop("sampled_population")
    (prior / "plan.json").write_text(json.dumps(plan))
    before = (prior / "sample.csv").read_bytes()
    new = extend(rows.reverse(), current, base, prior)
    assert new["sampled_population"] == 200
    assert new["sample"] == required_sample(200) + 3
    assert before == (prior / "sample.csv").read_bytes()
    sample = pl.read_csv(current / "sample.csv", infer_schema=False)
    assert sample.head(plan["sample"]).write_csv().encode() == before
    assert set(sample.tail(3)["pia_icao"]) == set(rows.tail(3)["pia_icao"])
    assert "predicted_icao" not in sample
    assert check(rows, current, current / "sample.csv")["unverified"] == len(sample)
    answers = tmp_path / "answers.csv"
    complete = sample.with_columns(verified_icao=pl.lit("a0000a"))
    complete.write_csv(answers)
    assert check(rows, current, answers)["passed"]
    complete.head(-1).write_csv(answers)
    with pytest.raises(ValueError, match="sample"):
        check(rows, current, answers)
    with pytest.raises(ValueError, match="retain"):
        extend(rows.slice(1), tmp_path / "missing", base, prior)
    with pytest.raises(ValueError, match="retain"):
        extend(rows.with_columns(predicted_icao=pl.lit("aaaaaa")), current, base, prior)
    with pytest.raises(ValueError, match="No additions"):
        extend(base, current, base, prior)
    # A reviewer may already have written an answer to the original sheet.
    # Refuse to change the population once any such answers are visible.
    first = sample.head(plan["sample"])
    first.with_columns(
        verified_icao=pl.when(pl.col("pia_icao") == first["pia_icao"][0])
        .then(pl.lit("a0000a"))
        .otherwise(None)
    ).write_csv(prior / "sample.csv")
    with pytest.raises(ValueError, match="before entering"):
        extend(rows, tmp_path / "changed", base, prior)


@pytest.mark.parametrize("accepted", [False, None])
def test_rejected_proposals_cannot_enter_the_audit(tmp_path, accepted):
    source = tmp_path / "diagnostics.csv"
    pl.DataFrame(
        {
            "pia_icao": ["000001", "000002"],
            "predicted_icao": ["a0000a", "a0000b"],
            "scope_start": [None, None],
            "scope_end": [None, None],
            "in_catalogue": [True, True],
            "accepted": [True, accepted],
        }
    ).write_csv(source)
    with pytest.raises(ValueError, match="accepted assignments only"):
        assignments(source)


def test_check_blind_sample_and_reject_substitution(tmp_path):
    data = pl.DataFrame(
        {
            "pia_icao": [f"{i:06x}" for i in range(1, 6)],
            "predicted_icao": ["a0000a"] * 5,
            "scope_start": [None] * 3 + ["2026-01-01"] * 2,
            "scope_end": [None] * 3 + ["2026-01-03"] * 2,
            "in_catalogue": [True] * 4 + [False],
        }
    )
    source, folder = tmp_path / "accepted.csv", tmp_path / "audit"
    data.write_csv(source)
    rows = assignments(source)
    plan = draw(rows, folder)
    assert plan["sample"] == plan["population"] == 4
    with pytest.raises(FileExistsError):
        draw(rows, folder)
    expanded = assignments(source, include_outside=True)
    assert frozen_baseline(source, folder).equals(rows)
    combined = tmp_path / "all"
    extension = extend(expanded, combined, rows, folder)
    assert extension["sample"] == extension["population"] == 5
    assert frozen_baseline(source, combined).equals(expanded)
    assert check(expanded, combined, combined / "sample.csv")["unverified"] == 5
    with pytest.raises(ValueError, match="population"):
        check(rows, combined, combined / "sample.csv")
    changed = tmp_path / "changed.csv"
    data.with_columns(predicted_icao=pl.lit("a0000b")).write_csv(changed)
    with pytest.raises(ValueError, match="frozen population"):
        frozen_baseline(changed, folder)
    blank = folder / "sample.csv"
    sample = pl.read_csv(blank, infer_schema=False)
    assert "predicted_icao" not in sample
    assert set(sample["pia_icao"]) == set(data["pia_icao"].head(4))
    assert check(rows, folder, blank) == {
        "sample": 4,
        "unverified": 4,
        "disagreements": 0,
        "passed": False,
    }
    answers = folder / "verified.csv"
    complete = sample.reverse().with_columns(verified_icao=pl.lit("A0000A"))
    complete.write_csv(answers)
    assert check(rows.reverse(), folder, answers)["passed"]
    with pytest.raises(ValueError, match="population"):
        check(rows.with_columns(predicted_icao=pl.lit("abcdef")), folder, answers)
    incomplete = complete.with_columns(
        verified_icao=pl.Series(["a0000a", "a0000b", None, ""])
    )
    incomplete.write_csv(answers)
    assert check(rows, folder, answers) == {
        "sample": 4,
        "unverified": 2,
        "disagreements": 1,
        "passed": False,
    }
    complete.with_columns(
        verified_icao=pl.lit("abcdef"), predicted_icao=pl.lit("abcdef")
    ).write_csv(answers)
    assert check(rows, folder, answers)["disagreements"] == 4
    complete.with_columns(scope_end=pl.lit(None)).write_csv(answers)
    with pytest.raises(ValueError, match="scope"):
        check(rows, folder, answers)
    complete.with_columns(pia_icao=pl.lit("000001")).write_csv(answers)
    with pytest.raises(ValueError, match="sample"):
        check(rows, folder, answers)
