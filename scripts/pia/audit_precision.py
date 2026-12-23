"""Draw a blind random sample to check 99% precision on a frozen address list.

Reviewers fill in verified_icao from independent evidence, without seeing
the predictions. Draw once and retain every sampled address, including
those without a usable answer. This check applies only to the frozen list.
"""

import argparse
import hashlib
import json
from math import comb
from pathlib import Path
from secrets import SystemRandom

import polars as pl

KEYS = ["pia_icao", "scope_start", "scope_end"]


def required_sample(population: int) -> int:
    """Smallest fixed sample for a one-sided 5% test with zero mistakes.

    Under the most favorable population falling short of 99%, at least
    floor(N / 100) + 1 assignments are wrong. For a simple random sample
    without replacement, the fraction of samples containing no mistakes
    is C(N - wrong, n) / C(N, n). No independence between aliases is needed.
    """
    if population <= 0:
        raise ValueError("Expected at least one assignment")
    correct = population - population // 100 - 1
    lo, hi = 0, population
    while hi - lo > 1:
        size = (lo + hi) // 2
        if 20 * comb(correct, size) <= comb(population, size):
            hi = size
        else:
            lo = size
    return hi


def _digest(rows):
    return hashlib.sha256(rows.sort("pia_icao").write_csv().encode()).hexdigest()


def assignments(path: Path, *, include_outside: bool = False) -> pl.DataFrame:
    data = pl.read_csv(path, infer_schema=False)
    included = data["in_catalogue"].str.to_lowercase()
    if not included.is_in(["true", "false"]).fill_null(False).all():
        raise ValueError("Missing catalogue flag")
    rows = data if include_outside else data.filter(included == "true")
    if "accepted" in rows.columns and not (
        (rows["accepted"].str.to_lowercase() == "true").fill_null(False).all()
    ):
        raise ValueError("Audit an export of accepted assignments only")
    rows = rows.select(*KEYS, "predicted_icao")
    for key in ("pia_icao", "predicted_icao"):
        if not rows[key].str.contains("^[0-9a-f]{6}$").fill_null(False).all():
            raise ValueError(f"Missing or invalid {key}")
    if rows["pia_icao"].n_unique() != len(rows):
        raise ValueError("Duplicate address in the audit population")
    return rows


def frozen_baseline(path: Path, prior: Path) -> pl.DataFrame:
    """An expanded export may extend either a catalogue or a whole-file audit."""
    plan = json.loads((prior / "plan.json").read_text())
    for include_outside in (False, True):
        rows = assignments(path, include_outside=include_outside)
        if _digest(rows) == plan["population_sha256"]:
            return rows
    raise ValueError("Assignments do not match the earlier frozen population")


def draw(rows: pl.DataFrame, output: Path) -> dict:
    size = required_sample(len(rows))
    sample = rows[SystemRandom().sample(range(len(rows)), size)].select(KEYS)
    return _freeze(rows, output, sample, len(rows))


def _freeze(rows, output, sample, sampled_population):
    plan = {
        "population": len(rows),
        "sampled_population": sampled_population,
        "sample": len(sample),
        "required_agreements": len(sample),
        "population_sha256": _digest(rows),
        "sample_sha256": _digest(sample),
    }
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    sample.with_columns(verified_icao=pl.lit(None, pl.String)).write_csv(
        output / "sample.csv"
    )
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def extend(
    rows: pl.DataFrame, output: Path, baseline: pl.DataFrame, prior: Path
) -> dict:
    """Keep a frozen sample and audit every addition to an unchanged list.

    If all additions are correct, any shortfall from 99% must include
    enough original errors to fail the original population threshold.
    Extend before reviewing any labels. Never redraw that original sample.
    """
    original = prior / "sample.csv"
    status = check(baseline, prior, original)
    if status["unverified"] != status["sample"]:
        raise ValueError("Extend before entering any answers in the original sample")
    if baseline.join(
        rows, on=[*KEYS, "predicted_icao"], how="anti", nulls_equal=True
    ).height:
        raise ValueError("The new assignments must retain every original assignment")
    extra = rows.join(baseline, on="pia_icao", how="anti").select(KEYS)
    if extra.is_empty():
        raise ValueError("No additions to the original population")
    sample = pl.read_csv(original, infer_schema=False).select(KEYS)
    plan = json.loads((prior / "plan.json").read_text())
    return _freeze(
        rows,
        output,
        pl.concat([sample, extra]),
        plan.get("sampled_population", len(baseline)),
    )


def _review(rows: pl.DataFrame, output: Path, answers: Path) -> pl.DataFrame:
    plan = json.loads((output / "plan.json").read_text())
    base = plan.get("sampled_population", plan["population"])
    # Extra reviewer columns must never shadow the frozen predictions on join.
    review = pl.read_csv(answers, infer_schema=False).select(*KEYS, "verified_icao")
    if (
        len(rows) != plan["population"]
        or _digest(rows) != plan["population_sha256"]
        or not 0 < base <= len(rows)
        or len(review) != required_sample(base) + len(rows) - base
        or _digest(review.select(KEYS)) != plan["sample_sha256"]
    ):
        raise ValueError("Changed population, sample or scope")
    checked = review.join(
        rows.select("pia_icao", "predicted_icao"),
        on="pia_icao",
        how="left",
        validate="1:1",
    )
    if checked["predicted_icao"].null_count():
        raise ValueError("Sample includes an address outside the population")
    verified = checked["verified_icao"].str.strip_chars().str.to_lowercase()
    missing = verified.fill_null("") == ""
    if not verified.filter(~missing).str.contains("^[0-9a-f]{6}$").all():
        raise ValueError("Use six-digit hex addresses or leave the answer blank")
    return checked.with_columns(
        missing=missing, disagreement=(verified != checked["predicted_icao"]) & ~missing
    )


def _report(review: pl.DataFrame) -> dict:
    missing = review["missing"].sum()
    disagreements = review["disagreement"].sum()
    return {
        "sample": len(review),
        "unverified": missing,
        "disagreements": disagreements,
        "passed": bool(len(review)) and not missing and not disagreements,
    }


def check(rows: pl.DataFrame, output: Path, answers: Path) -> dict:
    return _report(_review(rows, output, answers))


def _group_plan(
    group: pl.DataFrame, original: pl.DataFrame, members: pl.DataFrame
) -> dict:
    """Condition on the number of original draws retained by a fixed filter.

    Within that intersection the draw is still uniform. Every addition
    was selected with certainty. A population below 99% precision is
    hardest to detect if all its errors are in the random stratum.
    """
    base = group.join(original, on="pia_icao", how="semi").height
    additions = len(group) - base
    draws = len(members) - additions
    boundary = len(group) // 100 + 1
    total = comb(base, draws)
    missed = comb(base - boundary, draws) if base >= boundary else 0
    return {
        "population": len(group),
        "population_sha256": _digest(group),
        "sampled_population": base,
        "random_sample": draws,
        "additions": additions,
        "sample": len(members),
        "sample_sha256": _digest(members.select(KEYS)),
        "miss_probability_at_boundary": missed / total,
        "sufficient_sample": bool(len(members)) and 20 * missed <= total,
    }


def _lookup_populations(path: Path) -> dict[str, pl.DataFrame]:
    everything = assignments(path, include_outside=True)
    catalogue = assignments(path)
    data = pl.read_csv(path, infer_schema=False)
    flag = data["timeline_compatible"].str.to_lowercase()
    if not flag.is_in(["true", "false"]).fill_null(False).all():
        raise ValueError("Missing timeline compatibility flag")
    timelines = catalogue.filter(
        pl.col("pia_icao").is_in(data.filter(flag == "true")["pia_icao"].implode())
    )
    return {
        "catalogue": catalogue,
        "catalogue_timelines": timelines,
        "including_outside": everything,
    }


def _retained_report(groups, results, retained: Path) -> dict:
    """Apply the original test to a release that only withholds assignments.

    Removing rows cannot increase the *number* of errors. A failing subset
    also fails the original 99% target if the integer error budget is the
    same. Require the original group's entire review, including any removed
    members. Never choose a smaller sample or alter an existing plan.
    """
    subset = _lookup_populations(retained)
    survivors = subset["including_outside"].select("pia_icao")
    report = {}
    for key, original in groups.items():
        rows = subset[key]
        expected = original.join(survivors, on="pia_icao", how="semi")
        if _digest(rows) != _digest(expected):
            raise ValueError(
                "Retained lookups must preserve assignments, scopes and group membership"
            )
        enough = bool(len(rows)) and len(rows) // 100 == len(original) // 100
        report[key] = {
            "population": len(rows),
            "population_sha256": _digest(rows),
            "removed": len(original) - len(rows),
            "original_max_errors": len(original) // 100,
            "max_errors": len(rows) // 100,
            "original_bound_applies": enough and results[key]["sufficient_sample"],
            "passed": enough and results[key]["passed"],
        }
    return report


def lookup_groups(
    rows: pl.DataFrame,
    output: Path,
    lookups: Path,
    baseline: Path,
    prior: Path,
    *,
    answers: Path | None = None,
    retained: Path | None = None,
) -> dict:
    """Check the recommended exports within one complete identity audit.

    Freeze the three filters before reviewing any answers. Never choose
    the filters based on which addresses were sampled. Require the entire
    original draw and all subsequent additions in the same answer file.
    Each test is marginal. The three tests do not establish a joint bound.
    """
    if retained is not None and answers is None:
        # A subset comparison is read-only, even before independent review.
        answers = output / "sample.csv"
    original = frozen_baseline(baseline, prior)
    first = _review(original, prior, prior / "sample.csv")
    initial = json.loads((prior / "plan.json").read_text())
    if initial.get("sampled_population", len(original)) != len(original):
        raise ValueError("Supply the original random draw, before any extensions")
    review = _review(rows, output, answers or output / "sample.csv")
    extra = rows.join(original, on="pia_icao", how="anti")
    expected = pl.concat([first.select(KEYS), extra.select(KEYS)])
    if original.join(
        rows, on=[*KEYS, "predicted_icao"], how="anti", nulls_equal=True
    ).height or _digest(expected) != _digest(review.select(KEYS)):
        raise ValueError("Expected the original assignments, sample and every addition")
    if answers is None and not (first["missing"].all() and review["missing"].all()):
        raise ValueError("Freeze the lookup groups before entering any answers")
    groups = _lookup_populations(lookups)
    if (
        groups["including_outside"]
        .join(rows, on=[*KEYS, "predicted_icao"], how="anti", nulls_equal=True)
        .height
    ):
        raise ValueError("Lookups must be a subset of the complete identity export")
    frozen = {}
    result = {}
    for name, group in groups.items():
        members = review.join(group, on="pia_icao", how="semi")
        plan = _group_plan(group, original, members)
        frozen[name] = plan
        outcome = _report(members)
        outcome["passed"] &= plan["sufficient_sample"]
        result[name] = plan | outcome

    path = output / "lookup-groups.json"
    if answers is None:
        with path.open("x") as f:
            json.dump(frozen, f, indent=2)
            f.write("\n")
    elif not path.is_file() or frozen != json.loads(path.read_text()):
        raise ValueError("Missing or changed frozen lookup groups")
    report = _report(review) | {"lookup_groups": result}
    if retained is not None:
        report["retained_groups"] = _retained_report(groups, result, retained)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assignments",
        type=Path,
        required=True,
        help="uncontested.csv, identities.csv, conservative.csv or accepted.csv",
    )
    parser.add_argument(
        "--include-outside",
        action="store_true",
        help="Audit every assignment in the file, including addresses outside the catalogue",
    )
    parser.add_argument(
        "--audit",
        type=Path,
        required=True,
        help="New audit directory or existing audit to check",
    )
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument(
        "--answers", type=Path, help="Check a completed copy of sample.csv"
    )
    operation.add_argument(
        "--extend",
        type=Path,
        nargs=2,
        metavar=("BASELINE", "PRIOR_AUDIT"),
        help="Keep the earlier blind sample and add every new assignment",
    )
    parser.add_argument(
        "--lookup-groups",
        type=Path,
        nargs=3,
        metavar=("UNCONTESTED", "ORIGINAL_ASSIGNMENTS", "ORIGINAL_AUDIT"),
        help="Freeze the recommended subsets of an existing complete identities audit, or check those subsets with --answers",
    )
    parser.add_argument(
        "--retained-lookups",
        type=Path,
        help="Check a smaller release against the original frozen --lookup-groups review",
    )
    args = parser.parse_args()
    if args.retained_lookups and not args.lookup_groups:
        parser.error("--retained-lookups requires --lookup-groups")
    rows = assignments(args.assignments, include_outside=args.include_outside)
    if args.lookup_groups:
        if args.extend:
            parser.error("Extend the full audit before freezing lookup groups")
        report = lookup_groups(
            rows,
            args.audit,
            *args.lookup_groups,
            answers=args.answers,
            retained=args.retained_lookups,
        )
    elif args.answers:
        report = check(rows, args.audit, args.answers)
    elif args.extend:
        baseline, prior = args.extend
        report = extend(rows, args.audit, frozen_baseline(baseline, prior), prior)
    else:
        report = draw(rows, args.audit)
    print(json.dumps(report, indent=2))
