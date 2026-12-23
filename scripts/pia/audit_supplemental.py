"""Check dated lookup results against later supplemental declarations.

The original resolver, model and accepted lists remain unchanged. A
declaration is an observation, not verified ground truth. See replays.md
for the input format, chronology and interpretation of the comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from aircraft.registration import n_number_to_icao
from pia.local import CATALOGUE
from scripts.pia.validate_temporal import observations, predictions, score

C = pl.col
DAY = 86400000
KEY = ["pia_icao", "gufi"]
SOURCES = ["registration", "equipment", "plan_call", "update_call", "named"]
TESTS = ["primary", "traced", "registration", "equipment", "joint", "any"]
SELECTIONS = ["uncontested", "uncontested_timelines", "accepted"]
PLACEHOLDERS = {n_number_to_icao(name) for name in ("N12345", "N123AB")}


def declarations(data, aliases):
    """Keep every competing address, including ones with weak coverage."""
    if data.n_unique([*KEY, "other"]) != len(data):
        raise ValueError("Duplicate supplemental claims")
    required = [
        *KEY,
        "day",
        "earliest",
        "latest",
        "seen",
        "first",
        "first_alias",
        "last_alias",
        "alias_reports",
        "addresses",
        "aligned",
        "clean",
        "reg_n",
        "address_n",
        *SOURCES,
        "own_track",
        "own_strict",
        "known",
    ]
    if any(data.select(required).null_count().row(0)):
        raise ValueError("Incomplete declarations")
    clock = pl.min_horizontal(
        "seen",
        "first_day",
        "day",
        (C("dep") // DAY).cast(pl.Date),
        (C("first") // DAY).cast(pl.Date),
    )
    clean = (
        (C("addresses") == 1)
        & C("aligned")
        & (C("alias_reports") >= 20)
        & (C("last_alias") - C("first_alias") >= 600000)
    )
    invalid = data.filter(
        ~C("pia_icao").is_in(sorted(aliases))
        | (C("gufi") == "")
        | (C("other").is_not_null() & ~C("other").str.contains("^[0-9a-f]{6}$"))
        | (C("other").is_not_null() != pl.any_horizontal(SOURCES))
        | (C("registration") & (C("reg_n") != 1))
        | (C("equipment") & (C("address_n") != 1))
        | (C("own_strict") & ~C("own_track"))
        | (C("addresses") < 1)
        | (C("alias_reports") < 1)
        | (C("first_alias") > C("last_alias"))
        | (C("first") > C("first_alias"))
        | (C("day") != (C("first_alias") // DAY).cast(pl.Date))
        | (C("day") > C("latest"))
        | (C("earliest") != clock)
        | (C("clean") != clean)
        | ((C("addresses") == 1) & ~C("primary").eq_missing(C("pia_icao")))
    )
    if len(invalid):
        raise ValueError("Inconsistent supplemental identifiers, dates or support")
    fields = [key for key in required if key not in (*SOURCES, "known")]
    if data.n_unique(fields) != data.n_unique(KEY):
        raise ValueError("Inconsistent records on one identifier")
    return data.with_columns(
        claimed=C("other").is_not_null()
        & (C("other") != C("pia_icao"))
        & ~C("other").is_in(sorted(PLACEHOLDERS)),
        ordinary=(
            C("other").is_between(pl.lit("a00001"), pl.lit("adf7c7"))
            & ~C("other").is_in(sorted(aliases))
        ).fill_null(False),
        multiple=(C("reg_n") > 1) | (C("address_n") > 1),
    ).filter(C("claimed") | C("multiple"))


def criteria(items):
    """One flight identifier cannot supply the two distinct dates."""
    regs = {r["day"] for r in items if r["registration"]}
    joint = any(r["registration"] and r["equipment"] for r in items)
    return {
        "primary": len(regs) >= 2 or joint,
        "registration": bool(regs),
        "equipment": any(r["equipment"] for r in items),
        "joint": joint,
        "any": bool(items),
    }


def label(rows, older):
    """Make a comparison label before seeing the model's answer."""
    targets = {r["other"] for r in rows if r["claimed"]}
    ordinary = {r["other"] for r in rows if r["claimed"] and r["ordinary"]}
    valid = [
        r
        for r in rows
        if r["clean"] and not r["multiple"] and r["claimed"] and r["ordinary"]
    ]
    conflicting = len(targets | set(older)) > 1
    unresolved = any(r["multiple"] for r in rows)
    supported = {r["other"] for r in valid}
    candidate = (
        next(iter(supported)) if len(supported) == 1 and not conflicting else None
    )
    eligible = criteria(valid)
    traced = criteria([r for r in valid if r["own_strict"]])
    eligible["traced"] = traced["primary"]
    return {
        "unseen_pair": not older
        and not any(r["known"] for r in rows if r["claimed"] and r["ordinary"]),
        "supplemental_targets": len(targets),
        "ordinary_targets": len(ordinary),
        "competing": conflicting,
        "multiple_in_record": unresolved,
        "identifiers": len({r["gufi"] for r in rows}),
        "usable_identifiers": len({r["gufi"] for r in valid}),
        "reference": candidate,
        **{key: bool(yes and candidate) for key, yes in eligible.items()},
    }


def dated(rows, original, replays, cutoff=None):
    """Use earlier signals only to close the comparison or mark a conflict."""
    flights, seen, prior, _ = original
    days = sorted(replays)
    if cutoff is not None and cutoff not in replays:
        raise ValueError("Missing the prediction day")
    for alias, items in sorted(rows.items()):
        if cutoff is None:
            data = items
            older = prior.get(alias, set())
        else:
            data = [r for r in items if r["earliest"] > cutoff]
            older = set()
        if not data or alias not in flights:
            continue
        result = label(data, older)
        first = min(r["earliest"] for r in data)
        if cutoff is None:
            first = min(first, seen.get(alias, first))
        eligible = [
            day
            for day in days
            if flights[alias] <= day < first and (cutoff is None or cutoff == day)
        ]
        answers = [
            (day, replays[day][alias]) for day in eligible if alias in replays[day]
        ]
        target = result["reference"]
        first_day, answer = answers[0] if answers else (None, None)
        yield {
            "pia_icao": alias,
            "first_flight": flights[alias],
            "first_clue": first,
            "first_eligible": eligible[0] if eligible else None,
            "first_prediction": first_day,
            "predicted_icao": answer,
            "last_prediction": answers[-1][1] if answers else None,
            "changes": len({q for _, q in answers}) > 1,
            "correct": answer == target if target and answer else None,
            "exposure": (first - eligible[0]).days if eligible else None,
            "lead": (first - first_day).days if answers else None,
            "prior_label": bool(prior.get(alias)),
            **result,
        }


def summarize(records, final_only):
    for scope in ("all", "no_original_label", "new_pair", "not_in_training"):
        for test in TESTS:
            subset = [
                r
                for r in records
                if r[test]
                and r["first_eligible"]
                and (
                    scope == "all"
                    or (scope == "no_original_label" and not r["prior_label"])
                    or (
                        scope == "new_pair"
                        and r["unseen_pair"]
                        and not r["prior_label"]
                    )
                    or (scope == "not_in_training" and not r["training_target"])
                )
            ]
            for days in [0] if final_only else [0, 7, 30, 90]:
                eligible = [r for r in subset if r["exposure"] >= days]
                assigned = [
                    r for r in eligible if r["lead"] is not None and r["lead"] >= days
                ]
                correct = sum(r["correct"] for r in assigned)
                yield {
                    "test": test,
                    "scope": scope,
                    "days": days,
                    "eligible": len(eligible),
                    "assigned": len(assigned),
                    "correct": correct,
                    "different": len(assigned) - correct,
                    "changed": sum(r["changes"] for r in assigned),
                    "targets": len({r["reference"] for r in assigned}),
                    "original_comparisons": sum(
                        r["previously_compared"] for r in assigned
                    ),
                }


def evaluate(inputs, original, replays, training):
    detail = []
    totals = []
    flights, seen, prior, _ = original
    for cutoff in (None, max(replays)):
        window = "before_any_clue" if cutoff is None else "last_run"
        fields = []
        for row in dated(inputs, original, replays, cutoff):
            alias = row["pia_icao"]
            row["previously_compared"] = len(prior.get(alias, ())) == 1 and any(
                alias in mapping and flights[alias] <= day < seen[alias]
                for day, mapping in replays.items()
            )
            row["training_target"] = row["reference"] in training
            fields.append(row)
            detail.append({"window": window, **row})
        for counts in summarize(fields, cutoff is not None):
            totals.append({"window": window, **counts})
    return detail, totals


def exclusions(cases):
    """Keep disputed and unassigned aliases in the comparison accounting."""
    status = (
        pl.when(C("first_eligible").is_null())
        .then(pl.lit("no_earlier_run"))
        .when(C("competing"))
        .then(pl.lit("competing_claims"))
        .when(~C("any"))
        .then(pl.lit("no_usable_claim"))
        .when(~C("primary"))
        .then(pl.lit("insufficient_registration"))
        .when(C("first_prediction").is_null())
        .then(pl.lit("no_prediction"))
        .when(C("correct"))
        .then(pl.lit("agreement"))
        .otherwise(pl.lit("different"))
    )
    return (
        cases.group_by("selection", "window", outcome=status)
        .agg(
            aliases=pl.len(),
            assigned=C("first_prediction").count(),
            prior_label=C("prior_label").sum(),
        )
        .sort("selection", "window", "outcome")
    )


def run(study, ledger, runs, output, prefix):
    prepared = pl.read_parquet(study / "flight/prepared/pia.parquet")
    signals = study / "tracked-signals"
    controls = study / "controls"
    metadata = json.loads((controls / "fit2024.txt.json").read_text())
    training = set(
        pl.read_parquet(controls / "train.parquet", columns=["icao"])["icao"]
    )
    catalogue = set(pl.read_csv(CATALOGUE)["icao"])
    original = observations(
        prepared,
        pl.read_parquet(signals / "callsigns.parquet"),
        pl.read_parquet(signals / "registrations.parquet"),
        catalogue,
    )
    aliases = catalogue | set(prepared["icao"])
    ledger_data = declarations(pl.read_parquet(ledger), aliases)
    inputs = defaultdict(list)
    for row in ledger_data.iter_rows(named=True):
        if row["pia_icao"] in catalogue:
            inputs[row["pia_icao"]].append(row)
    if not inputs:
        raise ValueError("No supplemental declarations for this catalogue")
    checks = []
    summaries = []
    replay_dirs = sorted(path for path in runs.glob("20*") if path.is_dir())
    if not replay_dirs:
        raise ValueError("No dated replay directories")
    for selection in SELECTIONS:
        historical = predictions(
            replay_dirs, metadata=metadata, training=training, selection=selection
        )
        results = score(
            historical, original, training, fitted_through=metadata["as_of"]
        )
        previous = json.loads((study / f"{prefix}-{selection}.json").read_text())
        if previous["selection"] != selection or any(
            previous[key] != value for key, value in results.items()
        ):
            raise ValueError("Earlier predictions or observations have changed")
        details, totals = evaluate(inputs, original, historical, training)
        checks.extend({"selection": selection, **r} for r in details)
        summaries.extend({"selection": selection, **r} for r in totals)
    if not checks:
        raise ValueError("No declarations overlap the catalogue flight histories")
    summary = pl.from_dicts(summaries, infer_schema_length=None)
    cases = pl.from_dicts(
        checks, infer_schema_length=None, schema_overrides={"correct": pl.Boolean}
    )
    counts = exclusions(cases)
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    cases.write_csv(output / "cases.csv")
    counts.write_csv(output / "exclusions.csv")
    summary.write_csv(output / "summary.csv")
    print(
        summary.filter(
            C("days") == 0, C("selection") == "uncontested", C("test") == "primary"
        )
        .select("window", "scope", "eligible", "assigned", "correct")
        .rows()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prefix",
        default="temporal1148",
        help="Stem of the original temporal reports before the selection suffix",
    )
    run(**vars(parser.parse_args()))
