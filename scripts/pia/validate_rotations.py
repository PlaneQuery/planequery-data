"""Measure recovery after two address changes with or without a synthetic filing."""

import argparse
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.local import batches, prepared_parts
from pia.solver import IdentitySolver, Policy, registration_target
from scripts.pia.masked_benchmark import strip_identity


def mask_rotations(frame: pl.DataFrame):
    """Hide two thirds of each schedule under two distinct aliases.

    Keep the ordinary block at alternating ends of the timeline. Only a
    registration seen on that ordinary block may identify the middle alias.
    The outer alias never receives any identity observation.
    """
    masks, plans, truth = [], [], {}
    for i, group in enumerate(frame.sort("icao", "takeoff_time").partition_by("icao")):
        third = group.height // 3
        if not third:
            continue
        original = group["icao"][0]
        first, last = group.head(third), group.tail(third)
        ordinary, hidden = (first, last) if i % 2 else (last, first)
        registration = next(
            (
                c
                for c in ordinary["callsign"].drop_nulls().unique().sort()
                if registration_target(c, set()) == original
            ),
            None,
        )
        if registration is None:
            continue
        middle = group.slice(third, group.height - 2 * third)
        for block, alias in ((middle, f"filed{i}"), (hidden, f"hidden{i}")):
            masks.append(
                block.with_columns(
                    pl.lit(alias).alias("icao"), pl.lit(True).alias("pia")
                )
            )
        masks.append(ordinary)
        plans.append((f"filed{i}", registration))
        truth[f"hidden{i}"] = original
    if not plans:
        raise ValueError("No ordinary blocks with a matching registration")
    return (
        strip_identity(pl.concat(masks)),
        pl.DataFrame(plans, schema=["pia_icao", "registration"], orient="row"),
        truth,
    )


def score_rotations(
    solver: IdentitySolver, truth: dict[str, str], *, hide_filing: bool = False
):
    """Score only the outer aliases and repeat with the right answer removed."""

    signal = "history_anchors" if hide_filing else "registered_histories"

    def infer(enabled, forbidden=None):
        policy = Policy(
            use_registered_histories=enabled and not hide_filing,
            use_history_anchors=enabled and hide_filing,
        )
        result = solver.resolve(policy, forbidden_mapping=forbidden)
        return dict(
            result.filter(pl.col("accepted") & pl.col("pia_icao").is_in(sorted(truth)))
            .select("pia_icao", "predicted_icao")
            .iter_rows()
        )

    def counts(enabled, predictions):
        correct = sum(truth[i] == r for i, r in predictions.items())
        return {
            "assigned": len(predictions),
            "correct": correct,
            "wrong": len(predictions) - correct,
            "wrong_if_absent": len(infer(enabled, truth)),
        }

    original, revised = infer(False), infer(True)
    added = revised.keys() - original.keys()
    changed = {i for i, r in original.items() if revised.get(i) != r}
    return {
        "cases": len(truth),
        f"without_{signal}": counts(False, original),
        f"with_{signal}": counts(True, revised),
        "added_correct": sum(revised[i] == truth[i] for i in added),
        "added_wrong": sum(revised[i] != truth[i] for i in added),
        "corrected_wrong": sum(revised.get(i) == truth[i] for i in changed),
        "withdrew_wrong": sum(
            original[i] != truth[i] and i not in revised for i in changed
        ),
        "lost_correct": sum(original[i] == truth[i] for i in changed),
        "removed_or_changed": len(changed),
    }


def validate(prepared: Path, selection: Path, *, hide_filing: bool = False):
    ids = pl.read_parquet(selection, columns=["icao"])["icao"].unique().to_list()
    source = (
        pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
        .filter(pl.col("icao").is_in(ids))
        .collect()
    )
    masked, plans, truth = mask_rotations(source)
    solver = IdentitySolver(
        masked.filter("pia"), registration_observations=None if hide_filing else plans
    )
    # An ineligible aircraft still competes under its original address.
    for batch in batches(prepared):
        solver.add_batch(batch.filter(~pl.col("icao").is_in(sorted(truth.values()))))
    solver.add_batch(masked.filter(~pl.col("pia")))
    result = score_rotations(solver, truth, hide_filing=hide_filing)
    if hide_filing:
        middle = {
            alias.replace("hidden", "filed"): real for alias, real in truth.items()
        }
        result["middle_aliases"] = score_rotations(solver, middle, hide_filing=True)
    return {"selected": len(ids), **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument(
        "--selection",
        type=Path,
        required=True,
        help="Parquet of ordinary ICAOs saved by masked_benchmark.py",
    )
    parser.add_argument(
        "--hide-filing",
        action="store_true",
        help="Use the same schedules, suppress the filing and test independent history anchors",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            validate(args.prepared, args.selection, hide_filing=args.hide_filing),
            indent=2,
        )
    )
