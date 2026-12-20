"""Recompute the catalogue with each proposed pair blocked in turn.

One ordinary address can support many aliases. Count how often withholding
one link removes others, changes an answer or admits a new assignment.
These are sensitivity measurements. No alternative is published as a match.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.study import load_study
from scripts.pia.audit_windows import read_run

_SCHEMA = {
    "pia_icao": pl.String,
    "aliases_with_same_target": pl.UInt32,
    "substitute_when_blocked": pl.Boolean,
    "other_lookups_lost": pl.UInt32,
    "other_targets_affected_by_loss": pl.UInt32,
    "other_lookups_changed": pl.UInt32,
    "new_lookups": pl.UInt32,
    "lost_in_other_runs": pl.UInt32,
    "changed_in_other_runs": pl.UInt32,
}


def compare(
    catalogue: set[str],
    original: dict[str, str],
    solve: Callable[[dict[str, str]], dict[str, str]],
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Audit every baseline assignment with all other evidence still present."""

    def replay(forbidden):
        choices = solve(forbidden)
        return {i: j for i, j in choices.items() if i in catalogue}

    if replay({}) != original:
        raise ValueError("The unblocked solve must reproduce the baseline")
    counts = Counter(original.values())
    lost, changed = Counter(), Counter()
    rows = []
    for alias in sorted(original, key=lambda i: (-counts[original[i]], i)):
        target = original[alias]
        new = replay({alias: target})
        if new.get(alias) == target:
            raise ValueError("Blocked assignment survived the solve")
        removed = original.keys() - new.keys() - {alias}
        different = {
            i
            for i in original.keys() & new.keys()
            if i != alias and new[i] != original[i]
        }
        lost.update(removed)
        changed.update(different)
        rows.append(
            {
                "pia_icao": alias,
                "aliases_with_same_target": counts[target],
                "substitute_when_blocked": alias in new,
                "other_lookups_lost": len(removed),
                "other_targets_affected_by_loss": len(
                    {original[i] for i in removed} - {target}
                ),
                "other_lookups_changed": len(different),
                "new_lookups": len(new.keys() - original.keys()),
            }
        )
    if replay({}) != original:
        raise ValueError("The unblocked result changed during the audit")
    for row in rows:
        row["lost_in_other_runs"] = lost[row["pia_icao"]]
        row["changed_in_other_runs"] = changed[row["pia_icao"]]
    results = pl.DataFrame(rows, schema=_SCHEMA).sort("pia_icao")
    summary = {
        "lookups": len(original),
        "substituted_when_blocked": results["substitute_when_blocked"].sum(),
        "runs_losing_other_lookups": (results["other_lookups_lost"] > 0).sum(),
        "runs_with_losses_on_other_targets": (
            results["other_targets_affected_by_loss"] > 0
        ).sum(),
        "runs_changing_other_lookups": (results["other_lookups_changed"] > 0).sum(),
        "runs_gaining_lookups": (results["new_lookups"] > 0).sum(),
        "most_other_lookups_lost": results["other_lookups_lost"].max() or 0,
        "distinct_lookups_lost_in_other_runs": len(lost),
        "distinct_lookups_changed_in_other_runs": len(changed),
    }
    return results, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Defaults to STUDY/final")
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--profile-cache", type=Path)
    parser.add_argument("--aircraft-register", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, catalogue, _, original = read_run(args.baseline or args.study / "final")
    solver, profiles = load_study(
        args.study,
        trace_root=args.trace_root,
        profile_cache=args.profile_cache,
        aircraft_register=args.aircraft_register,
    )
    completed = 0

    def solve(forbidden):
        nonlocal completed
        chosen = solver.resolve_identities(profiles, forbidden_mapping=forbidden)
        if forbidden:
            completed += 1
            if completed % 10 == 0:
                print(f"Checked {completed}/{len(original)} lookups", file=sys.stderr)
        return dict(chosen.select("pia_icao", "predicted_icao").iter_rows())

    rows, summary = compare(catalogue, original, solve)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows.write_csv(args.output / "dependencies.csv")
    report = json.dumps(summary, indent=2)
    (args.output / "dependencies.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
