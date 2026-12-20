"""Count repeated lookups when only the fitted weights change.

Refits can share training aircraft and errors. Agreement measures sensitivity
to training. It cannot replace a reference. No proposed substitute or new
lookup is added to the baseline.
"""

import argparse
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.pia.audit_windows import read_run

_INPUTS = (
    "flight_cache",
    "flight_rows",
    "as_of",
    "since",
    "policy",
    "pia_callsigns_hidden",
    "service_callsigns_only",
    "plan_input",
    "filing_links",
    "aircraft_types",
    "callsign_input",
    "aircraft_register",
    "signatures",
    "altitudes",
    "lower_altitudes",
    "handoff_traces",
)


def _model(meta: dict) -> tuple[str, ...]:
    digests = meta.get("model_sha256")
    if (
        not isinstance(digests, list)
        or len(digests) != 1 + bool(meta.get("signatures"))
        or not all(isinstance(digest, str) and digest for digest in digests)
    ):
        raise ValueError("Expected a fitted model in every run")
    return tuple(digests)


def _counts(path: Path) -> dict[str, int]:
    rows = pl.read_csv(
        path / "diagnostics.csv",
        columns=["pia_icao", "in_catalogue", "flight_count"],
        schema_overrides={"pia_icao": pl.String},
    )
    return dict(
        rows.filter("in_catalogue").select("pia_icao", "flight_count").iter_rows()
    )


def compare(baseline: Path, runs: list[Path]) -> tuple[dict, pl.DataFrame]:
    """Compare unseeded runs with the same inputs and distinct model files."""
    if not runs:
        raise ValueError("Provide at least one refit")
    original, catalogue, _, accepted = read_run(baseline)
    flights = _counts(baseline)
    seen = {_model(original)}
    totals = []
    repeats = []
    for path in runs:
        meta, codes, _, choices = read_run(path)
        if (
            codes != catalogue
            or _counts(path) != flights
            # Each replay samples its own candidate profiles.
            or bool(meta.get("profile_input")) != bool(original.get("profile_input"))
            or any(original[k] != meta[k] for k in _INPUTS)
        ):
            raise ValueError(f"Inputs or policy differ in {path}")
        weights = _model(meta)
        if weights in seen:
            raise ValueError(f"Duplicate model weights in {path}")
        seen.add(weights)
        common = accepted.keys() & choices.keys()
        same = sum(accepted[i] == choices[i] for i in common)
        totals.append(
            {
                "run": str(path),
                "model_sha256": weights,
                "assigned": len(choices),
                "same": same,
                "different": len(common) - same,
                "abstained": len(accepted) - len(common),
                "new": len(choices) - len(common),
            }
        )
        repeats.append(choices)

    rows = []
    for i, target in sorted(accepted.items()):
        same = sum(r.get(i) == target for r in repeats)
        absent = sum(i not in r for r in repeats)
        rows.append((i, target, flights[i], same, absent, len(runs) - same - absent))
    table = pl.DataFrame(
        rows,
        schema={
            "pia_icao": pl.String,
            "baseline_icao": pl.String,
            "flight_count": pl.UInt64,
            "same": pl.UInt32,
            "abstained": pl.UInt32,
            "different": pl.UInt32,
        },
        orient="row",
    )
    # An abstention cannot hide a disagreement on another run.
    levels = []
    for minimum in range(len(runs), 0, -1):
        kept = table.filter(pl.col("same") >= minimum, pl.col("different") == 0)
        levels.append(
            {
                "minimum_repeats": minimum,
                "addresses": kept.height,
                "flight_rows": kept["flight_count"].sum(),
            }
        )
    return {
        "catalogue": len(catalogue),
        "baseline_assignments": len(accepted),
        "baseline_model_sha256": _model(original),
        "refits": totals,
        "switched_at_least_once": table.filter(pl.col("different") > 0).height,
        "without_switches": levels,
    }, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary, rows = compare(args.baseline, args.runs)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows.write_csv(args.output / "refits.csv")
    (args.output / "refits.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
