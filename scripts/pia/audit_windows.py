"""Compare unseeded PIA lookups across windows, including gaps in coverage.

The full study is a comparison point, never a source of labels. Only
accepted catalogue lookups count. A proposal on a rejected row and an
abstention in a later window cannot erase a previous disagreement.
"""

import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import NamedTuple

import polars as pl


class Window(NamedTuple):
    since: date
    through: date
    flown: set[str]
    choices: dict[str, str]


def read_run(path: Path):
    """Check the evaluation totals and return unseeded catalogue lookups."""
    meta = json.loads((path / "metrics.json").read_text())
    if meta.get("known_mappings_supplied") != 0:
        raise ValueError(f"Expected an unseeded evaluation in {path}")
    diagnostic = pl.read_csv(
        path / "diagnostics.csv",
        columns=["pia_icao", "flight_count", "in_catalogue"],
        schema_overrides={"pia_icao": pl.String},
    ).filter("in_catalogue")
    rows = pl.read_csv(
        path / "uncontested.csv",
        schema_overrides={
            "pia_icao": pl.String,
            "predicted_icao": pl.String,
            "in_catalogue": pl.Boolean,
        },
    ).filter("in_catalogue")
    catalogue = set(diagnostic["pia_icao"])
    flown = set(diagnostic.filter(pl.col("flight_count") > 0)["pia_icao"])
    choices = dict(rows.select("pia_icao", "predicted_icao").iter_rows())
    if (
        not all(catalogue)
        or not all(choices.values())
        or diagnostic["flight_count"].has_nulls()
        or (diagnostic["flight_count"] < 0).any()
        or len(catalogue) != len(diagnostic)
        or len(catalogue) != meta["catalogue"]
        or len(flown) != meta["catalogue_with_flights"]
        or not catalogue.issuperset(choices)
        or len(choices) != len(rows)
        or len(choices) != meta["uncontested_identities"]["catalogue_matches"]
    ):
        raise ValueError(f"Missing, duplicate or inconsistent catalogue rows in {path}")
    return meta, catalogue, flown, choices


def read_runs(baseline: Path, runs: list[Path]):
    original, catalogue, _, choices = read_run(baseline)
    windows = []
    settings = None
    for path in runs:
        meta, codes, flown, targets = read_run(path)
        if catalogue != codes or original["flight_cache"] != meta["flight_cache"]:
            raise ValueError("Expected the same prepared flight cache and catalogue")
        if not meta.get("as_of") or any(
            meta.get(field)
            for field in ("plan_input", "filing_links", "aircraft_types")
        ):
            raise ValueError("Expected date-bounded replays with filings withheld")
        current = {
            k: meta[k]
            for k in (
                "model_sha256",
                "policy",
                "pia_callsigns_hidden",
                "service_callsigns_only",
                "callsign_input",
                "aircraft_register",
                "signatures",
                "altitudes",
                "lower_altitudes",
                "handoff_traces",
            )
        }
        if settings is not None and current != settings:
            raise ValueError(
                "The model, policy and input settings must match across windows"
            )
        settings = current
        since = date.fromisoformat(meta.get("since") or meta["flight_cache"]["first"])
        end = date.fromisoformat(meta["as_of"])
        if since > end:
            raise ValueError("Window starts after its cutoff")
        windows.append(Window(since, end, flown, targets))
    return choices, windows


def compare(
    baseline: dict[str, str], windows: list[Window]
) -> tuple[dict, pl.DataFrame]:
    if len(windows) < 2 or len({w[:2] for w in windows}) != len(windows):
        raise ValueError("Provide at least two different windows with no duplicates")
    # Shortest to longest when the end date is held fixed. Otherwise compare
    # chronologically. A subject can be absent from one or more windows.
    ordered = sorted(windows, key=lambda w: (w.through, -w.since.toordinal()))
    common = set.intersection(*(w.flown for w in ordered))
    evidence = defaultdict(list)
    counts = []
    for w in ordered:
        key = f"{w.since}/{w.through}"
        for alias, target in w.choices.items():
            evidence[alias].append((key, target))
        counts.append(
            {
                "window": key,
                "flown": len(w.flown),
                "assigned": len(w.choices),
                "assigned_with_flights": len(w.flown.intersection(w.choices)),
                "assigned_in_common_cohort": len(common.intersection(w.choices)),
            }
        )
    rows = []
    for alias in sorted(baseline.keys() | evidence.keys()):
        claims = evidence.get(alias, ())
        answers = {target for _, target in claims}
        expected = baseline.get(alias)
        different = [key for key, value in claims if expected and value != expected]
        rows.append(
            (
                alias,
                expected,
                len(claims),
                len(answers),
                len(answers) > 1,
                bool(different),
                different[0] if different else None,
            )
        )
    table = pl.DataFrame(
        rows,
        schema={
            "pia_icao": pl.String,
            "baseline_icao": pl.String,
            "windows_assigned": pl.UInt32,
            "distinct_window_targets": pl.UInt32,
            "changed_across_windows": pl.Boolean,
            "differs_from_baseline": pl.Boolean,
            "first_difference_window": pl.String,
        },
        orient="row",
    )
    repeated = pl.col("windows_assigned") >= 2
    return {
        "windows": counts,
        "flown_in_every_window": len(common),
        "assigned_in_any_window": len(evidence),
        "assigned_in_multiple_windows": table.filter(repeated).height,
        "assigned_in_every_window": table.filter(
            pl.col("windows_assigned") == len(windows)
        ).height,
        "changed_across_windows": table["changed_across_windows"].sum(),
        "baseline_assignments": len(baseline),
        "compared_to_baseline": len(baseline.keys() & evidence.keys()),
        "differed_from_baseline_at_least_once": table["differs_from_baseline"].sum(),
    }, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary, rows = compare(*read_runs(args.baseline, args.runs))
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows.write_csv(args.output / "windows.csv")
    (args.output / "windows.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
