"""Blind recovery on real aircraft that changed registration.

The dated register selects test pairs before any flight matching. Use
each address's complete history. Do not require adjacent dates, matching
airports, compatible categories or even disjoint flight intervals.
"""

import argparse
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.airframes import read_register, successive_registrations
from pia.local import batches, prepared_parts
from pia.solver import IdentitySolver
from scripts.pia.evaluate_local import collect_profiles, load_model, model_digests
from scripts.pia.masked_benchmark import recovery, selection_digest, strip_identity


def select(flights, registrations, excluded, *, reverse=False):
    """Only require observations on both addresses and neither on an exclusion list."""
    seen = set(flights["icao"]) - excluded
    pairs = [
        (old, new) if reverse else (new, old)
        for new, old in sorted(registrations.items())
        if new in seen and old in seen
    ]
    if not pairs:
        raise ValueError("No unexcluded registration changes with both histories")
    if len({code for pair in pairs for code in pair}) != 2 * len(pairs):
        raise ValueError("Expected disjoint address pairs")
    answers = pl.DataFrame(pairs, schema=["pia_icao", "real"], orient="row")
    aliases = flights.filter(pl.col("icao").is_in(answers["pia_icao"].implode()))
    targets = flights.filter(pl.col("icao").is_in(answers["real"].implode()))
    return strip_identity(aliases.with_columns(pia=pl.lit(True))), targets, answers


def summarize(answers, assigned, absent):
    missing = absent.filter("accepted")
    if set(missing["predicted_icao"]) & set(answers["real"]):
        raise ValueError("Withheld address survived the missing-history control")
    scored = (
        answers.join(assigned, on="pia_icao", validate="1:1")
        .join(
            absent.select("pia_icao", pl.col("accepted").alias("substitute")),
            on="pia_icao",
            validate="1:1",
        )
        .with_columns(
            correct=pl.col("accepted") & (pl.col("real") == pl.col("predicted_icao"))
        )
    )
    if len(scored) != len(answers):
        raise ValueError("Missing registration change in the benchmark result")

    def count(rows):
        result = recovery(len(rows), rows["accepted"].sum(), rows["correct"].sum())
        result["coverage"] = result["assigned"] / len(rows) if len(rows) else None
        result["wrong_without_histories"] = rows["substitute"].sum()
        return result

    return {
        "all": count(scored),
        "ladd": count(scored.filter("ladd")),
        "non_ladd": count(scored.filter(~pl.col("ladd"))),
        "by_method": {
            method: recovery(len(rows), len(rows), rows["correct"].sum())
            for (method,), rows in scored.filter("accepted").group_by("reason")
        },
    }


def _decisions(labels, raw, strict, *, present):
    """Keep abstentions too. Join the registered answer only after scoring."""
    decisions = raw.join(
        strict.select("pia_icao", "conservative", "conservative_exclusion"),
        on="pia_icao",
        validate="1:1",
    ).join(labels, on="pia_icao", validate="1:1")
    if len(decisions) != len(labels):
        raise ValueError("Incomplete registration change decisions")
    return decisions.with_columns(
        counterpart_present=pl.lit(present),
        correct=pl.col("accepted")
        & pl.col("predicted_icao").eq_missing(pl.col("real")),
    ).sort("pia_icao")


def validate(
    prepared: Path,
    aircraft_register: Path,
    exclude: list[Path],
    *,
    reverse: bool = False,
    history_model: Path | None = None,
    measurements: Path | None = None,
    trace_root: Path | None = None,
    profile_cache: Path | None = None,
    save_selection: Path | None = None,
    save_decisions: Path | None = None,
):
    if profile_cache and not trace_root:
        raise ValueError("A daily profile cache requires a local trace root")
    excluded = {
        i for path in exclude for i in pl.read_parquet(path, columns=["icao"])["icao"]
    }
    pairs = successive_registrations(read_register(aircraft_register))
    wanted = {i for pair in pairs.items() if excluded.isdisjoint(pair) for i in pair}
    flights = (
        pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
        .filter(pl.col("icao").is_in(sorted(wanted)))
        .collect(engine="streaming")
    )
    aliases, targets, answers = select(flights, pairs, excluded, reverse=reverse)
    del flights
    removed = sorted(set(answers["pia_icao"]) | set(answers["real"]))
    if save_selection:
        save_selection.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        pl.DataFrame({"icao": removed}).write_parquet(save_selection)
    # Keep the original lookup keys for profiles. These are naturally
    # separate streams, so no trace or daily measurement needs splitting.
    solver = IdentitySolver(
        aliases,
        history_model=load_model(history_model, measurements),
        altitude_observations=(
            pl.read_parquet(measurements / "altitudes.parquet")
            if measurements
            else None
        ),
        lower_altitude_observations=(
            pl.read_parquet(measurements / "lower_altitudes.parquet")
            if measurements
            else None
        ),
    )
    if solver.targets:
        raise ValueError("A registration survived masking")
    for batch in batches(prepared):
        solver.add_batch(batch.filter(~pl.col("icao").is_in(removed)))

    def solve():
        profiles = (
            collect_profiles(solver, prepared, trace_root, cache=profile_cache)
            if trace_root
            else {}
        )
        result = solver.resolve(profiles=profiles)
        # Evaluate the stricter selection before the candidate pool
        # changes. Neither the register nor any alias callsign is supplied.
        strict = solver.conservative_selection(result).with_columns(
            accepted=pl.col("conservative")
        )
        return result, strict

    absent, strict_absent = solve()
    solver.add_batch(targets)
    assigned, strict_assigned = solve()
    # Neither the register nor the association between the two addresses
    # is available to the solver. Score once per distinct airframe.
    labels = answers.join(
        targets.group_by("icao").agg(pl.col("ladd").any()),
        left_on="real",
        right_on="icao",
        validate="1:1",
    )
    report = {
        "masked": "earlier" if reverse else "later",
        "prepared": str(prepared),
        "source": str(aircraft_register),
        "exclusions": [str(path) for path in exclude],
        "excluded_addresses": len(excluded),
        "register_pairs": len(pairs),
        "selection_sha256": selection_digest(
            [f"{i} {j}" for i, j in answers.iter_rows()]
        ),
        "model_sha256": model_digests(history_model, measurements),
        "measurements": str(measurements) if measurements else None,
        "trace_root": str(trace_root) if trace_root else None,
        **summarize(labels, assigned, absent),
        "conservative": summarize(labels, strict_assigned, strict_absent),
    }
    if save_decisions:
        rows = pl.concat(
            [
                _decisions(labels, assigned, strict_assigned, present=True),
                _decisions(labels, absent, strict_absent, present=False),
            ]
        )
        save_decisions.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        rows.write_parquet(save_decisions)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--aircraft-register", required=True, type=Path)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--reverse", action="store_true", help="Mask the earlier address"
    )
    parser.add_argument("--history-model", type=Path)
    parser.add_argument("--measurements", type=Path)
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--profile-cache", type=Path)
    parser.add_argument(
        "--save-selection",
        type=Path,
        help="Save both addresses of each selected aircraft for exclusion in later tests",
    )
    parser.add_argument(
        "--save-decisions",
        type=Path,
        help="Parquet file with test labels and decisions with and without the counterpart",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    summary = validate(**args)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["all"]))


if __name__ == "__main__":
    main()
