"""Hold out the registration of each flown PIA address once.

An aircraft may have several aliases. The solver can use direct observations
of aliases in other folds. Also run the global callsign masks in evaluate_local
to measure performance when none of those observations are available.
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.airframes import read_register
from pia.history import canonical_icao
from pia.local import CATALOGUE
from pia.solver import IdentitySolver, Policy
from scripts.pia import evaluate_local as evaluation

DEFAULT_MODEL = ROOT / "models" / "pia" / "history.txt"


def partition(aliases: set[str], count: int) -> list[set[str]]:
    """Balance folds by address, independently of registration and activity."""
    if not 2 <= count <= len(aliases):
        raise ValueError("Choose between two folds and one per alias")
    ordered = sorted(aliases, key=lambda i: hashlib.sha256(i.encode()).digest())
    return [set(ordered[k::count]) for k in range(count)]


def mask(flights, broadcasts, plans, held):
    """Keep only service flight IDs on the held addresses in both feeds."""
    hidden = sorted(held)

    def masked(rows, key):
        return rows.with_columns(
            pl.when(pl.col(key).is_in(hidden))
            .then(evaluation.service_callsign())
            .otherwise(pl.col("callsign"))
            .alias("callsign")
        )

    return (
        masked(flights, "icao"),
        masked(broadcasts, "pia_icao").filter(pl.col("callsign") != ""),
        plans.filter(~pl.col("pia_icao").is_in(hidden)),
    )


def held_results(result, expected):
    """Discard every decision where the registration could have been seen."""
    rows = result.filter(pl.col("pia_icao").is_in(sorted(expected)))
    if set(rows["pia_icao"]) != expected or len(rows) != len(expected):
        raise ValueError("Expected one decision per held address with flights")
    if rows.filter(pl.col("registration_candidates") > 0).height:
        raise ValueError("A held registration survived masking")
    return rows


def fold_results(solver, profiles, expected):
    """Apply each policy to the entire fold before selecting held addresses.

    A held prediction may rely on an unmasked alias. Removing that alias
    from the decisions before checking dependencies can change the result.
    The solver here has no handoff traces, so the uncontested list consists
    exclusively of timeline-compatible matches.
    """
    result = held_results(solver.resolve(profiles=profiles), expected)
    policy = Policy(conservative=True, reject_registration_conflicts=True)
    strict = held_results(solver.resolve(policy, profiles), expected)
    selected = strict.filter("accepted").select("pia_icao", "predicted_icao")
    if selected.join(result.filter("accepted"), how="anti", on=selected.columns).height:
        raise ValueError("The uncontested policy introduced a new assignment")
    return result.with_columns(
        uncontested=pl.col("pia_icao").is_in(selected["pia_icao"].implode())
    )


def references_with_peers(groups, truth):
    """Find labelled aliases of a shared target in different folds.

    A label on a peer may come only from a historical reference. Having
    a peer does not imply the solver could see that peer's registration.
    """
    appearances = defaultdict(set)
    for k, held in enumerate(groups):
        for i in held & truth.keys():
            appearances[truth[i]].add(k)
    return {i: j for i, j in truth.items() if len(appearances[j]) > 1}


def validate(
    study: Path,
    trace_root: Path,
    aircraft_register: Path,
    *,
    folds: int = 5,
    profile_cache: Path | None = None,
    history_model: Path = DEFAULT_MODEL,
):
    prepared = study / "flight" / "prepared"
    signals = study / "tracked-signals"
    measurements = study / "measurements"
    flights = pl.read_parquet(prepared / "pia.parquet")
    broadcasts = pl.read_parquet(signals / "callsigns.parquet")
    plans = pl.read_parquet(signals / "registrations.parquet")
    # Route evidence is derived across addresses. Withhold it in every
    # fold, even for the aliases allowed to retain their direct filings.
    if "via_route" in plans:
        plans = plans.filter(~pl.col("via_route").fill_null(False))
    catalogue = set(pl.read_csv(CATALOGUE)["icao"])
    flown = set(flights["icao"])
    aliases = catalogue | flown | set(broadcasts["pia_icao"]) | set(plans["pia_icao"])
    if any(not i or canonical_icao(i) != i for i in aliases):
        raise ValueError("Use canonical addresses in all study inputs")
    groups = partition(aliases, folds)
    shared = {
        "excluded_icaos": aliases,
        "aircraft_register": read_register(aircraft_register),
        "altitude_observations": pl.read_parquet(measurements / "altitudes.parquet"),
        "lower_altitude_observations": pl.read_parquet(
            measurements / "lower_altitudes.parquet"
        ),
        "history_model": evaluation.load_model(history_model, measurements),
    }
    results = []
    for n, held in enumerate(groups, 1):
        print(f"Registration holdout {n}/{folds}", flush=True)
        rows, calls, filings = mask(flights, broadcasts, plans, held)
        # Raw handoffs can reveal a registration. Only sample equipment.
        solver = IdentitySolver(
            rows,
            callsign_observations=calls,
            registration_observations=filings,
            **shared,
        )
        if any(solver.targets.get(i) for i in held):
            raise ValueError("Unexpected registration in the masked solver")
        evaluation._add_histories(solver, prepared, None, len(rows))
        profiles = evaluation.collect_profiles(
            solver, prepared, trace_root, cache=profile_cache
        )
        results.append(fold_results(solver, profiles, held & flown))
        del solver

    result = pl.concat(results)
    # Build the comparison set only after all predictions are immutable.
    transmissions = evaluation._transmitted_registrations(
        flights, broadcasts, catalogue, aliases
    )
    truth, rejected = evaluation.reference_targets(
        result, catalogue, plans, flown, aliases, transmissions=transmissions
    )
    peers = references_with_peers(groups, truth)

    def report(rows):
        selected = rows.filter("accepted", pl.col("pia_icao").is_in(sorted(catalogue)))
        return {
            "assigned": len(selected),
            "all": evaluation.reference_report(selected, truth, rejected),
            "reference_peer_in_another_fold": evaluation.agreement(
                dict(selected.select("pia_icao", "predicted_icao").iter_rows()), peers
            ),
            "direct": evaluation.compare_plans(rows, plans, catalogue),
        }

    return {
        "folds": folds,
        "model_sha256": evaluation.model_digests(history_model, measurements),
        "catalogue_with_flights": len(catalogue & flown),
        **report(result),
        "uncontested": report(result.with_columns(accepted=pl.col("uncontested"))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--aircraft-register", type=Path, required=True)
    parser.add_argument("--history-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--profile-cache", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    report = validate(**args)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["all"]["addresses"], indent=2))
