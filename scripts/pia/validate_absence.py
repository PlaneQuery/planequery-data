"""Check abstention when a masked history spans every available flight.

The hidden aircraft never contributes an ordinary flight. A retained
service ID can still be shared by several aircraft. Run separately from
the partial-history tests because there is no visible true counterpart.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.airframes import read_register
from pia.local import batches, prepared_parts
from pia.solver import IdentitySolver, Policy
from pia.study import DEFAULT_MODEL, load_model
from scripts.pia.masked_benchmark import (
    masked_altitudes,
    masked_profiles,
    model_digests,
    selection_digest,
    strip_identity,
)


def conceal(flights: pl.DataFrame, ids: list[str], *, keep_services=False):
    """The source must be completely absent, even on an unmasked date."""
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected a nonempty selection of distinct aircraft")
    if set(flights["icao"]) != set(ids) or flights["pia"].any():
        raise ValueError(
            "Expected ordinary flights for all and only the selected aircraft"
        )
    codes = {i: f"masked{k}" for k, i in enumerate(sorted(ids))}
    labels = pl.DataFrame({"pia_icao": list(codes.values()), "real": list(codes)})
    moved = flights.with_columns(
        pl.col("icao").replace_strict(codes),
        pia=pl.lit(True),
    )
    return strip_identity(moved, keep_services=keep_services), labels


def count(selection, decisions):
    answers = dict(selection.select("pia_icao", "real").rows())
    if (
        len(answers) != len(selection)
        or len(decisions) != len(answers)
        or set(decisions["pia_icao"]) != set(answers)
    ):
        raise ValueError("Expected a decision for each concealed address")
    accepted = decisions.filter("accepted")
    wrong = Counter()
    for code, target, method in accepted.select(
        "pia_icao", "predicted_icao", "reason"
    ).iter_rows():
        if not target:
            raise ValueError("A match is missing its target")
        if target != answers[code]:
            wrong[method] += 1
    return {
        "cases": len(decisions),
        "abstained": len(decisions) - len(accepted),
        "correct": len(accepted) - wrong.total(),
        "substitutes": wrong.total(),
        "substitutes_by_method": dict(wrong),
    }


def benchmark(
    study, traces, register, profile_cache, selection, excluded, keep_services
):
    prepared = study / "flight" / "prepared"
    measurements = study / "measurements"
    ids = pl.read_parquet(selection, columns=["icao"])["icao"].to_list()
    if excluded.intersection(ids):
        raise ValueError("Selection intersects excluded aircraft")
    flights = (
        pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
        .filter(pl.col("icao").is_in(ids))
        .collect(engine="streaming")
    )
    masked, labels = conceal(flights, ids, keep_services=keep_services)
    truth = dict(labels.select("pia_icao", "real").rows())
    model = load_model(DEFAULT_MODEL, measurements, masked=masked, labels=labels)
    solver = IdentitySolver(
        masked,
        aircraft_register=read_register(register),
        history_model=model,
        altitude_observations=masked_altitudes(
            measurements / "altitudes.parquet", masked, labels
        ),
        lower_altitude_observations=masked_altitudes(
            measurements / "lower_altitudes.parquet", masked, labels
        ),
    )
    for batch in batches(prepared):
        solver.add_batch(batch.filter(~pl.col("icao").is_in(ids)))
    profiles = masked_profiles(solver, prepared, masked, truth, traces, profile_cache)
    if set(ids).intersection(solver.seen | profiles.keys()):
        raise ValueError("A withheld ordinary history or profile was retained")
    full = solver.resolve(profiles=profiles)
    strict = solver.resolve(
        Policy(conservative=True, reject_registration_conflicts=True),
        profiles,
    )
    return {
        "selection_sha256": selection_digest(ids),
        "keep_services": keep_services,
        "flight_rows": len(masked),
        "model_sha256": model_digests(DEFAULT_MODEL, measurements),
        "full": count(labels, full),
        "uncontested": count(labels, strict),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--aircraft-register", type=Path, required=True)
    parser.add_argument("--profile-cache", type=Path)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--exclude", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--keep-services",
        action="store_true",
        help="Retain non-registration flight IDs on hidden histories",
    )
    args = parser.parse_args()
    excluded = {
        i
        for path in args.exclude
        for i in pl.read_parquet(path, columns=["icao"])["icao"]
    }
    result = benchmark(
        args.study,
        args.trace_root,
        args.aircraft_register,
        args.profile_cache,
        args.selection,
        excluded,
        args.keep_services,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
