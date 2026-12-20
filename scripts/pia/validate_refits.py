"""Replay ordinary masks to test whether stability across refits catches errors.

Keep the input population and all measured features fixed at each removal
level. An answer must already be accepted by the baseline. A disagreement
with any refit disqualifies it, even if the other models gave the same answer.
"""

import argparse
import json
import random
import sys
from functools import partial
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.airframes import read_register
from pia.history_model import HistoryModel
from pia.local import batches, prepared_parts
from pia.profile_samples import (
    profile_ids,
    profile_requests,
    sample_profiles,
    trace_dates,
)
from pia.signature_model import Measurements, SignatureModel
from pia.signatures import measurement_days, read_signatures
from pia.solver import IdentitySolver, Policy
from pia.study import DEFAULT_MODEL
from scripts.pia.evaluate_local import model_digests
from scripts.pia.masked_benchmark import (
    _withheld_count,
    mask,
    masked_altitudes,
    masked_requests,
    selection_digest,
)


def score(truth, baseline, refits):
    """Count errors retained and removed. Abstentions never count as agreements."""
    if not refits:
        raise ValueError("Expected at least one refit")
    if any(run.keys() - truth.keys() for run in (baseline, *refits)):
        raise ValueError("Unexpected address in masked results")

    def metrics(run):
        assigned = len(run)
        correct = sum(truth[i] == target for i, target in run.items())
        return {"assigned": assigned, "correct": correct, "wrong": assigned - correct}

    support = {
        i: sum(i in run for run in refits)
        for i, target in baseline.items()
        if all(i not in run or run[i] == target for run in refits)
    }
    repeated = {}
    for n in range(1, len(refits) + 1):
        repeated[str(n)] = metrics(
            {i: baseline[i] for i, c in support.items() if c >= n}
        )
    return {
        "cases": len(truth),
        "baseline": metrics(baseline),
        "refits": [metrics(run) for run in refits],
        "switched": len(baseline) - len(support),
        "without_switches": repeated,
    }


def _check(report, codes, weights):
    if (
        not codes
        or not all(isinstance(i, str) and i for i in codes)
        or len(codes) != len(set(codes))
        or len(codes) != report["all"]["cases"]
        or selection_digest(codes) != report["selection_sha256"]
    ):
        raise ValueError("Expected the original selection")
    if not all(
        report[k]
        for k in ["reject_registration_conflicts", "use_register", "conservative"]
    ) or any(
        report.get(k)
        for k in [
            "keep_services",
            "keep_broadcasts",
            "calendar",
            "patterns",
            "multiple",
            "service_split",
        ]
    ):
        raise ValueError("Expected single-address masks with all flight IDs hidden")
    if (
        not weights
        or report["model_sha256"] != weights[0]
        or not all(len(pair) == 2 for pair in weights)
    ):
        raise ValueError("Expected original baseline and both fitted models")
    if len(weights) < 2 or len(set(map(tuple, weights))) != len(weights):
        raise ValueError("Each fit must have distinct weights")


def _models(files, directory, masked, answers):
    import lightgbm as lgb

    options = {"masked": masked, "labels": answers}
    values = Measurements(read_signatures(directory, **options))
    daily = partial(measurement_days, directory, **options)
    models = []
    for path in files:
        fitted = lgb.Booster(model_file=str(path.with_suffix(".signatures.txt")))
        model = HistoryModel.load(path, SignatureModel(fitted, values, daily=daily))
        if not model.extended:
            raise ValueError("All models must rank the same extended candidate set")
        models.append(model)
    return models


def _predict(solver, models, prepared, masked, truth, trace_root, cache):
    # Model weights do not affect the extended candidate generation. The
    # shortlist for equipment sampling can change, so compute it separately.
    groups = []
    for model in models:
        solver.history_model = model
        groups.append(profile_ids(solver))
    ids = set.union(*groups)
    other = ids - truth.keys() - set(truth.values())
    dates = trace_dates(trace_root, cache)
    ordinary = profile_requests(prepared, other, dates).with_columns(
        pl.col("icao").alias("physical")
    )
    selected = masked_requests(masked, truth, ids, dates)
    requests = pl.concat([ordinary, selected]).sort("day", "physical")
    available = sample_profiles(requests, trace_root, cache)
    policy = Policy(conservative=True, reject_registration_conflicts=True)
    results = []
    for model, wanted in zip(models, groups, strict=True):
        solver.history_model = model
        profiles = {i: p for i, p in available.items() if i in wanted}
        rows = solver.resolve(policy, profiles)
        if len(rows) != len(truth) or set(rows["pia_icao"]) != truth.keys():
            raise ValueError("Missing masked decisions")
        results.append(
            dict(
                rows.filter("accepted").select("pia_icao", "predicted_icao").iter_rows()
            )
        )
    return results


def validate(
    *,
    study: Path,
    benchmark: Path,
    selection: Path,
    trace_root: Path,
    profile_cache: Path,
    aircraft_register: Path,
    baseline: Path,
    refits: list[Path],
):
    prepared = study / "flight" / "prepared"
    measurements = study / "measurements"
    report = json.loads(benchmark.read_text())
    ids = pl.read_parquet(selection, columns=["icao"])["icao"].to_list()
    files = [baseline, *refits]
    weights = [model_digests(path, measurements) for path in files]
    _check(report, ids, weights)
    ids.sort()
    seed = report["seed"]
    flights = (
        pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
        .filter(pl.col("icao").is_in(ids))
        .collect()
    )
    masked, answers = mask(
        flights,
        len(ids),
        seed + 3474,
        sparse=report["sparse"],
        low_activity=report["low_activity"],
    )
    truth = dict(answers.select("pia_icao", "real").iter_rows())
    if len(truth) != len(ids) or set(truth.values()) != set(ids):
        raise ValueError("Inconsistent source histories")
    models = _models(files, measurements, masked, answers)
    solver = IdentitySolver(
        masked.filter("pia"),
        aircraft_register=read_register(aircraft_register),
        history_model=models[0],
        altitude_observations=masked_altitudes(
            measurements / "altitudes.parquet", masked, answers
        ),
        lower_altitude_observations=masked_altitudes(
            measurements / "lower_altitudes.parquet", masked, answers
        ),
    )
    del flights
    for batch in batches(prepared):
        solver.add_batch(batch.filter(~pl.col("icao").is_in(ids)))

    # Reproduce the nested omissions in masked_benchmark.benchmark.
    levels = {
        int(k): _withheld_count(len(ids), int(k)) for k in report["mixed_absence"]
    }
    if "wrong_without_histories" in report["all"]:
        levels[100] = len(ids)
    levels[0] = 0
    remaining = ids.copy()
    random.Random(f"absence:{seed}").shuffle(remaining)
    counterparts = masked.filter(~pl.col("pia"))
    tests = {}
    for percent, n in sorted(levels.items(), reverse=True):
        if n < len(remaining):
            solver.add_batch(counterparts.filter(pl.col("icao").is_in(remaining[n:])))
        remaining = remaining[:n]
        if solver.seen.intersection(remaining):
            raise ValueError("Masked counterpart present")
        original, *trials = _predict(
            solver, models, prepared, masked, truth, trace_root, profile_cache
        )
        if any(
            set(run.values()).intersection(remaining) for run in (original, *trials)
        ):
            raise ValueError("Absent counterpart selected")
        row = score(truth, original, trials)
        if percent == 100:
            expected = {"correct": 0, "wrong": report["all"]["wrong_without_histories"]}
        elif percent == 0:
            expected = report["all"]
        else:
            expected = report["mixed_absence"][str(percent)]["all"]
        if any(row["baseline"][key] != expected[key] for key in ("correct", "wrong")):
            raise ValueError(
                f"Did not reproduce original benchmark at {percent}% absent"
            )
        tests[str(percent)] = row
        print(f"Checked {percent}% missing", file=sys.stderr, flush=True)
    return {
        "benchmark": str(benchmark),
        "selection_sha256": report["selection_sha256"],
        "seed": seed,
        "weights": weights,
        "tests": tests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "study",
        "benchmark",
        "selection",
        "trace-root",
        "profile-cache",
        "aircraft-register",
    ):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--refits",
        type=Path,
        nargs="+",
        required=True,
        help="Additional history.txt paths, each with its companion signature fit",
    )
    print(json.dumps(validate(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
