"""Test both recovery and abstention by masking real local flight histories."""

import argparse
import json
import random
import sys
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.local import batches, prepared_parts
from pia.solver import IdentitySolver, Policy
from scripts.pia.evaluate_local import (
    assignment_changes,
    profile_ids,
    profile_requests,
    sample_profiles,
    trace_dates,
)

POSITIONS = ("suffix", "prefix", "middle")
MODES = (*POSITIONS, "rotating", "missing")
SPARSE_SIZES = {"one": (1, 1), "two_to_four": (2, 4), "five_to_nine": (5, 9)}
LOW_ACTIVITY = {
    "two_to_four_total": (2, 4),
    "five_to_nine_total": (5, 9),
    "ten_to_nineteen_total": (10, 19),
}


def _modes(sparse: bool, low_activity: bool):
    if sparse and low_activity:
        raise ValueError("Choose either sparse masks or low-activity histories")
    if low_activity:
        return tuple(LOW_ACTIVITY)
    return tuple(SPARSE_SIZES) if sparse else MODES


def strip_identity(frame: pl.DataFrame) -> pl.DataFrame:
    """Remove information that would give away an artificially masked alias."""
    return frame.with_columns(
        (pl.col("ladd") & ~pl.col("pia")).alias("ladd"),
        *(
            pl.when("pia").then(pl.lit("")).otherwise(pl.col(c)).alias(c)
            for c in (
                "registration",
                "callsign",
                "aircraft_type",
                "owner",
                "aircraft_description",
            )
            if c in frame
        ),
    )


def mask(
    frame: pl.DataFrame,
    count: int,
    seed: int = 31848,
    *,
    sparse: bool = False,
    low_activity: bool = False,
):
    """Keep timing and location noise. Remove all explicit identity fields."""
    rng = random.Random(seed)
    modes = _modes(sparse, low_activity)
    answers = []
    groups = []
    for i, history in enumerate(
        frame.sort(["icao", "takeoff_time"]).partition_by("icao")
    ):
        n = len(history)
        mode = modes[i % len(modes)]
        if low_activity:
            # Test sparse evidence on both sides. Split once at a random
            # interior boundary, retaining at least one flight per address.
            if not 2 <= n <= 19:
                raise ValueError("Low-activity histories need 2 to 19 flights")
            mode = next(k for k, (lo, hi) in LOW_ACTIVITY.items() if lo <= n <= hi)
            position = rng.choice(("prefix", "suffix"))
            length = rng.randrange(1, n)
        elif sparse:
            # Balance all three positions within each size group. These
            # small blocks model aliases with very few observed flights.
            position = POSITIONS[(i // len(modes)) % len(POSITIONS)]
            length = rng.randint(*SPARSE_SIZES[mode])
        else:
            position = mode
            length = max(2, int(n * rng.uniform(0.1, 0.85)))
        if position == "prefix":
            start = 0
        elif position == "suffix":
            start = n - length
        else:
            start = rng.randint(1, n - length - 1)
        flags = [start <= k < start + length for k in range(n)]
        if mode == "rotating":
            period = rng.randint(4, 16)
            flags = [(k // period) % 2 == 1 for k in range(n)]
        alias = f"masked{i}"
        real = history["icao"][0]
        history = history.with_columns(pl.Series("pia", flags))
        if mode == "missing":
            keep = [rng.random() > 0.15 for _ in range(n)]
            if not any(keep[start : start + length]):
                keep[start] = True
            if not any(keep[:start]) and not any(keep[start + length :]):
                keep[0] = True
            history = history.filter(pl.Series(keep))
        if not history["pia"].any():
            continue
        answers.append((alias, real, mode))
        groups.append(
            history.with_columns(
                pl.when("pia")
                .then(pl.lit(alias))
                .otherwise(pl.col("icao"))
                .alias("icao"),
            )
        )
    if len(answers) != count:
        raise ValueError(f"Expected {count} masked histories, got {len(answers)}")
    return strip_identity(pl.concat(groups)), pl.DataFrame(
        answers, schema=["pia_icao", "real", "mode"], orient="row"
    )


def masked_requests(
    masked: pl.DataFrame, truth: dict[str, str], ids: set[str], dates: set[date]
):
    """Choose independent traces on each side of the artificial switch.

    A trace contains a whole UTC day. Discard days containing observations
    of both identities before choosing the longest six days per address.
    """
    samples = masked.select(
        "icao",
        pl.col("icao").replace(truth).alias("physical"),
        pl.col("takeoff_time").dt.date().alias("day"),
        pl.col("landing_time").dt.date().alias("last_day"),
        (pl.col("landing_time") - pl.col("takeoff_time")).alias("duration"),
    )
    # A flight landing after midnight occupies more than its departure day.
    shared = (
        samples.select(
            "physical", "icao", pl.date_ranges("day", "last_day").alias("day")
        )
        .explode("day", empty_as_null=False)
        .group_by("physical", "day")
        .agg(pl.col("icao").n_unique())
        .filter(pl.col("icao") > 1)
    )
    return (
        samples.filter(pl.col("day").is_in(sorted(dates)))
        .join(shared, on=["physical", "day"], how="anti")
        .filter(pl.col("icao").is_in(sorted(ids)))
        .group_by("icao", "day", "physical")
        .agg(pl.col("duration").sum())
        .sort(["icao", "duration", "day"], descending=[False, True, False])
        .group_by("icao", maintain_order=True)
        .head(6)
        .select("day", "icao", "physical")
    )


def masked_profiles(solver, prepared, masked, truth, root):
    ids = profile_ids(solver)
    dates = trace_dates(root)
    controls = ids - truth.keys() - set(truth.values())
    ordinary = profile_requests(prepared, controls, dates).with_columns(
        pl.col("icao").alias("physical")
    )
    requests = pl.concat([ordinary, masked_requests(masked, truth, ids, dates)]).sort(
        "day", "physical"
    )
    return sample_profiles(requests, root)


def benchmark(
    prepared: Path,
    count: int = 800,
    *,
    seed: int = 28374,
    excluded: set[str] | None = None,
    ladd: bool = True,
    sparse: bool = False,
    low_activity: bool = False,
    trace_root: Path | None = None,
    save_selection: Path | None = None,
) -> dict:
    if count <= 0:
        raise ValueError("The benchmark needs at least one history")
    modes = _modes(sparse, low_activity)
    eligible = (
        pl.col("len").is_between(2, 19)
        if low_activity
        else pl.col("len").is_between(20, 1400) & (pl.col("days") >= 120)
    )
    # Check completeness before drawing a cohort or writing its selection.
    parts = prepared_parts(prepared)
    ordinary = pl.scan_parquet(parts, hive_partitioning=False)
    population = pl.concat(
        [
            pl.scan_parquet(part, hive_partitioning=False)
            .group_by("icao")
            .agg(
                pl.len(),
                pl.col("ladd").any(),
                pl.col("category").mode().sort().first(),
                (pl.col("landing_time").max() - pl.col("takeoff_time").min())
                .dt.total_days()
                .alias("days"),
            )
            .filter(
                eligible
                & (pl.col("ladd") == ladd)
                & pl.col("category").is_in(["A1", "A2", "A3", "A7"])
            )
            .collect()
            for part in parts
        ]
    ).sort("icao")
    if excluded:
        population = population.filter(~pl.col("icao").is_in(sorted(excluded)))
    if len(population) < count:
        raise ValueError(
            f"Only {len(population)} eligible histories for {count} requested masks"
        )
    ids = population.sample(n=count, seed=seed)["icao"].to_list()
    if save_selection:
        save_selection.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        pl.DataFrame({"icao": sorted(ids)}).write_parquet(save_selection)
    flights = ordinary.filter(pl.col("icao").is_in(ids)).collect()
    masked, answers = mask(
        flights, count, seed + 3474, sparse=sparse, low_activity=low_activity
    )
    solver = IdentitySolver(masked.filter("pia"))
    # No original copy of a masked flight may remain in the background.
    for batch in batches(prepared):
        solver.add_batch(batch.filter(~pl.col("icao").is_in(ids)))
    solver.add_batch(masked.filter(~pl.col("pia")))
    truth = dict(answers.select("pia_icao", "real").iter_rows())
    profiles = (
        masked_profiles(solver, prepared, masked, truth, trace_root)
        if trace_root
        else {}
    )

    def evaluate_policy(policy):
        predictions = solver.resolve(policy, profiles)
        # Remove only the correct pairing for each alias. All distractors remain.
        negatives = solver.resolve(policy, profiles, forbidden_mapping=truth).select(
            "pia_icao", pl.col("accepted").alias("wrong_if_absent")
        )
        result = answers.join(predictions, on="pia_icao").join(negatives, on="pia_icao")
        if result.height != count:
            raise ValueError("An address is missing from the benchmark results")
        return result.with_columns(
            (pl.col("accepted") & (pl.col("real") == pl.col("predicted_icao"))).alias(
                "correct"
            )
        )

    def summarize(df):
        n_valid = df["correct"].sum()
        n_accepted = df["accepted"].sum()
        return {
            "cases": df.height,
            "correct": n_valid,
            "assigned": n_accepted,
            "wrong": n_accepted - n_valid,
            "wrong_if_absent": df["wrong_if_absent"].sum(),
        }

    result = evaluate_policy(Policy())
    independent = evaluate_policy(Policy(joint=False))
    return {
        "seed": seed,
        "ladd": ladd,
        "sparse": sparse,
        "low_activity": low_activity,
        "eligible": population.height,
        "profiles": len(profiles),
        "all": summarize(result),
        "independent": summarize(independent),
        "joint_assignment_changes": assignment_changes(independent, result, set(truth)),
        **{m: summarize(result.filter(pl.col("mode") == m)) for m in modes},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--count", type=int, default=800)
    parser.add_argument("--seed", type=int, default=28374)
    parser.add_argument(
        "--exclude",
        type=Path,
        help="Parquet with an icao column of development aircraft to exclude",
    )
    parser.add_argument(
        "--save-selection",
        type=Path,
        help="Save the selected addresses for exclusion from later tests",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--sparse",
        action="store_true",
        help="Hide short blocks of one, two to four or five to nine flights",
    )
    scope.add_argument(
        "--low-activity",
        action="store_true",
        help="Split a history of 2 to 19 total flights at one random boundary",
    )
    parser.add_argument(
        "--non-ladd",
        action="store_true",
        help="Stress test on aircraft never flagged LADD",
    )
    parser.add_argument(
        "--trace-root",
        type=Path,
        help="Use independent local equipment observations on each side of the mask",
    )
    args = parser.parse_args()
    excluded = (
        set(pl.read_parquet(args.exclude, columns=["icao"])["icao"])
        if args.exclude
        else None
    )
    print(
        json.dumps(
            benchmark(
                args.prepared,
                args.count,
                seed=args.seed,
                excluded=excluded,
                ladd=not args.non_ladd,
                sparse=args.sparse,
                low_activity=args.low_activity,
                trace_root=args.trace_root,
                save_selection=args.save_selection,
            ),
            indent=2,
        )
    )
