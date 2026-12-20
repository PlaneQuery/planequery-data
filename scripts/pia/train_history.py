"""Fit a local history ranker by concealing parts of ordinary flight histories."""

import argparse
import json
import sys
from collections import Counter
from datetime import date
from functools import cached_property
from pathlib import Path
from random import Random

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.history import canonical_icao
from pia.history_model import HistoryModel, ModelPair, features
from pia.local import prepared_parts
from pia.signature_model import Measurements, SignatureModel
from pia.signatures import read_signatures
from pia.solver import IdentitySolver, history_score
from scripts.pia.evaluate_local import model_digests
from scripts.pia.masked_benchmark import mask, selection_digest, strip_identity


def _blocks(flights: pl.DataFrame, seed: int):
    """Mix long and sparse blocks, including aircraft with little history."""
    sizes = flights.group_by("icao").len().sort("icao")
    active = sizes.filter(pl.col("len") >= 20)["icao"].to_list()
    short = sizes.filter(pl.col("len") < 20)["icao"].to_list()
    Random(seed).shuffle(active)
    n = len(active) // 3
    frames, labels = [], []
    for k, group in enumerate((active[n:], active[:n], short)):
        if not group:
            continue
        rows, truth = mask(
            flights.filter(pl.col("icao").is_in(group)),
            len(group),
            seed + 3474 + k,
            sparse=k == 1,
            low_activity=k == 2,
        )
        rows = rows.with_columns(
            icao=pl.when("pia")
            .then(pl.lit(f"{k}/") + pl.col("icao"))
            .otherwise(pl.col("icao"))
        )
        truth = truth.with_columns(pia_icao=pl.lit(f"{k}/") + pl.col("pia_icao"))
        frames.append(rows)
        labels.append(truth)
    return pl.concat(frames), pl.concat(labels)


def _trips(flights: pl.DataFrame, seed: int):
    """Prefer changes during long stops and at home. Leave gaps in some trips."""
    rng = Random(seed)
    groups, labels = [], []
    ordered = flights.sort(["icao", "takeoff_time"])
    for number, rows in enumerate(ordered.partition_by("icao")):
        n = len(rows)
        alias = f"trips{number}"
        real = rows.item(0, "icao")
        departures = rows["takeoff_airport_ident"].to_list()
        arrivals = rows["landing_airport_ident"].to_list()
        sites = Counter(ap for ap in departures + arrivals if ap)
        home = max(sites, key=sites.get, default=None)
        gaps = (rows["takeoff_time"][1:] - rows["landing_time"][:-1]).dt.total_hours()
        home_weight = rng.choice((1, 3, 6, 12))
        time_weight = rng.choice((1, 2, 4))
        weights = [
            (home_weight if home and a == b == home else 1)
            * (time_weight if gap >= 6 else 1)
            for a, b, gap in zip(arrivals[:-1], departures[1:], gaps)
        ]
        count = 1 if n < 8 else rng.choice((1, 1, 2, 3, 5, 8, 16))
        cuts = sorted(set(rng.choices(range(1, n), weights, k=count)))
        trip = np.searchsorted(cuts, np.arange(n), side="right")
        flags = trip % 2 == rng.randint(0, 1)
        keep = np.ones(n, dtype=bool)
        if len(cuts) >= 3 and rng.random() < 0.5:
            keep[trip == rng.randrange(len(cuts) + 1)] = False
        if rng.random() < 0.3:
            retained = np.array([rng.random() >= 0.15 for _ in range(n)]) & keep
            if (flags & retained).any() and (~flags & retained).any():
                keep = retained
        groups.append(
            rows.with_columns(
                pl.Series("pia", flags),
                pl.when(pl.Series(flags))
                .then(pl.lit(alias))
                .otherwise(pl.col("icao"))
                .alias("icao"),
            ).filter(pl.Series(keep))
        )
        labels.append((alias, real, "trips"))
    return strip_identity(pl.concat(groups)), pl.DataFrame(
        labels, schema=["pia_icao", "real", "mode"], orient="row"
    )


def _ordinary(paths: Path | list[Path], as_of: date | None):
    flights = pl.scan_parquet(paths, hive_partitioning=False)
    if as_of:
        flights = flights.filter(pl.col("landing_time").dt.date() <= as_of)
    return flights


class _AllCategoriesTrainingPool(IdentitySolver):
    """Reproduce the original fit, which included noisy category histories.

    These are ordinary flights with a known synthetic split. Keep this
    exception local to example collection. A real alias with multiple
    recurring categories still cannot be assigned during inference.
    """

    @cached_property
    def mixed_categories(self) -> set[str]:
        return set()


def examples(
    prepared: Path,
    codes: list[str],
    seed: int,
    *,
    trips: bool,
    extended: bool,
    as_of: date | None = None,
    include_mixed_categories: bool = False,
    excluded: frozenset[str] = frozenset(),
):
    """Generate candidates with the same complete-history search used in inference."""
    if not excluded.isdisjoint(codes):
        raise ValueError("Cannot mask a held-out aircraft for training")
    parts = prepared_parts(prepared)
    selected = pl.col("icao").is_in(codes)
    flights = _ordinary(parts, as_of).filter(selected).collect(engine="streaming")
    counts = flights.group_by("icao").len()
    if counts.height != len(codes) or not codes or counts["len"].min() < 2:
        raise ValueError("Each training address needs at least two ordinary flights")
    masked, labels = (_trips if trips else _blocks)(flights, seed)
    pool = _AllCategoriesTrainingPool if include_mixed_categories else IdentitySolver
    solver = pool(masked.filter("pia"), collect_model_pairs=extended)
    # A validation aircraft can otherwise become a negative training
    # example even when it never supplies a synthetic alias.
    solver.add_batch(masked.filter(~pl.col("pia")))
    omit = pl.col("icao").is_in(sorted(excluded.union(codes)))
    for path in parts:
        solver.add_batch(_ordinary(path, as_of).filter(~omit).collect())
    if not excluded.isdisjoint(solver.seen):
        raise ValueError("A held-out aircraft survived the training scan")
    records = solver.model_pairs
    if records is None:
        records = [
            ModelPair(e, ()) for items in solver.evidence.values() for e in items
        ]
    records = sorted(
        (p for p in records if not p.evidence.stale_timing),
        key=lambda p: (p.evidence.pia, p.evidence.real),
    )
    return masked, labels, records


def history_examples(records: list[ModelPair], labels: pl.DataFrame):
    truth = dict(labels.select("pia_icao", "real").iter_rows())
    return (
        np.asarray([features(e) + extra for e, extra in records], dtype=np.float32),
        np.asarray([truth[e.pia] == e.real for e, _ in records], dtype=bool),
    )


def signature_examples(
    records: list[ModelPair],
    positive: np.ndarray,
    measurements: Measurements,
    seed: int,
):
    """Compare a measured true pair to a sample of plausible distractors.

    Prefer rivals of similar sample size and privacy status. An aircraft
    with many competitors receives the same total weight as one with few.
    """
    pairs = [e for e, _ in records]
    left, right, valid = measurements.indices(pairs)
    by_alias = np.full(len(measurements.lookup), -1, dtype=int)
    hits = np.flatnonzero(positive & valid)
    by_alias[left[hits]] = hits
    alternatives = np.flatnonzero(~positive & valid)
    rivals = alternatives[by_alias[left[alternatives]] >= 0]
    matched = by_alias[left[rivals]]
    days = measurements.values[:, 0]
    gap = np.abs(np.log(days[right[matched]] / days[right[rivals]]))
    similar = np.array(
        [pairs[i].ladd == pairs[j].ladd for i, j in zip(matched, rivals, strict=True)]
    )
    quality = np.array([history_score(pairs[i]) for i in rivals])
    preference = (
        np.exp(-0.6 * np.minimum(gap, 4))
        * (0.35 + 0.65 * similar)
        * (0.4 + 0.6 / (1 + np.exp(-np.clip(quality / 5, -15, 15))))
    )
    rng = np.random.default_rng(seed)
    # Exponential races sample without replacement within each history.
    order = np.lexsort((rng.exponential(size=len(rivals)) / preference, matched))
    cases, starts, counts = np.unique(
        matched[order], return_index=True, return_counts=True
    )
    within = np.arange(len(order)) - np.repeat(starts, counts)
    chosen = np.concatenate((cases, rivals[order[within < 16]]))
    sizes = np.minimum(counts, 16)
    weight = np.concatenate((np.ones(len(cases)), 1.0 / np.repeat(sizes, sizes)))
    return (
        measurements.matrix(left[chosen], right[chosen]),
        positive[chosen],
        weight.astype(np.float32),
    )


def train(
    prepared: Path,
    selection: Path,
    output: Path,
    *,
    seed: int = 429871,
    cohort_size: int = 1400,
    rounds: int = 2,
    signatures: Path | None = None,
    extended: bool = False,
    as_of: date | None = None,
    include_mixed_categories: bool = False,
    exclude: list[Path] | None = None,
):
    codes = sorted(pl.read_parquet(selection, columns=["icao"])["icao"].drop_nulls())
    if not codes or len(set(codes)) != len(codes):
        raise ValueError(
            "Choose a nonempty set of distinct ordinary training addresses"
        )
    if cohort_size < 1 or rounds < 1:
        raise ValueError("Cohort size and round count must be positive")
    requested = len(codes)
    selection_sha256 = selection_digest(codes)
    excluded = frozenset(
        canonical_icao(code)
        for path in exclude or ()
        for code in pl.read_parquet(path, columns=["icao"])["icao"]
    )
    codes = [i for i in codes if canonical_icao(i) not in excluded]
    if not codes:
        raise ValueError("Exclusions removed every training aircraft")
    if as_of:
        # A fixed selection can include aircraft observed only later.
        # Exclude them before assigning cohorts or making random masks.
        available = (
            _ordinary(prepared_parts(prepared), as_of)
            .filter(pl.col("icao").is_in(codes))
            .group_by("icao")
            .len()
            .filter(pl.col("len") >= 2)
            .collect(engine="streaming")
        )
        codes = sorted(available["icao"])
        if not codes:
            raise ValueError("No training address has two flights by the cutoff")
    holdout = {}
    if excluded:
        holdout = {
            "excluded_addresses": len(excluded),
            "exclusion_sha256": selection_digest(sorted(excluded)),
            "training_sha256": selection_digest(codes),
        }
    samples, stats, signals = [], [], []
    extended = extended or signatures is not None
    for epoch in range(rounds):
        order = codes.copy()
        first = seed + 100_000 * epoch
        Random(first).shuffle(order)
        for k, start in enumerate(range(0, len(order), cohort_size)):
            group = order[start : start + cohort_size]
            masked, labels, records = examples(
                prepared,
                group,
                first + k,
                trips=bool(epoch % 2),
                extended=extended,
                as_of=as_of,
                include_mixed_categories=include_mixed_categories,
                excluded=excluded,
            )
            x, y = history_examples(records, labels)
            if signatures:
                table = read_signatures(
                    signatures, as_of=as_of, masked=masked, labels=labels
                )
                if excluded:
                    table = table.filter(~pl.col("icao").is_in(sorted(excluded)))
                signals.append(
                    signature_examples(records, y, Measurements(table), first + k)
                )
                del table
            del masked, labels, records
            stats.append(
                {
                    "round": epoch,
                    "cohort": k,
                    "cases": len(group),
                    "pairs": len(y),
                    "positive": int(y.sum()),
                    "measured": len(signals[-1][1]) if signatures else 0,
                }
            )
            print(json.dumps(stats[-1]), flush=True)
            if len(y):
                samples.append((x, y))
    if not samples:
        raise ValueError("No usable masked training pairs")
    model = HistoryModel.fit(*(np.concatenate(part) for part in zip(*samples)))
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    model.save(output)
    if signatures:
        signal = SignatureModel.fit(*(np.concatenate(part) for part in zip(*signals)))
        signal.save_model(str(output.with_suffix(".signatures.txt")))
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(
            {
                "aircraft": len(codes),
                "selection_size": requested,
                "selection_sha256": selection_sha256,
                **holdout,
                "model_sha256": model_digests(output, signatures),
                "as_of": str(as_of) if as_of else None,
                "cohort_size": cohort_size,
                "seed": seed,
                "rounds": rounds,
                "extended": extended,
                "include_mixed_categories": include_mixed_categories,
                "signatures": str(signatures) if signatures else None,
                "cohorts": stats,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument(
        "--selection",
        type=Path,
        required=True,
        help="Parquet with one icao per training aircraft. Exclude validation aircraft.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="LightGBM model file"
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        nargs="+",
        help="Parquet selections with an icao column to omit from both sides "
        "of all training pairs, including competing histories.",
    )
    parser.add_argument("--seed", type=int, default=429871)
    parser.add_argument("--cohort-size", type=int, default=1400)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--include-mixed-categories",
        action="store_true",
        help="Reproduce the bundled full fit, including masks with multiple "
        "recurring aircraft categories. Does not change inference.",
    )
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        help="Include flights landed and measurements available by this UTC date. "
        "Omit training addresses with fewer than two flights at that date.",
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Include route alternatives and additional history features",
    )
    parser.add_argument(
        "--signatures",
        type=Path,
        help="Also fit an independent measurement comparison. Enables --extended.",
    )
    train(**vars(parser.parse_args()))
