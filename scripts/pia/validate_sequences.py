"""Test the sequence stage on unrelated aircraft sharing a base and category.

Supply both candidate aircraft, with no registration, callsign, prior match
or equipment profile. Also repeat each trial with one aircraft absent. This
tests the sequence stage in isolation, including how often it substitutes
an unrelated aircraft for an unavailable one.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from itertools import groupby, pairwise
from pathlib import Path
from random import Random

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.history import History, histories, prepare_history
from pia.local import prepared_parts
from pia.sequences import sequence_matches
from pia.solver import Policy

DAY = 86_400_000
MODES = ("both", "single", "dense", "lost")


def choose_pairs(
    flights,
    seed: int,
    limit: int,
    *,
    leg_range=(90, 780),
    categories=("A1", "A2", "A3", "A7"),
    min_span_days=540,
):
    # Compute the cheap reductions first. A mode over every field in
    # the flight archive would retain millions of ineligible flights.
    eligible = (
        flights.group_by("icao")
        .agg(
            pl.len(),
            (pl.col("landing_time").max() - pl.col("takeoff_time").min())
            .dt.total_days()
            .alias("span"),
        )
        .filter(pl.col("len").is_between(*leg_range), pl.col("span") >= min_span_days)
        .select("icao")
        .collect(engine="streaming")
    )
    summary = (
        flights.filter(pl.col("icao").is_in(eligible["icao"].implode()))
        .group_by("icao")
        .agg(
            pl.col("takeoff_airport_ident")
            .drop_nulls()
            .mode()
            .sort()
            .first()
            .alias("base"),
            pl.col("category").mode().sort().first(),
        )
        .filter(
            pl.col("base").is_not_null(),
            pl.col("category").is_in(categories),
        )
        .sort("icao")
        .collect(engine="streaming")
    )
    groups = defaultdict(list)
    for address, base, category in summary.select("icao", "base", "category").rows():
        groups[base, category].append(address)
    rng = Random(seed)
    pairs = []
    for pool in groups.values():
        rng.shuffle(pool)
        pairs.extend(zip(pool[::2], pool[1::2]))
    rng.shuffle(pairs)
    return pairs[:limit]


def rotation_pattern(ordinary, aliases, assignments):
    """Take only the order and repetition of addresses from the largest group."""
    if "in_catalogue" in assignments:
        assignments = assignments.filter("in_catalogue")
    if "scope_start" in assignments:
        assignments = assignments.filter(
            pl.all_horizontal(pl.col("scope_start", "scope_end").is_null())
        )
    if assignments.is_empty() or assignments["pia_icao"].n_unique() != len(assignments):
        raise ValueError("Expected one unscoped assignment per alias")
    code, count = (
        assignments.group_by("predicted_icao")
        .len()
        .sort(["len", "predicted_icao"], descending=[True, False])
        .row(0)
    )
    if not code or count < 2:
        raise ValueError("Need at least two aliases of the same aircraft")
    names = assignments.filter(pl.col("predicted_icao") == code)["pia_icao"].sort()
    labels = {i: k for k, i in enumerate([code, *names])}
    selected = pl.concat(
        [
            ordinary.filter(pl.col("icao") == code).collect(engine="streaming"),
            aliases.filter(pl.col("icao").is_in(names.implode())),
        ],
        how="diagonal_relaxed",
    )
    groups = list(histories(prepare_history(selected)))
    if len(groups) != count + 1:
        raise ValueError("Missing flights for the selected rotation")
    flights = sorted((f for h in groups for f in h.flights), key=lambda f: f.start)
    if any(a.end > b.start for a, b in pairwise(flights)):
        raise ValueError("The reference rotation contains overlapping flights")
    return tuple(labels[f.icao] for f in flights)


def resize_pattern(pattern, length):
    """Keep each alias run intact. Resize intervening ordinary runs proportionally."""
    runs = [(i, len(list(group))) for i, group in groupby(pattern)]
    ordinary = [n for i, n in runs if not i]
    remaining = length - (len(pattern) - sum(ordinary)) - len(ordinary)
    if not ordinary or remaining < 0:
        return []
    # Reserve one flight per ordinary run. Spread the remainder evenly
    # if every ordinary run in the original schedule was a singleton.
    extra = sum(ordinary) - len(ordinary)
    used = allocated = 0
    result = []
    for i, size in runs:
        if not i:
            used += size - 1 if extra else 1
            end = round(remaining * used / (extra or len(ordinary)))
            size = 1 + end - allocated
            allocated = end
        result.extend([i] * size)
    return result


def replay_pattern(h, pattern, number, rng, mode):
    slots = resize_pattern(pattern, len(h.flights))
    if not slots:
        return None, {}
    ordinary, hidden = [], defaultdict(list)
    for k, leg in zip(slots, h.flights, strict=True):
        if mode == "lost" and rng.random() < 0.10:
            continue
        if k:
            alias = f"masked-{number}-{k}"
            hidden[alias].append(leg._replace(icao=alias, ladd=False, callsign=""))
        else:
            ordinary.append(leg)
    return (
        History(ordinary) if ordinary else None,
        {i: History(legs) for i, legs in hidden.items()},
    )


def rotate(h, start, end, number, rng, mode):
    """Change addresses in bursts. Reuse earlier aliases on some later trips."""
    ordinary, hidden = [], defaultdict(list)
    dense = mode == "dense"
    left = 0
    issued = []
    last = None
    alias = None
    for leg in h.flights:
        if not start <= leg.start < end:
            ordinary.append(leg)
            continue
        if left <= 0 or last is None or leg.start - last > 9 * DAY:
            if rng.random() < (0.12 if dense else 0.20):
                alias = None
            elif len(issued) > 1 and rng.random() < (0.35 if dense else 0.25):
                alias = rng.choice(issued)
            else:
                alias = f"masked-{number}-{len(issued)}"
                issued.append(alias)
            left = rng.randint(1, 4 if dense else 7)
        if rng.random() >= (0.10 if mode == "lost" else 0.02):
            if alias is None:
                ordinary.append(leg)
            else:
                hidden[alias].append(leg._replace(icao=alias, ladd=False))
        left -= 1
        last = leg.end
    return (
        History(ordinary) if ordinary else None,
        {i: History(legs) for i, legs in hidden.items()},
    )


def trial(pair, first, mode, seed, *, pattern=None):
    rng = Random(seed)
    start = first + DAY * rng.randint(55, 360)
    end = start + DAY * rng.randint(320, 530)
    roots, aliases, truth = {}, {}, {}
    for j, h in enumerate(pair):
        if not h.valid:
            return None
        if mode == "single" and j:
            roots[h.icao] = h
            continue
        if pattern:
            ordinary, hidden = replay_pattern(h, pattern, j, rng, mode)
        else:
            ordinary, hidden = rotate(h, start, end, j, rng, mode)
        if not ordinary or not hidden:
            return None
        roots[h.icao] = ordinary
        aliases.update(hidden)
        truth.update(dict.fromkeys(hidden, h.icao))

    def infer(anchors):
        result = sequence_matches(
            anchors,
            aliases,
            {},
            {},
            {},
            {},
            profile_weight=0,
            minimum_margin=Policy().minimum_sequence_margin,
        )
        return {i: r.evidence.real for i, r in result.items()}

    assignments = infer(roots)
    wrong = sum(truth[i] != r for i, r in assignments.items())
    absent = pair[0].icao
    orphaned = {i for i, r in truth.items() if r == absent}
    replacements = (
        orphaned & infer({r: h for r, h in roots.items() if r != absent}).keys()
    )
    return Counter(
        pairs=1,
        aliases=len(truth),
        assigned=len(assignments),
        correct=len(assignments) - wrong,
        wrong=wrong,
        pairs_assigned=int(bool(assignments)),
        pairs_with_error=int(bool(wrong)),
        absent_aliases=len(orphaned),
        wrong_if_absent=len(replacements),
        pairs_with_substitution=int(bool(replacements)),
    )


def _batches(pairs, rows, *, max_legs=1_000_000):
    """Limit the number of Python Leg objects while keeping trials intact."""
    counts = dict(rows.group_by("icao").len().iter_rows())
    start = size = 0
    for k, (a, b) in enumerate(pairs):
        length = counts[a] + counts[b]
        if k > start and (size + length > max_legs or k - start == 500):
            yield start, pairs[start:k]
            start, size = k, 0
        size += length
    if start < len(pairs):
        yield start, pairs[start:]


def validate(
    prepared,
    selection,
    seed,
    limit,
    skip=0,
    *,
    schedule_from=None,
    exclude=(),
    leg_range=None,
    min_span_days=540,
    categories=("A1", "A2", "A3", "A7"),
):
    flights = pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
    pattern = None
    excluded = {
        i for path in exclude for i in pl.read_parquet(path, columns=["icao"])["icao"]
    }
    if schedule_from:
        assignments = pl.read_csv(schedule_from)
        pattern = rotation_pattern(
            flights, pl.read_parquet(prepared / "pia.parquet"), assignments
        )
        excluded.update(assignments["predicted_icao"].drop_nulls())
    if excluded:
        flights = flights.filter(~pl.col("icao").is_in(sorted(excluded)))
    if selection:
        codes = sorted(set(pl.read_parquet(selection, columns=["icao"])["icao"]))
        flights = flights.filter(pl.col("icao").is_in(codes))
    flights = flights.with_columns(pl.lit("").alias("callsign"))
    if leg_range is None:
        leg_range = (
            (2 * len(pattern) // 3, 3 * len(pattern) // 2) if pattern else (90, 780)
        )
    pairs = choose_pairs(
        flights,
        seed,
        skip + limit,
        leg_range=leg_range,
        min_span_days=min_span_days,
        categories=categories,
    )[skip:]
    if not pairs:
        raise ValueError("No eligible shared-base pairs")
    needed = [i for pair in pairs for i in pair]
    rows = flights.filter(pl.col("icao").is_in(needed)).collect(engine="streaming")
    day = date.fromisoformat(
        json.loads((prepared / "manifest.json").read_text())["first"]
    )
    start = (day - date(1970, 1, 1)).days * DAY
    total = Counter()
    by_mode = defaultdict(Counter)
    by_category = defaultdict(Counter)
    modes = ("both", "single", "lost") if pattern else MODES
    # Keep the selected flights in columnar format. Only build Python
    # histories for the current pairs, retaining the original trial numbers.
    for offset, group in _batches(pairs, rows):
        subset = rows.filter(pl.col("icao").is_in([i for pair in group for i in pair]))
        lookup = {h.icao: h for h in histories(prepare_history(subset))}
        for k, (a, b) in enumerate(group, start=skip + offset):
            mode = modes[k % len(modes)]
            counts = trial(
                (lookup[a], lookup[b]), start, mode, seed + 19271 * k, pattern=pattern
            )
            if counts is not None:
                total.update(counts)
                by_mode[mode].update(counts)
                by_category[lookup[a].category or "unknown"].update(counts)
            if (k + 1 - skip) % 100 == 0:
                print(f"Tested {k + 1 - skip}/{len(pairs)} pairs", flush=True)
        del lookup
    return {
        "seed": seed,
        "selection_size": len(codes) if selection else None,
        "offset": skip,
        "sampled_pairs": len(pairs),
        "flight_count_range": list(leg_range),
        "minimum_span_days": min_span_days,
        "categories": list(categories),
        "skipped_pairs": len(pairs) - total["pairs"],
        "overall": total,
        "by_mode": by_mode,
        "by_category": by_category,
        "excluded": len(excluded),
        "pattern": {
            "total_flights": len(pattern),
            "hidden_flights": len(pattern) - pattern.count(0),
            "aliases": len(set(pattern) - {0}),
            "changes": sum(a != b for a, b in pairwise(pattern)),
        }
        if pattern
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument(
        "--selection", type=Path, help="Restrict to a Parquet file with an icao column"
    )
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument(
        "--leg-range",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="Inclusive number of flight rows before merging fragments",
    )
    parser.add_argument("--min-span-days", type=int, default=540)
    parser.add_argument("--categories", nargs="+", default=["A1", "A2", "A3", "A7"])
    parser.add_argument(
        "--schedule-from",
        type=Path,
        help="Copy the largest rotation in conservative.csv onto other aircraft",
    )
    parser.add_argument("--exclude", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--skip", type=int, default=0, help="Skip earlier pairs with the same seed"
    )
    parser.add_argument("--seed", type=int, default=773953)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit <= 0 or args.skip < 0:
        parser.error("limit must be positive and skip must be nonnegative")
    if args.min_span_days < 0 or (
        args.leg_range and not 0 < args.leg_range[0] <= args.leg_range[1]
    ):
        parser.error("use a nonnegative span and an increasing positive flight range")
    result = validate(
        args.prepared,
        args.selection,
        args.seed,
        args.limit,
        args.skip,
        schedule_from=args.schedule_from,
        exclude=args.exclude,
        leg_range=args.leg_range,
        min_span_days=args.min_span_days,
        categories=args.categories,
    )
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["overall"], sort_keys=True))


if __name__ == "__main__":
    main()
