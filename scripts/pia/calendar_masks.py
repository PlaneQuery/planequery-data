"""Match contiguous blocks of ordinary flights to observed PIA calendars.

Only the category and UTC departure days determine the match. No airport,
registration, outcome, position or earlier prediction enters the distance.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.local import CATALOGUE, prepared_parts
from pia.registration_days import transmitted_registrations

CATEGORIES = ("A1", "A2", "A3", "A7")
FIELDS = ("icao", "total", "offset", "length", "position")


def _calendar(flights):
    return flights.select(
        "icao", "category", pl.col("takeoff_time").dt.date().cast(pl.Int32).alias("day")
    ).sort("icao", "day")


def _summaries(rows):
    return (
        rows.group_by("icao")
        .agg(
            pl.col("category").mode().sort().first(),
            pl.len().alias("length"),
            pl.col("day").min().alias("first"),
            pl.col("day").max().alias("last"),
            pl.col("day").n_unique().alias("active"),
        )
        .sort("icao")
    )


def _position(first, last, window):
    # An alias active near a study boundary may have only one visible
    # switch. Choose the closer end for a history crossing both margins.
    left, right = first - window[0], window[1] - last
    if min(left, right) >= 30:
        return "middle"
    return "prefix" if left < right else "suffix"


def _blocks(counts, length, position):
    """Return eligible sources, number of windows per source and start rows."""
    ends = counts.cumsum()
    eligible = counts > length + (position == "middle")
    starts = (ends - counts)[eligible]
    if position == "middle":
        sizes = counts[eligible] - length - 1
        # Enumerate the internal starts in each ragged array, excluding
        # the first and last possible positions.
        before = sizes.cumsum() - sizes
        offsets = np.repeat(starts + 1 - before, sizes) + np.arange(sizes.sum())
    else:
        sizes = np.ones(len(starts), dtype=int)
        offsets = starts if position == "prefix" else ends[eligible] - length
    return eligible, sizes, offsets


def _select(sources, templates, window, repeats, rng):
    """Allocate distinct aircraft jointly, minimizing total calendar distance."""
    groups = sources.group_by("icao", maintain_order=True).len()
    counts = groups["len"].to_numpy().astype(int)
    base = counts.cumsum() - counts
    day = sources["day"].to_numpy().astype(int)
    # Only differences within a single aircraft are used.
    changes = np.cumsum(np.diff(day, prepend=-1) != 0)
    cost = np.full((len(templates), len(groups)), np.inf)
    start = np.zeros(cost.shape, dtype=int)
    positions = []
    for i, row in enumerate(templates.iter_rows(named=True)):
        first, last, length = row["first"], row["last"], row["length"]
        position = _position(first, last, window)
        positions.append(position)
        eligible, sizes, left = _blocks(counts, length, position)
        if not len(left):
            raise ValueError("No eligible aircraft for a requested block")
        right = left + length - 1
        span = day[right] - day[left]
        active = changes[right] - changes[left] + 1
        # Penalize relative differences in span and active days. Moving an
        # endpoint by one year costs one unit. Break ties by earliest start.
        distance = (
            np.abs(np.log1p(span) - np.log1p(last - first))
            + np.abs(np.log(active) - np.log(row["active"]))
            + (np.abs(day[left] - first) + np.abs(day[right] - last)) / 365
        )
        offsets = sizes.cumsum() - sizes
        best = np.minimum.reduceat(distance, offsets)
        cost[i, eligible] = best
        start[i, eligible] = np.minimum.reduceat(
            np.where(distance == np.repeat(best, sizes), left, len(day)), offsets
        )
    if len(groups) < len(templates) * repeats:
        raise ValueError("Too few distinct aircraft for the requested calendars")
    _, selected = linear_sum_assignment(np.repeat(cost, repeats, axis=0))
    for i, group in enumerate(selected.reshape(-1, repeats)):
        template = templates.row(i, named=True)
        length = template["length"]
        for fold, j in enumerate(rng.sample(group.tolist(), repeats)):
            a = int(start[i, j])
            b = a + length - 1
            yield {
                "fold": fold,
                "icao": groups["icao"][j],
                "total": int(counts[j]),
                "offset": a - int(base[j]),
                "length": length,
                "position": positions[i],
                "category": template["category"],
                **(
                    {"broadcast_days": template["broadcast_days"]}
                    if "broadcast_days" in template
                    else {}
                ),
                "start_error_days": abs(int(day[a]) - template["first"]),
                "end_error_days": abs(int(day[b]) - template["last"]),
                "active_error_days": abs(
                    int(changes[b] - changes[a]) + 1 - template["active"]
                ),
            }


def select_blocks(
    flights, observed, repeats, seed, *, broadcast_days=None, categories=CATEGORIES
):
    if repeats < 1:
        raise ValueError("Expected at least one set of controls")
    requested = set(categories)
    if not requested or not requested.issubset(CATEGORIES):
        raise ValueError("Expected a selection of supported aircraft categories")
    ordinary = _calendar(flights)
    templates = _summaries(_calendar(observed))
    if broadcast_days is not None:
        # Counts travel with the calendar, never with a particular answer.
        # They play no part in window choice or the assignment cost.
        templates = templates.with_columns(
            broadcast_days=pl.Series(
                [broadcast_days.get(i, 0) for i in templates["icao"]]
            )
        )
    # Keep the observation window fixed even when only one category is tested.
    window = templates["first"].min(), templates["last"].max()
    groups = _summaries(ordinary)
    rng = random.Random(seed)
    rows = []
    for category in CATEGORIES:
        if category not in requested:
            continue
        target = templates.filter(pl.col("category") == category)
        if target.is_empty():
            continue
        eligible = groups.filter(pl.col("category") == category)["icao"]
        pool = ordinary.filter(pl.col("icao").is_in(eligible.implode()))
        rows.extend(_select(pool, target, window, repeats, rng))
    if not rows:
        raise ValueError("No observed PIA calendars in the selected categories")
    return pl.DataFrame(rows).sort("fold", "icao")


def move_blocks(flights, blocks, *, skip_neighbors=False, skip_one=False):
    """Apply the time windows. The benchmark still needs to strip identifiers."""
    if skip_neighbors and skip_one:
        raise ValueError("Choose either one neighbor or both neighbors")
    data = flights.sort("icao", "takeoff_time", "landing_time", maintain_order=True)
    masks, labels = [], []
    rules = blocks.select(*FIELDS).sort("icao")
    if (
        rules.is_empty()
        or rules.null_count().sum_horizontal().item()
        or rules["icao"].n_unique() != len(rules)
        or any(not rules.schema[k].is_integer() for k in ("total", "offset", "length"))
    ):
        raise ValueError("Expected one complete block per aircraft")
    groups = data.partition_by("icao", maintain_order=True)
    if len(groups) != len(rules):
        raise ValueError("Expected all and only the selected histories")
    for i, (hist, rule) in enumerate(zip(groups, rules.iter_rows(), strict=True)):
        real, total, offset, length, position = rule
        end = offset + length
        expected = "prefix" if offset == 0 else "suffix" if end == total else "middle"
        if (
            hist["icao"][0] != real
            or len(hist) != total
            or not 0 < length < total
            or offset < 0
            or end > total
            or expected != position
        ):
            raise ValueError("Invalid calendar block or changed source history")
        alias = f"masked{i}"
        labels.append((alias, real, position))
        drop = {k for k in (offset - 1, end) if 0 <= k < total}
        if skip_one and len(drop) == 2:
            # Alternate sides in sorted aircraft order without looking at
            # which side would leave the stronger connection.
            drop = {end if i % 2 else offset - 1}
        # Keep at least one ordinary flight. Missing entire source histories
        # is a separate test and uses a different denominator.
        if not (skip_neighbors or skip_one) or total - length <= len(drop):
            drop.clear()
        masks.append(
            hist.with_columns(
                pl.Series("pia", [offset <= k < end for k in range(total)])
            )
            .filter(pl.Series([k not in drop for k in range(total)]))
            .with_columns(
                icao=pl.when("pia").then(pl.lit(alias)).otherwise(pl.col("icao"))
            )
        )
    return pl.concat(masks), pl.DataFrame(
        labels, schema=["pia_icao", "real", "mode"], orient="row"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--pool", type=Path, nargs="+", required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES
    )
    parser.add_argument(
        "--callsigns",
        type=Path,
        help="Also record how many UTC days had a registration in flights or radio calls",
    )
    parser.add_argument("--seed", type=int, default=694173)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def ids(paths):
        return {i for f in paths for i in pl.read_parquet(f, columns=["icao"])["icao"]}

    candidates = sorted(ids(args.pool) - ids(args.exclude))
    flights = pl.scan_parquet(prepared_parts(args.prepared), hive_partitioning=False)
    ordinary = (
        flights.filter(pl.col("icao").is_in(candidates))
        .select("icao", "category", "takeoff_time")
        .collect()
    )
    catalogue = set(pl.read_csv(CATALOGUE)["icao"])
    pia = pl.read_parquet(args.prepared / "pia.parquet")
    observed = pia.filter(pl.col("icao").is_in(catalogue))
    limits = None
    if args.callsigns:
        days = transmitted_registrations(
            pia,
            pl.read_parquet(args.callsigns),
            catalogue,
            catalogue | set(pia["icao"]),
        )
        limits = {i: len(set().union(*values.values())) for i, values in days.items()}
    chosen = select_blocks(
        ordinary,
        observed,
        args.repeats,
        args.seed,
        broadcast_days=limits,
        categories=args.categories,
    )
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for (fold,), blocks in chosen.group_by("fold"):
        blocks.write_parquet(args.output / f"calendar_{fold:02}.parquet")
    report = {
        "observed": observed["icao"].n_unique(),
        "templates": len(chosen) // args.repeats,
        "aircraft": len(chosen),
        "eligible_pool": ordinary["icao"].n_unique(),
        "seed": args.seed,
        "repeats": args.repeats,
        "categories": sorted(set(args.categories)),
        "positions": dict(chosen.group_by("position").len().rows()),
        "median_absolute_errors_days": {
            k: chosen[f"{k}_error_days"].median() for k in ("start", "end", "active")
        },
    }
    if limits is not None:
        report["templates_with_broadcasts"] = (
            chosen["broadcast_days"] > 0
        ).sum() // args.repeats
    summary = json.dumps(report, indent=2, sort_keys=True)
    (args.output / "selection.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
