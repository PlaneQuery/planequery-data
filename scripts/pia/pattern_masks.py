"""Move observed address sequences onto unrelated, known aircraft histories.

The assignments supply only the shape of the test. Both the observations
and the answer for a masked aircraft come from the new source. Every alias
in a selected timeline participates, including peers outside the catalogue.
"""

import argparse
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from random import Random

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.local import prepared_parts
from scripts.pia.validate_sequences import resize_pattern

GROUPS = ("single", "repeated", "other")
TIMES = ["icao", "takeoff_time", "landing_time"]


def activity(parts: list[Path]) -> pl.DataFrame:
    """Each prepared partition contains complete ordinary histories."""
    return pl.concat(
        [
            pl.scan_parquet(part, hive_partitioning=False)
            .group_by("icao")
            .agg(
                pl.len(),
                pl.col("ladd").any(),
                pl.col("category").mode().sort().first().alias("cat"),
                (pl.col("landing_time").max() - pl.col("takeoff_time").min())
                .dt.total_days()
                .alias("days"),
            )
            .collect()
            for part in parts
        ]
    ).sort("icao")


def patterns(
    flights: pl.LazyFrame,
    aliases: pl.DataFrame,
    assignments: pl.DataFrame,
    diagnostics: pl.DataFrame,
) -> pl.DataFrame:
    """Use the order of all flights on timelines containing a history match."""
    accepted = assignments.filter("timeline_compatible")
    if accepted["pia_icao"].n_unique() != len(accepted):
        raise ValueError("Expected one timeline per alias")
    focus = diagnostics.join(
        accepted, on=["pia_icao", "predicted_icao"], how="semi"
    ).filter(
        "in_catalogue",
        pl.col("reason").is_in(["history", "model_history"]),
        pl.col("shared_callsigns") == 0,
        pl.col("supporting_alias").is_null(),
        pl.col("registration_candidates") == 0,
    )
    targets = sorted(set(focus["predicted_icao"]))
    if not targets:
        raise ValueError("No unassisted history matches to replay")
    original = flights.filter(pl.col("icao").is_in(targets)).select(TIMES).collect()
    observations = pl.concat([original, aliases.select(TIMES)], how="vertical_relaxed")
    studied = set(focus["pia_icao"])
    templates = []
    for index, target in enumerate(targets):
        peers = accepted.filter(pl.col("predicted_icao") == target)["pia_icao"]
        labels = [target, *sorted(peers)]
        lookup = {code: j for j, code in enumerate(labels)}
        ordered = observations.filter(pl.col("icao").is_in(labels)).sort(
            "takeoff_time", "landing_time", "icao"
        )
        pattern = [lookup[i] for i in ordered["icao"]]
        runs = Counter(i for i, _ in groupby(pattern))
        if set(runs) != set(lookup.values()):
            raise ValueError("Missing flights in a reference timeline")
        groups = ["ordinary"]
        for label in labels[1:]:
            group = "single" if runs[lookup[label]] == 1 else "repeated"
            groups.append(group if label in studied else "other")
        hidden = len(pattern) - pattern.count(0)
        duration = ordered["landing_time"].max() - ordered["takeoff_time"].min()
        templates.append(
            {
                "icao": target,
                "template": index,
                "n": len(pattern),
                "required": hidden + runs[0],
                "span": duration.days,
                "pattern": pattern,
                "groups": groups,
            }
        )
    return pl.DataFrame(templates, infer_schema_length=None)


def select(
    population: pl.DataFrame,
    templates: pl.DataFrame,
    excluded: set[str],
    *,
    repeats: int,
    seed: int,
) -> pl.DataFrame:
    """Match size and duration within category and LADD status without replacement."""
    if repeats <= 0:
        raise ValueError("Expected a positive number of repeats")
    joined = templates.join(population.select("icao", "cat", "ladd"), on="icao")
    if len(joined) != len(templates):
        raise ValueError("Missing reference aircraft in the ordinary population")
    blocked = sorted(excluded | set(templates["icao"]))
    pool = population.filter(~pl.col("icao").is_in(blocked), pl.col("len") >= 2)
    rng = Random(seed)
    rows = []
    for (category, ladd), subset in joined.sort("template").group_by(
        "cat", "ladd", maintain_order=True
    ):
        candidates = pool.filter(
            pl.col("cat") == category, pl.col("ladd") == ladd
        ).sort("icao")
        counts = candidates["len"].to_numpy().astype(float)
        days = candidates["days"].to_numpy()
        costs = []
        for row in subset.iter_rows(named=True):
            n = row["n"]
            # Preserve each alias run and at least one ordinary flight
            # per intervening run. Limit the change in total flight count.
            legal = (
                (2 * counts <= 3 * n)
                & (3 * counts >= 2 * n)
                & (counts >= row["required"])
            )
            distance = np.abs(np.log(counts / n)) + 0.5 * np.abs(
                np.log((days + 1) / (row["span"] + 1))
            )
            costs.append(np.where(legal, distance, np.inf))
        matrix = np.repeat(costs, repeats, axis=0)
        if len(candidates) < len(matrix):
            raise ValueError("Not enough distinct source histories for these repeats")
        try:
            assigned, sources = linear_sum_assignment(matrix)
        except ValueError as error:
            raise ValueError("No complete allocation of eligible histories") from error
        matches = defaultdict(list)
        for i, j in zip(assigned, sources, strict=True):
            matches[i // repeats].append((int(j), matrix[i, j]))
        for index, choices in matches.items():
            ref = subset.row(int(index), named=True)
            rng.shuffle(choices)
            for repeat, (j, distance) in enumerate(choices):
                n = int(counts[j])
                rows.append(
                    {
                        "icao": candidates["icao"][j],
                        "template": ref["template"],
                        "repeat": repeat,
                        "category": category,
                        "ladd": ladd,
                        "span": ref["span"],
                        "days": int(days[j]),
                        "expected": ref["n"],
                        "size": n,
                        "delta": float(distance),
                        "pattern": resize_pattern(ref["pattern"], n),
                        "groups": ref["groups"],
                    }
                )
    return pl.DataFrame(rows, infer_schema_length=None).sort("icao")


def move_patterns(frame: pl.DataFrame, selection: pl.DataFrame):
    """Assign artificial names before stripping identifying fields in the caller."""
    keys = {row["icao"]: row for row in selection.iter_rows(named=True)}
    if not keys or len(keys) != len(selection):
        raise ValueError("Expected one schedule for each selected aircraft")
    marked, answers = [], []
    ordered = frame.sort("icao", "takeoff_time", "landing_time")
    for k, flights in enumerate(ordered.partition_by("icao")):
        code = flights["icao"][0]
        if code not in keys:
            raise ValueError("Unexpected source aircraft")
        row = keys[code]
        pattern, groups = row["pattern"], row["groups"]
        if (
            not groups
            or groups[0] != "ordinary"
            or len(groups) < 2
            or not set(groups[1:]) <= set(GROUPS)
            or not pattern
            or len(pattern) != len(flights)
            or set(pattern) != set(range(len(groups)))
        ):
            raise ValueError("Invalid schedule or changed source history")
        names = [code]
        for j, group in enumerate(groups[1:], start=1):
            alias = f"masked{k}-{j}"
            names.append(alias)
            answers.append((alias, code, group))
        marked.append(
            flights.with_columns(
                pl.Series("icao", [names[j] for j in pattern]),
                pl.Series("pia", [bool(j) for j in pattern]),
            )
        )
    if len(marked) != len(selection):
        raise ValueError("Missing source aircraft")
    return pl.concat(marked), pl.DataFrame(
        answers, schema=["pia_icao", "real", "mode"], orient="row"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--exclude", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=802197)
    args = parser.parse_args()
    if args.batches <= 0 or args.repeats <= 0 or args.repeats % args.batches:
        parser.error("Split a positive number of repeats into equal batches")
    assignments = pl.read_csv(args.results / "uncontested.csv")
    diagnostics = pl.read_csv(
        args.results / "diagnostics.csv", infer_schema_length=None
    )
    parts = prepared_parts(args.prepared)
    templates = patterns(
        pl.scan_parquet(parts, hive_partitioning=False),
        pl.read_parquet(args.prepared / "pia.parquet"),
        assignments,
        diagnostics,
    )
    excluded = set(assignments["predicted_icao"])
    for path in args.exclude:
        excluded.update(pl.read_parquet(path, columns=["icao"])["icao"])
    rows = select(
        activity(parts), templates, excluded, repeats=args.repeats, seed=args.seed
    )
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for i in range(args.batches):
        batch = rows.filter(pl.col("repeat") % args.batches == i)
        batch.write_parquet(args.output / f"run{i}.parquet")
    print(f"Matched {len(templates)} timelines to {len(rows)} source aircraft")


if __name__ == "__main__":
    main()
