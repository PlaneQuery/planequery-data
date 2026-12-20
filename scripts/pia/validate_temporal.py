"""Score predictions from date-bounded local replays against later observations.

Use the same alias partition in every replay. Neither a prior mapping nor a
derived filing match is a label. A single alias can be eligible at several
cutoffs, so the pooled estimate counts each exactly once.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.history import canonical_icao
from pia.local import CATALOGUE, prepared_parts
from pia.solver import registration_target
from scripts.pia.evaluate_local import agreement
from scripts.pia.masked_benchmark import selection_digest


def observations(flights, broadcasts, filings, catalogue):
    """Date each usable observation by when it becomes available to inference."""
    first_flight = {}
    first_seen = {}
    targets = defaultdict(set)
    direct = set()
    excluded = catalogue | set(flights["icao"])

    def add(alias, value, day, filed=False):
        alias = canonical_icao(alias)
        if alias not in catalogue:
            return
        real = registration_target(value, excluded)
        if real:
            targets[alias].add(real)
            first_seen[alias] = min(day, first_seen.get(alias, day))
            if filed:
                direct.add(alias)

    for alias, call, day in flights.select(
        "icao", "callsign", pl.col("landing_time").dt.date()
    ).iter_rows():
        if alias in catalogue:
            first_flight[alias] = min(day, first_flight.get(alias, day))
            if call:
                add(alias, call, day)
    for rows, field in ((broadcasts, "callsign"), (filings, "registration")):
        if "via_route" in rows:
            rows = rows.filter(~pl.col("via_route").fill_null(False))
        for alias, value, day in (
            rows.select("pia_icao", field, pl.col("day").cast(pl.Date))
            .drop_nulls()
            .iter_rows()
        ):
            add(alias, value, day, field == "registration")
    return first_flight, first_seen, targets, direct


def follow_up(replays, observed, flights: pl.LazyFrame) -> dict:
    """Check early claims even for aliases that never reveal a registration.

    Compare only new takeoffs on both addresses. An overlap can reflect
    later reassignment or a bad flight interval. Silence cannot confirm an
    aircraft identity. This check does not add labels to the precision test.
    """
    first_flight, first_seen, _, _ = observed
    earliest = {}
    reassigned = set()
    for day, claims in sorted(replays.items()):
        for i, j in claims.items():
            if i not in first_flight or first_flight[i] > day:
                continue
            if i in first_seen and first_seen[i] <= day:
                continue
            if earliest.setdefault(i, (day, j))[1] != j:
                reassigned.add(i)

    wanted = set(earliest) | {j for _, j in earliest.values()}
    ordered = (
        flights.select("icao", "takeoff_time", "landing_time")
        .filter(
            pl.col("icao").is_in(sorted(wanted)),
            pl.col("landing_time") > pl.col("takeoff_time"),
        )
        .sort("takeoff_time")
        .collect(engine="streaming")
    )
    by_address = defaultdict(list)
    for i, a, b in ordered.iter_rows():
        by_address[i].append((a, b))

    def longest_overlap(a, b):
        # Both inputs are ordered by takeoff. Advancing the flight that
        # ends first also handles duplicates nested in longer records.
        u = v = 0
        longest = 0.0
        while u < len(a) and v < len(b):
            start, end = a[u]
            other_start, other_end = b[v]
            span = min(end, other_end) - max(start, other_start)
            longest = max(longest, span.total_seconds())
            if end < other_end:
                u += 1
            else:
                v += 1
        return longest

    outcomes = Counter()
    for i, (cutoff, j) in earliest.items():
        alias, ordinary = (
            [(a, b) for a, b in by_address[code] if a.date() > cutoff]
            for code in (i, j)
        )
        overlap = longest_overlap(alias, ordinary)
        outcomes.update(
            later_alias_flights=int(bool(alias)),
            later_ordinary_flights=int(bool(ordinary)),
            later_flights_on_both=int(bool(alias and ordinary)),
            later_overlap=int(overlap > 0),
            later_overlap_at_least_30min=int(overlap >= 1800),
        )
    return {
        "first_predictions_without_registration": len(earliest),
        "changed_while_unlabelled": len(reassigned),
        "never_observed_registration": len(earliest.keys() - first_seen.keys()),
        **outcomes,
    }


def _later_coverage(replays, day, flown):
    """Hold the earlier population fixed as more months of flights arrive.

    Report withdrawals and changes separately. A stable answer can still
    be wrong, so these comparisons do not count toward label agreement.
    """
    initial = replays[day]
    before = flown & initial.keys()
    changes = {}
    for cutoff, predictions in sorted(replays.items()):
        if cutoff <= day:
            continue
        after = flown & predictions.keys()
        changes[str(cutoff)] = {
            "assigned": len(after),
            "added": len(after - before),
            "withdrawn": len(before - after),
            "reassigned": sum(initial[i] != predictions[i] for i in before & after),
        }
    return changes


def score(replays, observed, training=frozenset(), *, fitted_through=None):
    first_flight, first_seen, targets, direct = observed
    first, latest, labels = {}, {}, {}
    first_eligible, first_accepted = {}, {}
    ambiguous = set()
    windows = {}
    changed = set()
    starts = Counter()
    for day, predictions in sorted(replays.items()):
        flown = {alias for alias, start in first_flight.items() if start <= day}
        later = {
            alias for alias in flown if alias in first_seen and day < first_seen[alias]
        }
        multiple = {alias for alias in later if len(targets[alias]) > 1}
        eligible = {alias: next(iter(targets[alias])) for alias in later - multiple}
        if any(
            alias in eligible and alias == real for alias, real in predictions.items()
        ):
            raise ValueError("Self assignment in historical predictions")
        ambiguous.update(multiple)
        labels.update(eligible)
        for alias in eligible:
            first_eligible.setdefault(alias, day)
        windows[str(day)] = {
            "with_flights": len(flown),
            "predictions_with_flights": len(predictions.keys() & flown),
            "later_on_same_cohort": _later_coverage(replays, day, flown),
            "first_registration_later": agreement(predictions, eligible),
            "direct_registration_later": agreement(
                predictions, {a: r for a, r in eligible.items() if a in direct}
            ),
            "later_registration_conflict_skipped": len(multiple),
        }
        for alias in eligible.keys() & predictions.keys():
            real = predictions[alias]
            if alias not in first:
                starts[str(day)] += 1
                first[alias] = real
                first_accepted[alias] = day
            if first[alias] != real:
                changed.add(alias)
            latest[alias] = real
    pooled = {
        "first": agreement(first, labels),
        "latest": agreement(latest, labels),
        "first_with_direct": agreement(
            first, {a: r for a, r in labels.items() if a in direct}
        ),
        "changed_while_unlabelled": len(changed),
        "excluded_ambiguous": len(ambiguous),
        "first_accepted_by_cutoff": dict(starts),
    }
    # Keep late decisions in the denominator when an earlier replay was
    # possible. A decision one day before the first registration cannot
    # count as a success for a month of advance notice.
    pooled["minimum_lead_days"] = {
        str(days): agreement(
            {
                i: first[i]
                for i, day in first_accepted.items()
                if (first_seen[i] - day).days >= days
            },
            {
                i: labels[i]
                for i, day in first_eligible.items()
                if (first_seen[i] - day).days >= days
            },
        )
        for days in (7, 30, 90)
    }
    if training:
        pooled["first_outside_training"] = agreement(
            first, {a: r for a, r in labels.items() if r not in training}
        )
    training_note = (
        f"Fixed model trained on masked ordinary flights through {fitted_through}. "
        "Catalogue and training cohort were selected retrospectively."
        if fitted_through
        else "Model weights may use later masked ordinary flights."
    )
    return {
        "fitted_through": str(fitted_through) if fitted_through else None,
        "design": (
            "Retrospective tests conditional on a later unique registration. "
            "Require a flight at the cutoff and no earlier registration in flight "
            "callsigns, broadcast callsigns or direct filings. Omit conflicting "
            "labels. Each address counts once at its earliest accepted prediction. "
            + training_note
        ),
        "windows": windows,
        "pooled": pooled,
    }


SELECTIONS = (
    "accepted",
    "conservative",
    "identities",
    "uncontested",
    "uncontested_timelines",
)


def predictions(runs, *, metadata=None, training=frozenset(), selection="accepted"):
    """When requested, verify the fitted models predate every prediction."""
    timelines = selection == "uncontested_timelines"
    source = "uncontested" if timelines else selection
    if selection not in SELECTIONS:
        raise ValueError("Choose an assignment list, excluding rejected candidates")
    if metadata is not None:
        if (
            not metadata.get("as_of")
            or not metadata.get("model_sha256")
            or not training
            or metadata.get("selection_sha256") != selection_digest(training)
        ):
            raise ValueError("Expected a dated fit and its original training selection")
        fitted = date.fromisoformat(metadata["as_of"])
    replays = {}
    for path in runs:
        metrics = json.loads((path / "metrics.json").read_text())
        if (
            not metrics.get("as_of")
            or metrics.get("known_mappings_supplied") != 0
            or metrics["plan_input"]
            or metrics.get("filing_links")
        ):
            raise ValueError(
                f"Expected a date-bounded unseeded run without filings in {path}"
            )
        cutoff = date.fromisoformat(metrics["as_of"])
        if metadata is not None and (
            fitted > cutoff or metrics.get("model_sha256") != metadata["model_sha256"]
        ):
            raise ValueError(f"Later or different model used for {cutoff}")
        if cutoff in replays:
            raise ValueError(f"Duplicate cutoff {cutoff}")
        rows = pl.read_csv(
            path / f"{source}.csv",
            schema_overrides={"pia_icao": pl.String, "predicted_icao": pl.String},
        )
        accepted = rows.select("pia_icao", "predicted_icao").drop_nulls()
        if len(rows) != len(accepted) or len(rows) != accepted["pia_icao"].n_unique():
            raise ValueError(f"Missing or duplicate prediction in {path}")
        if timelines:
            # Check the whole export for duplicates before filtering it.
            # Use only the flags computed at this cutoff. Later observations
            # can change the decision or the timeline for the same alias.
            if "timeline_compatible" not in rows or (
                len(rows)
                and (
                    rows.schema["timeline_compatible"] != pl.Boolean
                    or rows["timeline_compatible"].null_count()
                )
            ):
                raise ValueError(
                    f"Expected a timeline_compatible flag for every lookup in {path}"
                )
            if len(rows):
                accepted = accepted.filter(rows["timeline_compatible"])
        replays[cutoff] = dict(accepted.iter_rows())
    return replays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--callsigns", required=True, type=Path)
    parser.add_argument("--direct-plans", required=True, type=Path)
    parser.add_argument(
        "--training", type=Path, help="Optional training ICAO selection"
    )
    parser.add_argument(
        "--fit-metadata",
        type=Path,
        help="Require all replays to use the same earlier fit from train_history.py. Supply --training too.",
    )
    parser.add_argument("--runs", type=Path, required=True, nargs="+")
    parser.add_argument(
        "--selection",
        choices=SELECTIONS,
        default="accepted",
        help="Score the same selection at every cutoff. uncontested_timelines "
        "requires timeline_compatible=true in each run's uncontested.csv.",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    observed = observations(
        pl.read_parquet(args.prepared / "pia.parquet"),
        pl.read_parquet(args.callsigns),
        pl.read_parquet(args.direct_plans),
        set(pl.read_csv(CATALOGUE)["icao"]),
    )
    training = set(pl.read_parquet(args.training)["icao"]) if args.training else set()
    metadata = json.loads(args.fit_metadata.read_text()) if args.fit_metadata else None
    replays = predictions(
        args.runs, metadata=metadata, training=training, selection=args.selection
    )
    result = score(
        replays,
        observed,
        training,
        fitted_through=metadata["as_of"] if metadata else None,
    )
    result["selection"] = args.selection
    result["follow_up"] = follow_up(
        replays,
        observed,
        pl.scan_parquet(
            [args.prepared / "pia.parquet", *prepared_parts(args.prepared)],
            hive_partitioning=False,
        ),
    )
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result["pooled"], indent=2))


if __name__ == "__main__":
    main()
