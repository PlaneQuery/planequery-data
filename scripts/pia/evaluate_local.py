"""Measure PIA resolution from existing local Parquet files. Never fills cache gaps."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pia.equipment import Profile, combine_profiles, daily_profile
from pia.history import canonical_icao
from pia.local import (
    CATALOGUE,
    RESOURCES,
    batches,
    flight_paths,
    ground_control,
    prepare,
    prepared_parts,
)
from pia.registration_days import registration_days
from pia.solver import IdentitySolver, Policy, registration_target


def profile_requests(
    prepared: Path, ids: set[str], dates: set[date], as_of: date | None = None
):
    """Sample up to six days per address, with a stable tie break on UTC date."""
    files = [prepared / "pia.parquet", *prepared_parts(prepared)]
    flights = pl.scan_parquet(files, hive_partitioning=False)
    if as_of:
        flights = flights.filter(pl.col("landing_time").dt.date() <= as_of)
    return (
        flights.filter(pl.col("icao").is_in(sorted(ids)))
        .with_columns(pl.col("takeoff_time").dt.date().alias("day"))
        .filter(pl.col("day").is_in(sorted(dates)))
        .group_by("icao", "day")
        .agg((pl.col("landing_time") - pl.col("takeoff_time")).sum().alias("duration"))
        .sort(["icao", "duration", "day"], descending=[False, True, False])
        .group_by("icao", maintain_order=True)
        .head(6)
        .select("day", "icao")
        .sort("day", "icao")
        .collect()
    )


def trace_dates(root: Path) -> set[date]:
    dates = {
        date(*(int(x.split("=")[1]) for x in path.parts[-3:]))
        for path in root.glob("year=*/month=*/day=*")
        if (path / "traces").is_dir()
    }
    if not dates:
        raise ValueError(f"No local readsb trace directories under {root}")
    return dates


def profile_ids(solver: IdentitySolver) -> set[str]:
    # A profile by itself cannot raise a candidate below four points to
    # the score needed to affect the default decision or runner-up margin.
    return solver.profile_candidates()


def sample_profiles(requests: pl.DataFrame, root: Path) -> dict[str, Profile]:
    """Read each alias's own sample. Tests can mask the actual filename."""
    if "physical" not in requests:
        requests = requests.with_columns(pl.col("icao").alias("physical"))
    paths = (
        root
        / f"year={d.year}/month={d.month:02d}/day={d.day:02d}/traces/{i[-2:]}/trace_full_{i}.json"
        for d, i in requests.select("day", "physical").iter_rows()
    )
    days = defaultdict(list)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, row in zip(requests["icao"], pool.map(daily_profile, paths)):
            if row:
                days[i].append(row)
    return {
        i: summary for i, rows in days.items() if (summary := combine_profiles(rows))
    }


def collect_profiles(
    solver: IdentitySolver, prepared: Path, root: Path, as_of: date | None = None
) -> dict[str, Profile]:
    """Score only plausible competitors. Missing trace days stay missing."""
    dates = trace_dates(root)
    if as_of:
        dates = {d for d in dates if d <= as_of}
    requests = profile_requests(prepared, profile_ids(solver), dates, as_of)
    return sample_profiles(requests, root)


def read_profiles(path: Path):
    return {
        i: Profile(*fields)
        for i, *fields in pl.read_parquet(path.resolve())
        .select("icao", *Profile.__annotations__)
        .iter_rows()
    }


def write_profiles(profiles: dict[str, Profile], path: Path):
    """Write the same schema even if the selected window predates all traces."""
    pl.DataFrame(
        [{"icao": i, **asdict(v)} for i, v in sorted(profiles.items())],
        schema={
            "icao": pl.String,
            "nic_baro": pl.Int64,
            "sda": pl.Int64,
            "nac_v": pl.Int64,
            "nav_modes": pl.Boolean,
            "nav_qnh": pl.Boolean,
            "max_speed": pl.Float64,
            "max_height": pl.Float64,
        },
    ).write_parquet(path)


def agreement(predictions: dict[str, str], labels: dict[str, str]):
    attempted = predictions.keys() & labels.keys()
    correct = sum(predictions[i] == labels[i] for i in attempted)
    return {
        "labelled": len(labels),
        "predicted": len(attempted),
        "correct": correct,
        "disagreements": len(attempted) - correct,
        "agreement": correct / len(attempted) if attempted else None,
        "recovered": correct / len(labels) if labels else None,
    }


def activity_report(diagnostics: pl.DataFrame) -> dict:
    """Summarize the full catalogue by activity, including zero-flight aliases."""
    rows = diagnostics.filter("in_catalogue")
    flights = rows["flight_count"].sum()
    covered = rows.filter("accepted")["flight_count"].sum()
    groups = {}
    for low, high in ((0, 0), (1, 1), (2, 9), (10, 29), (30, 99), (100, None)):
        label = (
            f"{low}+" if high is None else str(low) if low == high else f"{low}-{high}"
        )
        include = pl.col("flight_count") >= low
        if high is not None:
            include &= pl.col("flight_count") <= high
        group = rows.filter(include)
        groups[label] = {"addresses": group.height, "assigned": group["accepted"].sum()}
    return {
        "catalogue_flight_rows": flights,
        "assigned_catalogue_flight_rows": covered,
        "catalogue_flight_row_coverage": covered / flights if flights else None,
        "by_flight_count": groups,
    }


def assignment_changes(
    before: pl.DataFrame, after: pl.DataFrame, catalogue: set[str]
) -> dict[str, int]:
    """Compare assignments on a fixed population, ignoring rejected proposals."""

    def selected(rows):
        return {
            i: r
            for i, r in rows.filter("accepted")
            .select("pia_icao", "predicted_icao")
            .iter_rows()
            if i in catalogue
        }

    old, new = selected(before), selected(after)
    return {
        "before": len(old),
        "after": len(new),
        "added": len(new.keys() - old.keys()),
        "removed": len(old.keys() - new.keys()),
        "reassigned": sum(old[i] != new[i] for i in old.keys() & new.keys()),
    }


def audit_intervals(
    prepared: Path, result: pl.DataFrame, as_of: date | None = None
) -> dict[str, int]:
    """Check the original flight intervals independently of candidate pruning.

    A same-address cache duplicate must not hide an overlap with a third
    flight. Keep the latest landing per observed address throughout the sweep.
    """
    accepted = result.filter("accepted")
    assignments = dict(accepted.select("pia_icao", "predicted_icao").iter_rows())
    targets = Counter(assignments.values())
    if len(assignments) != accepted.height or targets.keys() & assignments.keys():
        raise ValueError("Invalid or duplicate PIA assignments")
    files = [prepared / "pia.parquet", *prepared_parts(prepared)]
    flights = (
        pl.scan_parquet(files, hive_partitioning=False)
        .select("icao", "takeoff_time", "landing_time")
        .filter(pl.col("icao").is_in(sorted(assignments.keys() | targets.keys())))
    )
    if as_of:
        flights = flights.filter(pl.col("landing_time").dt.date() <= as_of)
    flights = flights.sort("takeoff_time").collect()
    latest = defaultdict(dict)
    conflicts = set()
    for code, departure, arrival in flights.iter_rows():
        if departure >= arrival:
            continue
        target = assignments.get(code, code)
        last = latest[target]
        if any(k != code and end > departure for k, end in last.items()):
            conflicts.add(target)
        last[code] = max(arrival, last.get(code, arrival))
    observed = set(flights["icao"])
    return {
        "assignments": len(assignments),
        "targets": len(targets),
        "targets_with_multiple_aliases": sum(n > 1 for n in targets.values()),
        "aliases_without_flights": len(assignments.keys() - observed),
        "targets_without_flights": len(targets.keys() - observed),
        "original_flight_rows": flights.height,
        "targets_with_cross_address_overlap": len(conflicts),
    }


def _filed_targets(result: pl.DataFrame, plans: pl.DataFrame, catalogue: set[str]):
    excluded = catalogue | set(result["pia_icao"])
    registrations = defaultdict(set)
    for i, tail in (
        plans.select("pia_icao", "registration").drop_nulls().unique().iter_rows()
    ):
        i = canonical_icao(i)
        code = registration_target(tail, excluded)
        if i in catalogue and code:
            registrations[i].add(code)
    return registrations


def compare_plans(result: pl.DataFrame, plans: pl.DataFrame, catalogue: set[str]):
    """Use filed registrations for comparison after a run that omitted them."""
    registrations = _filed_targets(result, plans, catalogue)
    unique = {i: next(iter(js)) for i, js in registrations.items() if len(js) == 1}
    known = set(
        pl.read_csv(RESOURCES / "pia_mappings.csv").drop_nulls("real_icao")["icao"]
    )
    accepted = result.filter("accepted")
    keys = ["pia_icao", "predicted_icao"]
    predictions = dict(accepted.select(keys).iter_rows())
    history = dict(
        accepted.filter(pl.col("reason") == "history").select(keys).iter_rows()
    )
    new = {i: j for i, j in unique.items() if i not in known}
    return {
        "ambiguous": len(registrations) - len(unique),
        "all": agreement(predictions, unique),
        "history": agreement(history, unique),
        "outside_existing_labels": agreement(predictions, new),
        "history_outside_existing_labels": agreement(history, new),
    }


def _references(catalogue: set[str]):
    labels = pl.read_csv(RESOURCES / "pia_mappings.csv").filter(
        pl.col("icao").is_in(sorted(catalogue))
    )
    non_graph = labels.filter(pl.col("source").is_in(["callsign", "groundcontrol"]))
    refs = dict(non_graph.select("icao", "real_icao").drop_nulls().iter_rows())
    # The merged CSV prioritizes graph and callsign labels. Also report
    # original ground control independently of that precedence.
    control = defaultdict(set)
    for i, real in ground_control().select("pia_icao", "real_icao").iter_rows():
        if i in catalogue:
            control[i].add(real)
    return labels, non_graph, refs, control


def blind_controls(
    solver: IdentitySolver,
    result: pl.DataFrame,
    equipment: dict[str, Profile],
    catalogue: set[str],
    plans: pl.DataFrame | None,
):
    """Stress-test real histories with all identifying PIA callsigns withheld.

    Discard conflicting reference sources. Forbid the reference pair in a
    second solve after scoring the original predictions. An accepted fallback
    disagrees with the reference, even when it has a high score.
    """
    _, _, refs, targets = _references(catalogue)
    for alias, real in refs.items():
        targets[alias].add(real)
    if plans is not None:
        for alias, codes in _filed_targets(result, plans, catalogue).items():
            targets[alias].update(codes)
    observed = solver.index.aliases.keys() & targets.keys()
    truth = {
        i: next(iter(targets[i]))
        for i in observed
        if len(targets[i]) == 1 and targets[i].isdisjoint(solver.excluded)
    }
    predictions = dict(
        result.filter("accepted").select("pia_icao", "predicted_icao").iter_rows()
    )
    negatives = solver.resolve(profiles=equipment, forbidden_mapping=truth)
    fallback = set(negatives.filter("accepted")["pia_icao"]) & truth.keys()
    return {
        "excluded_conflicting_or_invalid": len(observed) - len(truth),
        "references_with_anchor_flights": sum(j in solver.seen for j in truth.values()),
        "original": agreement(predictions, truth),
        "accepted_with_reference_forbidden": len(fallback),
    }


def report(result: pl.DataFrame, catalogue: set[str], flown: set[str]):
    """Score only after inference. Never treat an unknown label as success."""
    accepted = result.filter(pl.col("accepted"))
    observed = dict(accepted.select("pia_icao", "predicted_icao").iter_rows())
    predictions = {i: j for i, j in observed.items() if i in catalogue}
    labels, non_graph, refs, control = _references(catalogue)
    unique = {
        i: next(iter(values)) for i, values in control.items() if len(values) == 1
    }
    additional = predictions.keys() - refs.keys()
    catalogue_result = result.filter(pl.col("pia_icao").is_in(sorted(catalogue)))
    reasons = Counter(catalogue_result["reason"])
    reasons["no_input"] += len(catalogue) - catalogue_result.height
    with_flights = len(flown & catalogue)
    predicted_with_flights = len(predictions.keys() & flown)
    history_predictions = dict(
        accepted.filter(pl.col("reason") == "history")
        .select("pia_icao", "predicted_icao")
        .iter_rows()
    )
    reasons_by_alias = dict(accepted.select("pia_icao", "reason").iter_rows())
    support = Counter(
        reasons_by_alias[alias]
        for alias in catalogue_result.filter("accepted")[
            "supporting_alias"
        ].drop_nulls()
    )
    return {
        "catalogue": len(catalogue),
        "catalogue_with_flights": with_flights,
        "catalogue_predicted": len(predictions),
        "catalogue_coverage": len(predictions) / len(catalogue) if catalogue else None,
        "catalogue_predicted_with_flights": predicted_with_flights,
        "catalogue_supported_by_registered_alias": support["registration"],
        "catalogue_supported_by_history_anchor": support["history"],
        "coverage_among_catalogue_with_flights": predicted_with_flights / with_flights
        if with_flights
        else None,
        "catalogue_unresolved": len(catalogue) - len(predictions),
        "all_flown": len(flown),
        "predicted_flown": len(observed.keys() & flown),
        "observed_coverage": len(observed.keys() & flown) / len(flown)
        if flown
        else None,
        "catalogue_reasons": dict(reasons),
        "registration_sources": dict(
            Counter(
                catalogue_result.filter(pl.col("reason") == "registration")[
                    "registration_source"
                ]
            )
        ),
        "non_graph_references": agreement(predictions, refs),
        "history_vs_non_graph_references": agreement(history_predictions, refs),
        "by_source": {
            s: agreement(
                predictions,
                dict(
                    non_graph.filter(pl.col("source") == s)
                    .select("icao", "real_icao")
                    .drop_nulls()
                    .iter_rows()
                ),
            )
            for s in ["callsign", "groundcontrol"]
        },
        "original_groundcontrol": agreement(predictions, unique),
        "history_vs_original_groundcontrol": agreement(history_predictions, unique),
        "ambiguous_groundcontrol": len(control) - len(unique),
        "outside_non_graph_references": len(additional),
        "outside_all_existing_labels": len(
            predictions.keys() - set(labels.drop_nulls("real_icao")["icao"])
        ),
        "inventory_with_non_graph_references": len(refs) + len(additional),
    }


def _observations(path: Path | None, as_of: date | None):
    if path is None:
        return None
    rows = pl.read_parquet(path.resolve())
    if as_of is None:
        return rows
    if "day" not in rows:
        raise ValueError(
            "Date-bounded evaluation requires a day column on observations"
        )
    return rows.filter(pl.col("day").cast(pl.Date) <= as_of)


def write_registration_days(
    output: Path, matches: pl.DataFrame, catalogue: set[str], as_of: date | None
):
    """Report dated evidence separately from the whole-address predictions."""
    matches = matches.with_columns(
        pl.col("pia_icao").is_in(sorted(catalogue)).alias("in_catalogue")
    )
    selected = matches.filter("in_catalogue")
    by_address = selected.group_by("pia_icao").agg(
        pl.col("predicted_icao").n_unique().alias("targets")
    )
    summary = {
        "scope": (
            "Only unresolved addresses with conflicting registrations or a "
            "registration rejected for overlapping flights. Each row "
            "requires direct evidence on the listed UTC day and at least one "
            "other compatible flight day in the same run. For timing conflicts "
            "the full span must be free of other flight days or competing "
            "claims for that target. No interpolated dates or overnight "
            "flights. Whole-address results are unchanged."
        ),
        "as_of": str(as_of) if as_of else None,
        "catalogue_addresses": by_address.height,
        "catalogue_addresses_with_multiple_targets": by_address.filter(
            pl.col("targets") > 1
        ).height,
        "catalogue_address_days": selected.height,
        "catalogue_flight_rows": selected["flight_rows"].sum(),
        "catalogue_days_by_source": dict(Counter(selected["source"])),
        "catalogue_by_conflict": {
            reason: {
                "addresses": group["pia_icao"].n_unique(),
                "address_days": group.height,
                "flight_rows": group["flight_rows"].sum(),
            }
            for (reason,), group in selected.group_by("conflict")
        },
        "outside_catalogue_address_days": matches.height - selected.height,
    }
    matches.write_csv(output / "registration_days.csv")
    (output / "registration_days.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n"
    )


def evaluate(
    prepared: Path,
    output: Path,
    callsigns: Path | None = None,
    plans: Path | None = None,
    profiles: Path | None = None,
    trace_root: Path | None = None,
    *,
    hide_callsigns: bool = False,
    check_plans: Path | None = None,
    as_of: date | None = None,
    dated_registrations: bool = False,
):
    if plans and check_plans:
        raise ValueError("Cannot measure agreement on plans supplied to inference")
    if as_of and profiles:
        raise ValueError(
            "Precomputed profiles have no dates. Use trace_root for a bounded run"
        )
    catalogue = set(pl.read_csv(CATALOGUE)["icao"])
    pia = pl.read_parquet(prepared / "pia.parquet")
    if as_of:
        pia = pia.filter(pl.col("landing_time").dt.date() <= as_of)
    if hide_callsigns:
        if callsigns or plans:
            raise ValueError(
                "Do not supply identity observations in the masked-callsign benchmark"
            )
        pia = pia.with_columns(pl.lit("").alias("callsign"))
    flown = set(pia["icao"])
    extra = _observations(callsigns, as_of)
    registrations = _observations(plans, as_of)
    solver = IdentitySolver(
        pia,
        excluded_icaos=catalogue,
        callsign_observations=extra,
        registration_observations=registrations,
    )
    rows = len(pia)
    for i, batch in enumerate(batches(prepared), 1):
        if as_of:
            batch = batch.filter(pl.col("landing_time").dt.date() <= as_of)
        solver.add_batch(batch)
        rows += batch.height
        print(f"Scanned {i} partitions, {rows:,} flights", flush=True)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    if trace_root is not None:
        equipment = collect_profiles(solver, prepared, trace_root, as_of)
        profiles = output / "profiles.parquet"
        write_profiles(equipment, profiles)
    else:
        equipment = read_profiles(profiles) if profiles else {}
    result = solver.resolve(profiles=equipment)
    metrics = report(result, catalogue, flown)
    metrics["joint_assignment_changes"] = assignment_changes(
        solver.resolve(Policy(joint=False), equipment), result, catalogue
    )
    if solver.anchor_histories:
        metrics["history_anchor_changes"] = assignment_changes(
            solver.resolve(Policy(use_history_anchors=False), equipment),
            result,
            catalogue,
        )
        metrics["registered_history_changes"] = assignment_changes(
            solver.resolve(Policy(use_registered_histories=False), equipment),
            result,
            catalogue,
        )
    metrics["interval_audit"] = audit_intervals(prepared, result, as_of)
    if metrics["interval_audit"]["targets_with_cross_address_overlap"]:
        raise ValueError(
            "An assignment covers simultaneous flights of different addresses"
        )
    # Keep all catalogue entries visible even when no evidence was available.
    diagnostics = (
        pl.DataFrame({"pia_icao": sorted(catalogue | set(result["pia_icao"]))})
        .join(result, on="pia_icao", how="left", maintain_order="left")
        .join(
            pia.group_by("icao").len(name="flight_count"),
            left_on="pia_icao",
            right_on="icao",
            how="left",
            maintain_order="left",
        )
        .with_columns(
            pl.col("pia_icao").is_in(sorted(catalogue)).alias("in_catalogue"),
            pl.col("reason").fill_null("no_input"),
            pl.col("accepted").fill_null(False),
            pl.col("flight_count").fill_null(0),
            pl.col("predicted_icao")
            .is_in(sorted(solver.seen))
            .alias("anchor_observed"),
        )
    )
    metrics.update(activity_report(diagnostics))
    if dated_registrations:
        ordinary = pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
        if as_of:
            ordinary = ordinary.filter(pl.col("landing_time").dt.date() <= as_of)
        days = registration_days(
            pia,
            ordinary,
            result,
            excluded_icaos=catalogue,
            callsigns=extra,
            plans=registrations,
        )
        write_registration_days(output, days, catalogue, as_of)
    diagnostics.write_csv(output / "diagnostics.csv")
    diagnostics.filter("accepted").select(
        "pia_icao", "predicted_icao", "reason", "in_catalogue"
    ).write_csv(output / "accepted.csv")
    withheld = _observations(check_plans, as_of)
    if withheld is not None:
        metrics["withheld_plans"] = compare_plans(result, withheld, catalogue)
    if hide_callsigns:
        metrics["blind_controls"] = blind_controls(
            solver, result, equipment, catalogue, withheld
        )
    manifest = json.loads((prepared / "manifest.json").read_text())
    metrics.update(
        {
            "flight_rows": rows,
            "ordinary_icaos": len(solver.seen),
            "callsign_input": str(callsigns) if callsigns else None,
            "flight_cache": {k: v for k, v in manifest.items() if k != "input_files"},
            "plan_input": str(plans) if plans else None,
            "plan_comparison": str(check_plans) if check_plans else None,
            "as_of": str(as_of) if as_of else None,
            "pia_callsigns_hidden": hide_callsigns,
            "profile_input": str(profiles) if profiles else None,
            "profiles": len(equipment),
            "policy": vars(Policy()),
            "known_mappings_supplied": 0,
        }
    )
    metrics["thresholds"] = {}
    for threshold in [12, 13, 14, 16, 18, 20]:
        r = report(
            solver.resolve(Policy(minimum_score=threshold), equipment), catalogue, flown
        )
        metrics["thresholds"][str(threshold)] = {
            k: r[k]
            for k in (
                "catalogue_predicted",
                "non_graph_references",
                "original_groundcontrol",
            )
        }
    summary = json.dumps(metrics, indent=2, sort_keys=True)
    (output / "metrics.json").write_text(summary + "\n")
    print(summary)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--flight-root",
        type=Path,
        help="Local ADS-B flight source containing version=* directories",
    )
    source.add_argument(
        "--prepared", type=Path, help="Reuse a complete prepared input directory"
    )
    parser.add_argument(
        "--start", type=date.fromisoformat, help="First flight cache day (inclusive)"
    )
    parser.add_argument(
        "--end", type=date.fromisoformat, help="Last flight cache day (inclusive)"
    )
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        help="Include only flights landed and observations dated by this UTC day",
    )
    parser.add_argument(
        "--callsigns",
        type=Path,
        help="Optional local PIA observations with pia_icao and callsign columns",
    )
    registrations = parser.add_mutually_exclusive_group()
    registrations.add_argument(
        "--plans",
        type=Path,
        help="Optional local observations with pia_icao and registration columns",
    )
    registrations.add_argument(
        "--check-plans",
        type=Path,
        help="Withhold registrations for a comparison after inference",
    )
    parser.add_argument(
        "--hide-callsigns",
        action="store_true",
        help="Mask all PIA callsigns for a separate history-only benchmark",
    )
    parser.add_argument(
        "--dated-registrations",
        action="store_true",
        help="Report supported UTC days separately for registration and timing conflicts",
    )
    traces = parser.add_mutually_exclusive_group()
    traces.add_argument(
        "--profiles", type=Path, help="Reuse a local equipment profile file"
    )
    traces.add_argument(
        "--trace-root",
        type=Path,
        help="Sample local readsb traces under year=*/month=*/day=*/traces",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.hide_callsigns and (args.callsigns or args.plans):
        parser.error("--hide-callsigns cannot be combined with --callsigns or --plans")
    if args.as_of and args.profiles:
        parser.error(
            "--as-of requires dated inputs. Use --trace-root instead of --profiles"
        )
    prepared = args.prepared
    if not prepared:
        prepared = args.output / "prepared"
        prepare(
            flight_paths(args.flight_root, args.start, args.end),
            prepared,
            set(pl.read_csv(CATALOGUE)["icao"]),
        )
    elif args.start or args.end:
        parser.error("Date filters apply only to --flight-root")
    evaluate(
        prepared,
        args.output,
        args.callsigns,
        args.plans,
        args.profiles,
        args.trace_root,
        hide_callsigns=args.hide_callsigns,
        check_plans=args.check_plans,
        as_of=args.as_of,
        dated_registrations=args.dated_registrations,
    )


if __name__ == "__main__":
    main()
