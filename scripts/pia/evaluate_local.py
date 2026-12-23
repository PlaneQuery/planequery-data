"""Measure PIA resolution from existing local Parquet files. Never fills cache gaps."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from functools import partial
from itertools import pairwise
from pathlib import Path

import polars as pl
from scipy.special import betaincinv

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.airframes import read_register, same_airframe
from pia.equipment import Profile
from pia.handoffs import handoff_days
from pia.history import _implausible_switch, canonical_icao, histories, prepare_history
from pia.local import (
    CATALOGUE,
    RESOURCES,
    batches,
    flight_paths,
    flight_window,
    ground_control,
    missing_flight_days,
    prepare,
    prepared_parts,
)
from pia.overlaps import identity_matches

# Retain the original profile helpers for callers of this script.
from pia.profile_samples import (
    collect_profiles,
    profile_ids,  # noqa: F401
    profile_requests,  # noqa: F401
    read_profiles,
    sample_profiles,  # noqa: F401
    trace_dates,  # noqa: F401
    write_profiles,
)
from pia.registration_days import registration_reports, unresolved_observations
from pia.registration_days import (
    transmitted_registrations as _transmitted_registrations,
)
from pia.scoring import MODEL_REASONS
from pia.solver import IdentitySolver, Policy, registration_target
from pia.study import DEFAULT_MODEL, load_model, read_observations, study_files
from pia.transfers import linked_transfers


def lower_bound(correct: int, attempts: int) -> float | None:
    """One-sided 95% Clopper-Pearson bound assuming independent Bernoulli trials.

    This describes sampling uncertainty only. Shared aircraft, selected
    references, label errors and differences from real deployments all
    limit its interpretation.
    """
    if not 0 <= correct <= attempts:
        raise ValueError("Invalid count of correct predictions")
    if not attempts:
        return None
    if not correct:
        return 0.0
    return float(betaincinv(correct, attempts - correct + 1, 0.05))


def agreement(predictions: dict[str, str], labels: dict[str, str]):
    attempted = predictions.keys() & labels.keys()
    correct = sum(predictions[i] == labels[i] for i in attempted)
    return {
        "labelled": len(labels),
        "predicted": len(attempted),
        "correct": correct,
        "disagreements": len(attempted) - correct,
        "agreement": correct / len(attempted) if attempted else None,
        "iid_lower_95": lower_bound(correct, len(attempted)),
        "recovered": correct / len(labels) if labels else None,
    }


def substitution_counts(before: pl.DataFrame, after: pl.DataFrame) -> dict[str, int]:
    """Distinguish new substitutions from pre-existing disagreements.

    Both frames contain accepted assignments only. The second is limited
    to aliases whose reference aircraft have been removed from the pool.
    """
    fields = ["pia_icao", "predicted_icao"]
    previous = dict(before.select(fields).iter_rows())
    counts = {"unchanged": 0, "switched": 0, "new": 0}
    for alias, target in after.select(fields).iter_rows():
        if alias not in previous:
            counts["new"] += 1
        elif previous[alias] == target:
            counts["unchanged"] += 1
        else:
            counts["switched"] += 1
    return counts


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


def coverage_by_population(
    diagnostics: pl.DataFrame,
    identities: pl.DataFrame,
    uncontested: pl.DataFrame | None = None,
) -> dict:
    """Compare alternative exports using the same address denominators.

    Include every catalogue entry, even if it has no usable inputs. Additional
    addresses count in the expanded population only if they have flights.
    Overlap evidence can establish an identity without establishing a usable
    timeline. Never infer assignment accuracy from these counts.
    """
    catalogue = set(diagnostics.filter("in_catalogue")["pia_icao"])
    flown = set(diagnostics.filter(pl.col("flight_count") > 0)["pia_icao"])
    empty = set(diagnostics.filter(pl.col("reason") == "no_input")["pia_icao"])
    selections = {
        "accepted": diagnostics.filter("accepted"),
        "conservative": diagnostics.filter("conservative"),
        "identities": identities,
    }
    if uncontested is not None:
        selections["uncontested"] = uncontested
        selections["uncontested_timelines"] = uncontested.filter("timeline_compatible")
    mappings = {}
    for name, rows in selections.items():
        mapping = dict(rows.select("pia_icao", "predicted_icao").iter_rows())
        if len(mapping) != len(rows) or None in mapping.values():
            raise ValueError(f"Expected one target per address in {name}")
        mappings[name] = mapping

    report = {}
    for name, population in (
        ("catalogue", catalogue),
        ("catalogue_with_flights", catalogue & flown),
        ("additional_with_flights", flown - catalogue),
        ("catalogue_plus_flown", catalogue | flown),
        ("all_with_flights", flown),
    ):
        missing = len(population & empty)
        counts = {
            "addresses": len(population),
            "no_input": missing,
            "with_input": len(population) - missing,
            "fraction_with_input": (len(population) - missing) / len(population)
            if population
            else None,
        }
        for selection, targets in mappings.items():
            matched = population & targets.keys()
            counts[selection] = {
                "matched": len(matched),
                "unresolved": len(population) - len(matched),
                "distinct_targets": len({targets[i] for i in matched}),
                "coverage": len(matched) / len(population) if population else None,
                "max_errors_for_99_percent_precision": len(matched) // 100
                if matched
                else None,
            }
        report[name] = counts
    return report


def unresolved_by_reason(
    diagnostics: pl.DataFrame, selected: pl.DataFrame
) -> dict[str, dict[str, int]]:
    """Partition the catalogue entries missing from the final identity list.

    Overlap evidence can rescue a rejected timeline. An accepted timeline
    can also fail a later registration check. Count each remaining address
    once using the last applicable exclusion.
    """
    rows = (
        diagnostics.filter("in_catalogue")
        .join(selected.select("pia_icao"), on="pia_icao", how="anti")
        .group_by(
            exclusion=pl.coalesce(
                "registration_exclusion", "conservative_exclusion", "reason"
            )
        )
        .agg(
            addresses=pl.len(),
            with_flights=(pl.col("flight_count") > 0).sum(),
            flight_rows=pl.col("flight_count").sum(),
        )
        .sort("exclusion")
    )
    return {row.pop("exclusion"): row for row in rows.iter_rows(named=True)}


def weak_evidence_sensitivity(
    diagnostics: pl.DataFrame, selected: dict[str, str], labels: dict[str, str]
) -> list[dict]:
    """Check the cost of filling the catalogue with rejected first choices.

    Rank by the original score before comparing with references. These
    hypothetical additions bypass joint assignment and interval checks.
    They never become predictions or participate in later scoring.
    """
    catalogue = diagnostics.filter("in_catalogue")
    weak = (
        catalogue.filter(
            pl.col("reason") == "weak_evidence",
            pl.col("flight_count") > 0,
            ~pl.col("pia_icao").is_in(sorted(selected)),
            pl.col("predicted_icao").is_not_null(),
            pl.col("score").is_finite(),
        )
        .sort(["score", "pia_icao"], descending=[True, False])
        .select("pia_icao", "predicted_icao")
    )
    # The first proposal count to reach each 5% milestone, then all.
    counts = {
        (len(catalogue) * pct + 99) // 100 - len(selected) for pct in range(5, 101, 5)
    }
    result = []
    for n in sorted(counts | {len(weak)}):
        if 0 < n <= len(weak):
            added = dict(weak.head(n).iter_rows())
            total = selected | added
            result.append(
                {
                    "added": n,
                    "catalogue_matches": len(total),
                    "catalogue_coverage": len(total) / len(catalogue),
                    "additional_comparison": agreement(added, labels),
                    "combined_comparison": agreement(total, labels),
                    "max_errors_for_99_percent_precision": len(total) // 100,
                }
            )
    return result


def identity_report(
    diagnostics: pl.DataFrame,
    overlaps: pl.DataFrame | None,
    changes: pl.DataFrame | None,
) -> dict:
    """Count each catalogue address once, keeping incompatible scopes explicit."""
    rows = diagnostics.filter("in_catalogue")
    catalogue = set(rows["pia_icao"])
    accepted = set(rows.filter("accepted")["pia_icao"])
    other = set(overlaps["pia_icao"]) & catalogue if overlaps is not None else set()
    multiple = set(changes["pia_icao"]) & catalogue if changes is not None else set()
    if (accepted & other) or ((accepted | other) & multiple):
        raise ValueError("An address appears in more than one identity report")
    single = len(accepted | other)
    airframes = single + len(multiple)
    report = {
        "assignments": len(accepted),
        "overlap_links": len(other),
        "registration_changes": len(multiple),
        "single_target": single,
        "single_target_coverage": single / len(catalogue) if catalogue else None,
        "including_registration_changes": airframes,
        "airframe_coverage": airframes / len(catalogue) if catalogue else None,
    }
    if "flight_count" in rows:
        flown = set(rows.filter(pl.col("flight_count") > 0)["pia_icao"])
        report["with_flights"] = {
            "catalogue": len(flown),
            "assignments": len(accepted & flown),
            "single_target": len((accepted | other) & flown),
            "including_registration_changes": len(
                (accepted | other | multiple) & flown
            ),
        }
    if overlaps is not None and "reason" in overlaps:
        report["overlap_methods"] = dict(
            Counter(
                overlaps.filter(pl.col("pia_icao").is_in(sorted(catalogue)))["reason"]
            )
        )
    if changes is not None and "source" in changes:
        report["registration_methods"] = dict(
            Counter(
                changes.filter(pl.col("pia_icao").is_in(sorted(catalogue)))["source"]
            )
        )
    return report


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
    prepared: Path,
    result: pl.DataFrame,
    as_of: date | None = None,
    *,
    since: date | None = None,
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
    flights = flight_window(flights, as_of, since)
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


def audit_changes(prepared, result, as_of=None, *, since=None) -> dict[str, int]:
    """Check consecutive legs on the combined timeline of each aircraft.

    This includes changes directly between two aliases. Count missing
    positions separately. Neither a plausible gap nor an airport match
    suffices to verify an identity.
    """
    mapping = dict(
        result.filter("accepted").select("pia_icao", "predicted_icao").iter_rows()
    )
    ids = sorted(mapping.keys() | set(mapping.values()))
    files = [prepared / "pia.parquet", *prepared_parts(prepared)]
    rows = pl.scan_parquet(files, hive_partitioning=False).filter(
        pl.col("icao").is_in(ids)
    )
    rows = flight_window(rows, as_of, since).collect(engine="streaming")
    groups = defaultdict(list)
    limits = {}
    for h in histories(prepare_history(rows)):
        groups[mapping.get(h.icao, h.icao)].extend(h.flights)
        limits[h.icao] = h.switch_speed_limit

    changes = between_aliases = same_airport = measured = implausible = 0
    for legs in groups.values():
        legs.sort(key=lambda f: (f.start, f.icao))
        for a, b in pairwise(legs):
            if a.icao == b.icao:
                continue
            changes += 1
            between_aliases += a.icao in mapping and b.icao in mapping
            same_airport += a.destination is not None and a.destination == b.origin
            if not all(
                v is not None and -limit <= v <= limit
                for v, limit in (
                    (a.last_lat, 90),
                    (a.last_lon, 180),
                    (b.first_lat, 90),
                    (b.first_lon, 180),
                )
            ):
                continue
            measured += 1
            speed = max(limits[a.icao], limits[b.icao])
            implausible += _implausible_switch(
                a, b, (b.start - a.end) / 3_600_000, speed
            )
    return {
        "changes": changes,
        "between_aliases": between_aliases,
        "same_airport": same_airport,
        "with_positions": measured,
        "implausible_travel": implausible,
    }


def _filed_targets(result: pl.DataFrame, plans: pl.DataFrame, catalogue: set[str]):
    # Route matches and other inferred registrations cannot validate their
    # own inputs, even when reading a combined file in a withheld run.
    if "via_route" in plans:
        plans = plans.filter(~pl.col("via_route").fill_null(False))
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
        accepted.filter(
            pl.col("reason").is_in(
                ["history", "sequence", "sequence_trip", *MODEL_REASONS]
            )
        )
        .select(keys)
        .iter_rows()
    )
    new = {i: j for i, j in unique.items() if i not in known}
    return {
        "ambiguous": len(registrations) - len(unique),
        "all": agreement(predictions, unique),
        "history": agreement(history, unique),
        "outside_existing_labels": agreement(predictions, new),
        "history_outside_existing_labels": agreement(history, new),
    }


def compare_hidden_callsigns(
    result: pl.DataFrame,
    flights: pl.DataFrame,
    broadcasts: pl.DataFrame | None,
    catalogue: set[str],
    excluded: set[str],
) -> dict:
    """Check hidden N numbers after inference.

    A second registration, even on one day, disqualifies the address
    from both comparisons.
    """
    days = _transmitted_registrations(flights, broadcasts, catalogue, excluded)
    return _compare_transmissions(result, days)


def _compare_transmissions(result, days):
    predictions = dict(
        result.filter("accepted").select("pia_icao", "predicted_icao").iter_rows()
    )
    unique = {i: next(iter(d)) for i, d in days.items() if len(d) == 1}
    repeated = {i: j for i, j in unique.items() if len(days[i][j]) >= 2}
    return {
        "ambiguous": len(days) - len(unique),
        "all": agreement(predictions, unique),
        "multiple_days": agreement(predictions, repeated),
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


def _reference_groups(
    result: pl.DataFrame,
    catalogue: set[str],
    plans: pl.DataFrame | None,
    flown: set[str],
    excluded: set[str],
    *,
    transmissions: dict[str, dict[str, set[date]]] | None = None,
) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Keep unusable labels separate so their effect can be measured."""
    _, _, refs, targets = _references(catalogue)
    for alias, real in refs.items():
        targets[alias].add(real)
    if plans is not None:
        for alias, codes in _filed_targets(result, plans, catalogue).items():
            targets[alias].update(codes)
    if transmissions is not None:
        for alias, registrations in transmissions.items():
            if alias in catalogue:
                targets[alias].update(registrations)
    observed = flown & targets.keys()
    truth = {
        i: next(iter(targets[i]))
        for i in observed
        if len(targets[i]) == 1 and targets[i].isdisjoint(excluded)
    }
    return truth, {i: targets[i] for i in observed - truth.keys()}


def reference_targets(
    result: pl.DataFrame,
    catalogue: set[str],
    plans: pl.DataFrame | None,
    flown: set[str],
    excluded: set[str],
    *,
    transmissions: dict[str, dict[str, set[date]]] | None = None,
) -> tuple[dict[str, str], int]:
    """Combine reference sources for scoring only. Count conflicting labels separately."""
    truth, rejected = _reference_groups(
        result, catalogue, plans, flown, excluded, transmissions=transmissions
    )
    return truth, len(rejected)


def reference_sensitivity(
    predictions: dict[str, str],
    truth: dict[str, str],
    rejected: dict[str, set[str]],
) -> dict:
    """Stress the reference comparison by counting every excluded match as wrong.

    An address with conflicting labels never earns credit, even when one
    of them supports the prediction. Unlabelled addresses remain unknown.
    """
    if truth.keys() & rejected.keys():
        raise ValueError("A usable reference cannot also be excluded")
    usable = predictions.keys() & truth.keys()
    disputed = predictions.keys() & rejected.keys()
    attempts = len(usable) + len(disputed)
    correct = sum(predictions[i] == truth[i] for i in usable)
    return {
        "assigned_with_excluded_reference": len(disputed),
        "matching_one_of_multiple": sum(
            len(rejected[i]) > 1 and predictions[i] in rejected[i] for i in disputed
        ),
        "assigned_with_any_reference": attempts,
        "assigned_without_any_reference": len(predictions) - attempts,
        "agreed_with_usable_reference": correct,
        "agreement_if_excluded_wrong": correct / attempts if attempts else None,
    }


def comparison_by_reference_days(
    references: dict[str, str],
    transmissions: dict[str, dict[str, set[date]]],
    plans: pl.DataFrame | None,
    selections: dict[str, dict[str, str]],
) -> dict:
    """Split the same unambiguous labels by the number of observed dates.

    Historical labels can establish a reference but supply no additional
    observation dates. A broadcast and a direct filing on the same UTC day
    count once. Partition after inference, keeping every disagreement.
    """
    days = {i: set(transmissions.get(i, {}).get(j, ())) for i, j in references.items()}
    if plans is not None and "day" in plans:
        if "via_route" in plans:
            plans = plans.filter(~pl.col("via_route").fill_null(False))
        observed = plans.select(
            "pia_icao", "registration", pl.col("day").cast(pl.Date, strict=False)
        ).drop_nulls()
        for alias, tail, day in observed.unique().iter_rows():
            i = canonical_icao(alias)
            if i in days and registration_target(tail, set()) == references[i]:
                days[i].add(day)
    labels = {"undated": {}, "one_day": {}, "multiple_days": {}}
    for i, target in references.items():
        count = len(days[i])
        group = "multiple_days" if count >= 2 else "one_day" if count else "undated"
        labels[group][i] = target
    return {
        name: {k: agreement(rows, truth) for k, rows in selections.items()}
        for name, truth in labels.items()
    }


def reference_report(
    accepted: pl.DataFrame,
    truth: dict[str, str],
    rejected: int,
    *,
    ordinary: set[str] | None = None,
) -> dict:
    """Count tested addresses and distinct ordinary addresses separately.

    Accept only catalogue rows here. A group agrees when every tested
    alias of that reference agrees. Untested aliases cannot count as hits.
    """
    predictions = dict(accepted.select("pia_icao", "predicted_icao").iter_rows())
    if len(predictions) != accepted.height or None in predictions.values():
        raise ValueError("Expected one prediction for each accepted address")
    attempted = truth.keys() & predictions.keys()
    tested = {truth[i] for i in attempted}
    disputed = {truth[i] for i in attempted if predictions[i] != truth[i]}
    agreed = len(tested - disputed)
    # Several aliases can point to the same aircraft. A reference for
    # one of them cannot verify any of the other assignments. Count the
    # concentration on predicted addresses separately from the known ones.
    sizes = Counter(predictions.values())
    checked = Counter(predictions[i] for i in attempted)
    by_target = {
        group: {"targets": 0, "assigned": 0, "tested": 0}
        for group in ("none", "some", "all")
    }
    for target, count in sizes.items():
        n = checked[target]
        group = by_target["all" if n == count else "some" if n else "none"]
        group["targets"] += 1
        group["assigned"] += count
        group["tested"] += n
    by_method = {}
    for (reason,), group in accepted.partition_by("reason", as_dict=True).items():
        items = dict(group.select("pia_icao", "predicted_icao").iter_rows())
        by_method[reason] = {
            "assigned": len(items),
            "tested": len(items.keys() & truth.keys()),
            "agreed": sum(items[i] == truth[i] for i in items.keys() & truth.keys()),
        }
    report = {
        "addresses": agreement(predictions, truth),
        "excluded_conflicting_or_invalid": rejected,
        "assigned_without_reference": len(predictions) - len(attempted),
        "distinct_reference_targets": len(set(truth.values())),
        "tested_targets": len(tested),
        "targets_agreeing_on_all_tested_aliases": agreed,
        "targets_iid_lower_95": lower_bound(agreed, len(tested)),
        "by_predicted_target_coverage": by_target,
        "by_method": by_method,
    }
    if ordinary is not None:
        # Classify on the reference address, never the proposed one. A
        # substitute may be visible even when the true history is absent.
        report["by_reference_history"] = {
            group: agreement(
                predictions, {i: j for i, j in truth.items() if (j in ordinary) == seen}
            )
            for group, seen in (("present", True), ("absent", False))
        }
    if "conservative" in accepted:
        kept = set(accepted.filter("conservative")["pia_icao"])
        report["conservative"] = agreement({i: predictions[i] for i in kept}, truth)
    return report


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
    truth, rejected = reference_targets(
        result, catalogue, plans, set(solver.index.aliases), solver.excluded
    )
    predictions = dict(
        result.filter("accepted").select("pia_icao", "predicted_icao").iter_rows()
    )
    return {
        "excluded_conflicting_or_invalid": rejected,
        "references_with_anchor_flights": sum(j in solver.seen for j in truth.values()),
        "original": agreement(predictions, truth),
        "accepted_with_reference_forbidden": _fallback_count(solver, equipment, truth),
    }


def _fallback_count(solver, equipment, truth):
    if not truth:
        return 0
    negatives = solver.resolve(profiles=equipment, forbidden_mapping=truth)
    accepted = negatives.filter("accepted").select("pia_icao", "predicted_icao")
    if any(truth.get(i) == j for i, j in accepted.iter_rows()):
        raise ValueError("A forbidden pair survived the control")
    return len(set(accepted["pia_icao"]) & truth.keys())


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
        accepted.filter(
            pl.col("reason").is_in(
                ["history", "sequence", "sequence_trip", *MODEL_REASONS]
            )
        )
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
        "catalogue_date_limited": reasons["observed_span"],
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


def service_callsign() -> pl.Expr:
    """Keep just three-letter service designators followed by flight numbers.

    Reject the entire N prefix, including malformed US registrations. Keep
    the flight even when its identifier must be dropped. A service number
    may be informative on its own, so this is a separate benchmark from
    the one that removes all identifiers.
    """
    name = pl.col("callsign").cast(pl.String).str.strip_chars().str.to_uppercase()
    return (
        pl.when(name.str.contains(r"^[A-MO-Z][A-Z]{2}[0-9][A-Z0-9]{0,4}$"))
        .then(name)
        .otherwise(pl.lit(""))
        .alias("callsign")
    )


def _service_only(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.with_columns(service_callsign())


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


def model_digests(history_model: Path | None, signatures: Path | None) -> list[str]:
    """Record the actual weights used by a replay, including the optional second fit."""
    if history_model is None:
        return []
    paths = [history_model]
    if signatures is not None:
        paths.append(history_model.with_suffix(".signatures.txt"))
    return [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]


def policy_checks(solver, equipment, result, catalogue, flown, baseline):
    """Repeat the search with one policy setting changed at a time."""
    policies = {"joint_assignment_changes": Policy(joint=False)}
    if solver.anchor_histories:
        policies["history_anchor_changes"] = Policy(use_history_anchors=False)
        policies["registered_history_changes"] = Policy(use_registered_histories=False)
    metrics = {
        name: assignment_changes(solver.resolve(policy, equipment), result, catalogue)
        for name, policy in policies.items()
    }
    # A substitute is a reason to inspect a prediction, not a known error.
    # Keep the aircraft available to all other aliases.
    blocked = dict(
        result.filter("accepted").select("pia_icao", "predicted_icao").iter_rows()
    )
    alternative = solver.resolve(profiles=equipment, forbidden_mapping=blocked)
    if any(
        blocked.get(i) == j
        for i, j in alternative.filter("accepted")
        .select("pia_icao", "predicted_icao")
        .iter_rows()
    ):
        raise ValueError("An assignment survived a ban on its own pair")
    metrics["first_choices_blocked"] = {
        "all": assignment_changes(result, alternative, set(result["pia_icao"])),
        "catalogue": assignment_changes(result, alternative, catalogue),
    }
    metrics["thresholds"] = {}
    for threshold in (12, 13, 14, 16, 18, 20):
        r = baseline
        if threshold != Policy().minimum_score:
            varied = solver.resolve(Policy(minimum_score=threshold), equipment)
            r = report(varied, catalogue, flown)
        metrics["thresholds"][str(threshold)] = {
            k: r[k]
            for k in (
                "catalogue_predicted",
                "non_graph_references",
                "original_groundcontrol",
            )
        }
    return metrics


def flight_calendar(
    departures: set[date],
    manifest: dict,
    *,
    since: date | None = None,
    as_of: date | None = None,
) -> dict:
    """Distinguish input partitions from dates with an eligible departure.

    A file can be empty, or filtering by address or landing date can remove
    every flight on a date. A row's departure date may also differ from
    its partition date. Keep the original cache manifest unchanged.
    """
    result = {
        "departure_dates": len(departures),
        "first_departure": str(min(departures)) if departures else None,
        "last_departure": str(max(departures)) if departures else None,
    }
    if not {"first", "last", "missing_days"} <= manifest.keys():
        return result
    start = max(date.fromisoformat(manifest["first"]), since or date.min)
    end = min(date.fromisoformat(manifest["last"]), as_of or date.max)
    dates = {start + timedelta(days=i) for i in range((end - start).days + 1)}
    missing = {date.fromisoformat(d) for d in manifest["missing_days"]}
    files = dates - missing
    return {
        **result,
        "file_dates_in_window": len(files),
        "missing_files_in_window": sorted(map(str, dates & missing)),
        "file_dates_without_departures": sorted(map(str, files - departures)),
        "departure_dates_without_file": sorted(map(str, departures - files)),
    }


def _add_histories(
    solver: IdentitySolver,
    prepared: Path,
    as_of: date | None,
    rows: int,
    exclude: set[str] | None = None,
    *,
    since: date | None = None,
    departure_dates: set[date] | None = None,
) -> int:
    """Scan complete ordinary timelines, optionally removing whole aircraft."""
    omitted = sorted(exclude or ())
    for i, batch in enumerate(batches(prepared), 1):
        batch = flight_window(batch, as_of, since)
        if omitted:
            batch = batch.filter(~pl.col("icao").is_in(omitted))
        solver.add_batch(batch)
        if departure_dates is not None:
            departure_dates.update(batch["takeoff_time"].dt.date().unique())
        rows += batch.height
        print(f"Scanned {i} batches, {rows:,} flights", flush=True)
    return rows


def evaluate(
    prepared: Path,
    output: Path,
    callsigns: Path | None = None,
    plans: Path | None = None,
    profiles: Path | None = None,
    trace_root: Path | None = None,
    *,
    profile_cache: Path | None = None,
    hide_callsigns: bool = False,
    service_callsigns_only: bool = False,
    check_plans: Path | None = None,
    check_callsigns: Path | None = None,
    filing_links: Path | None = None,
    aircraft_types: Path | None = None,
    altitudes: Path | None = None,
    lower_altitudes: Path | None = None,
    handoff_traces: Path | None = None,
    history_model: Path | None = None,
    signatures: Path | None = None,
    as_of: date | None = None,
    since: date | None = None,
    dated_registrations: bool = False,
    aircraft_register: Path | None = None,
    skip_sensitivity: bool = False,
    check_absence: bool = False,
):
    masked = hide_callsigns or service_callsigns_only
    if hide_callsigns and service_callsigns_only:
        raise ValueError("Choose only one callsign mask")
    if service_callsigns_only and handoff_traces:
        raise ValueError("Raw handoff traces can expose masked registrations")
    if check_absence and not masked:
        raise ValueError("Missing-history checks require a callsign-hidden run")
    if profile_cache and not trace_root:
        raise ValueError("A daily profile cache requires a local trace root")
    if (plans or filing_links or aircraft_types) and check_plans:
        raise ValueError("Cannot measure agreement on plans supplied to inference")
    if aircraft_types and (as_of or since):
        raise ValueError("Precomputed aircraft types require the full flight window")
    if aircraft_types and not aircraft_register:
        raise ValueError("Aircraft type reports require an aircraft register")
    if check_callsigns and not masked:
        raise ValueError("Callsign checks require a callsign-hidden run")
    if lower_altitudes and not altitudes:
        raise ValueError("Lower-altitude comparisons require cruise measurements")
    if since and as_of and since > as_of:
        raise ValueError("The first day cannot be later than the last day")
    if since and filing_links:
        raise ValueError("A filing link can rely on flights before the window")
    if (as_of or since) and profiles:
        raise ValueError(
            "Precomputed profiles have no dates. Use trace_root for a bounded run"
        )
    catalogue = set(pl.read_csv(CATALOGUE)["icao"])
    pia = pl.read_parquet(prepared / "pia.parquet")
    pia = flight_window(pia, as_of, since)
    original_flights = pia
    if masked:
        if callsigns or plans or filing_links or aircraft_types:
            raise ValueError(
                "Do not supply identity observations in the masked-callsign benchmark"
            )
        pia = (
            _service_only(pia)
            if service_callsigns_only
            else pia.with_columns(pl.lit("").alias("callsign"))
        )
    flown = set(pia["icao"])
    extra = read_observations(callsigns, as_of, since)
    if service_callsigns_only and check_callsigns:
        extra = _service_only(read_observations(check_callsigns, as_of, since)).filter(
            pl.col("callsign") != ""
        )
    registrations = read_observations(plans, as_of, since)
    if (
        since
        and registrations is not None
        and "via_route" in registrations
        and registrations["via_route"].any()
    ):
        raise ValueError(
            "Use direct registrations without route matches for a bounded start"
        )
    register = read_register(aircraft_register, as_of) if aircraft_register else None
    weights = model_digests(history_model, signatures)
    build_solver = partial(
        IdentitySolver,
        pia,
        excluded_icaos=catalogue,
        missing_flight_days=missing_flight_days(prepared),
        callsign_observations=extra,
        registration_observations=registrations,
        aircraft_register=register,
        filing_links=read_observations(filing_links, as_of, since),
        aircraft_types=read_observations(aircraft_types, as_of, since),
        altitude_observations=read_observations(altitudes, as_of, since),
        lower_altitude_observations=read_observations(lower_altitudes, as_of, since),
        handoff_traces=handoff_traces,
        history_model=load_model(history_model, signatures, as_of=as_of, since=since),
    )
    solver = build_solver()
    if masked and solver.targets:
        raise ValueError("A registration survived callsign masking")
    if not check_absence:
        del build_solver
    departure_dates = set(pia["takeoff_time"].dt.date().unique())
    rows = _add_histories(
        solver, prepared, as_of, len(pia), since=since, departure_dates=departure_dates
    )
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    if trace_root is not None:
        equipment = collect_profiles(
            solver, prepared, trace_root, as_of, profile_cache, since=since
        )
        profiles = output / "profiles.parquet"
        write_profiles(equipment, profiles)
    else:
        equipment = read_profiles(profiles) if profiles else {}
    result = solver.resolve(profiles=equipment)
    metrics = report(result, catalogue, flown)
    if not skip_sensitivity:
        metrics.update(
            policy_checks(solver, equipment, result, catalogue, flown, metrics)
        )
        metrics["change_audit"] = audit_changes(prepared, result, as_of, since=since)
    metrics["interval_audit"] = audit_intervals(prepared, result, as_of, since=since)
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
    overlaps = changes = None
    if handoff_traces is not None:
        sources = (
            result,
            solver.index.aliases,
            solver.overlap_histories,
            solver.targets,
            handoff_traces,
        )
        overlaps = solver.overlap_links(result)
        overlaps.write_csv(output / "overlap_links.csv")
        handoffs = overlaps.filter(pl.col("reason") == "observed_handoffs").select(
            "pia_icao", "registered_icao", "overlaps", "observed_changes"
        )
        handoffs.write_csv(output / "observed_handoffs.csv")
        metrics["observed_handoffs_outside_assignments"] = len(handoffs)
        joined = handoff_days(*sources)
        joined.write_csv(output / "handoff_days.csv")
        metrics["handoff_address_days"] = len(joined)
        metrics["additional_addresses_with_handoff_days"] = len(
            set(joined["pia_icao"]) - set(overlaps["pia_icao"])
        )
    if dated_registrations or aircraft_register:
        ordinary = pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
        ordinary = flight_window(ordinary, as_of, since)
        raw_claims = unresolved_observations(
            pia, result, excluded_icaos=catalogue, callsigns=extra, plans=registrations
        )
        raw_claims.write_csv(output / "unresolved_observations.csv")
        reports = registration_reports(
            pia,
            ordinary,
            result,
            excluded_icaos=catalogue,
            callsigns=extra,
            plans=registrations,
        )
        write_registration_days(output, reports.days, catalogue, as_of)
        if register is not None:
            changes = same_airframe(reports.days, result, register).with_columns(
                source=pl.lit("dated_registrations")
            )
            named = (
                same_airframe(reports.named_departures, result, register)
                .join(changes.select("pia_icao"), on="pia_icao", how="anti")
                .with_columns(source=pl.lit("named_departures"))
            )
            changes = pl.concat([changes, named]).sort("pia_icao")
            if handoff_traces is not None and not hide_callsigns:
                transfers = linked_transfers(
                    solver.index,
                    solver.evidence,
                    result,
                    register,
                    ordinary,
                    handoff_traces,
                ).with_columns(source=pl.lit("linked_histories"))
                changes = pl.concat([changes, transfers]).sort("pia_icao")
            changes.write_csv(output / "registration_changes.csv")
            metrics["same_airframe_outside_assignments"] = len(changes)
    metrics["catalogue_identity_evidence"] = identity_report(
        diagnostics, overlaps, changes
    )
    diagnostics = solver.conservative_selection(diagnostics)
    identities = solver.with_registered_serials(identity_matches(diagnostics, overlaps))
    disputed = solver.registration_exclusions(identities, diagnostics=diagnostics)
    diagnostics = solver.with_registered_serials(diagnostics).with_columns(
        registration_exclusion=pl.col("pia_icao").replace_strict(
            disputed, default=None, return_dtype=pl.String
        )
    )
    uncontested = identities.filter(~pl.col("pia_icao").is_in(sorted(disputed)))
    metrics["coverage_by_population"] = coverage_by_population(
        diagnostics, identities, uncontested
    )
    uncontested.write_csv(output / "uncontested.csv")
    identities.write_csv(output / "identities.csv")
    catalogue_ids = identities.filter("in_catalogue")
    metrics["conservative_identities"] = {
        "catalogue_matches": len(catalogue_ids),
        "catalogue_coverage": len(catalogue_ids) / len(catalogue)
        if catalogue
        else None,
        "catalogue_matches_with_flights": len(set(catalogue_ids["pia_icao"]) & flown),
        "distinct_targets": catalogue_ids["predicted_icao"].n_unique(),
        "overlapping_flight_records": len(
            catalogue_ids.filter(~pl.col("timeline_compatible"))
        ),
    }
    included = diagnostics.filter("in_catalogue")
    conservative = included.filter("conservative")
    metrics["conservative_selection"] = {
        "catalogue_assignments": len(conservative),
        "distinct_targets": conservative["predicted_icao"].n_unique(),
        "catalogue_assignments_with_flights": conservative.filter(
            pl.col("flight_count") > 0
        ).height,
        "catalogue_coverage": len(conservative) / len(catalogue) if catalogue else None,
        "catalogue_flight_rows": conservative["flight_count"].sum(),
        "catalogue_exclusions": dict(
            Counter(included["conservative_exclusion"].drop_nulls())
        ),
    }
    diagnostics.write_csv(output / "diagnostics.csv")
    for selection in ("accepted", "conservative"):
        diagnostics.filter(selection).select(
            "pia_icao",
            "predicted_icao",
            "reason",
            "in_catalogue",
            "scope_start",
            "scope_end",
            "registered_serials",
        ).write_csv(output / f"{selection}.csv")
    withheld = read_observations(check_plans, as_of, since)
    # In the normal solve the sources can also be inputs. Keep that
    # comparison distinct from the blind benchmark below.
    comparison_plans = withheld if withheld is not None else registrations
    evaluated = included.filter("accepted")
    truth, rejected = reference_targets(
        result, catalogue, comparison_plans, flown, solver.excluded
    )
    metrics["reference_comparison"] = {
        "pia_callsigns_hidden": hide_callsigns,
        "service_callsigns_only": service_callsigns_only,
        "plans_supplied_to_solver": plans is not None,
        **reference_report(evaluated, truth, rejected, ordinary=solver.seen),
    }
    if withheld is not None:
        metrics["withheld_plans"] = compare_plans(result, withheld, catalogue)
    # Keep the broader comparison set the same across full and blind
    # runs. Include single-day reports and any conflicting labels without
    # consulting the predictions. Only the masked runs withheld these IDs.
    broadcasts = read_observations(check_callsigns, as_of, since) if masked else extra
    transmissions = _transmitted_registrations(
        original_flights, broadcasts, catalogue, solver.excluded
    )
    combined, disputed_references = _reference_groups(
        result,
        catalogue,
        comparison_plans,
        flown,
        solver.excluded,
        transmissions=transmissions,
    )
    conflicts = len(disputed_references)
    comparison = reference_report(evaluated, combined, conflicts, ordinary=solver.seen)
    # Score the smaller export against exactly the same labels and conflicts.
    # Derive its membership without using either set of references.
    selected = dict(conservative.select("pia_icao", "predicted_icao").iter_rows())
    metrics["conservative_selection"]["reference_comparison"] = agreement(
        selected, truth
    )
    broad = "withheld_combined" if masked else "comparison_including_broadcasts"
    metrics["conservative_selection"][broad] = agreement(selected, combined)
    identity_map = dict(catalogue_ids.select("pia_icao", "predicted_icao").iter_rows())
    metrics["conservative_identities"]["reference_comparison"] = agreement(
        identity_map, truth
    )
    metrics["conservative_identities"][broad] = agreement(identity_map, combined)
    checked = uncontested.filter("in_catalogue")
    checked_map = dict(checked.select("pia_icao", "predicted_icao").iter_rows())
    if not skip_sensitivity:
        metrics["weak_evidence_sensitivity"] = weak_evidence_sensitivity(
            diagnostics, checked_map, combined
        )
    usable = checked.filter("timeline_compatible")
    usable_map = dict(usable.select("pia_icao", "predicted_icao").iter_rows())
    reused = checked.filter(pl.col("registered_serials") > 1)
    detail = reference_report(checked, combined, conflicts, ordinary=solver.seen)
    metrics["uncontested_identities"] = {
        "catalogue_matches": len(checked),
        # Include addresses with identity evidence even when overlapping
        # flight records make a timeline unusable. Never count these as
        # flights that are safe to splice into the ordinary history.
        "activity": activity_report(
            included.with_columns(
                accepted=pl.col("pia_icao").is_in(sorted(checked_map))
            )
        ),
        "unresolved_by_reason": unresolved_by_reason(diagnostics, checked),
        "overlapping_flight_records": len(checked) - len(usable),
        "registered_serials": {
            "unknown": checked["registered_serials"].null_count(),
            "multiple": len(reused),
            "targets_with_multiple": reused["predicted_icao"].n_unique(),
            "timelines_with_multiple": reused["timeline_compatible"].sum(),
        },
        "catalogue_exclusions": dict(
            Counter(reason for i, reason in disputed.items() if i in catalogue)
        ),
        "reference_comparison": agreement(checked_map, truth),
        broad: detail["addresses"],
        "expanded_reference_detail": detail,
        "timelines": {
            "catalogue_matches": len(usable),
            "catalogue_flight_rows": included.filter(
                pl.col("pia_icao").is_in(sorted(usable_map))
            )["flight_count"].sum(),
            "reference_comparison": agreement(usable_map, truth),
            broad: agreement(usable_map, combined),
        },
    }
    selections = {
        "accepted": dict(evaluated.select("pia_icao", "predicted_icao").iter_rows()),
        "conservative": selected,
        "identities": identity_map,
        "uncontested": checked_map,
        "uncontested_timelines": usable_map,
    }
    metrics["reference_sensitivity"] = {
        name: reference_sensitivity(rows, combined, disputed_references)
        for name, rows in selections.items()
    }
    metrics["comparison_by_reference_days"] = comparison_by_reference_days(
        combined, transmissions, comparison_plans, selections
    )
    if not masked:
        metrics["comparison_including_broadcasts"] = comparison
    else:
        metrics["withheld_callsigns"] = _compare_transmissions(result, transmissions)
        metrics["withheld_combined"] = comparison
        metrics["blind_controls"] = blind_controls(
            solver, result, equipment, catalogue, withheld
        )
        field = "accepted_with_reference_forbidden"
        metrics["withheld_combined"][field] = (
            metrics["blind_controls"][field]
            if combined == truth
            else _fallback_count(solver, equipment, combined)
        )
    manifest = json.loads((prepared / "manifest.json").read_text())
    metrics.update(
        {
            "flight_rows": rows,
            "flight_calendar": flight_calendar(
                departure_dates, manifest, since=since, as_of=as_of
            ),
            "ordinary_icaos": len(solver.seen),
            "callsign_input": str(callsigns) if callsigns else None,
            "flight_cache": {k: v for k, v in manifest.items() if k != "input_files"},
            "plan_input": str(plans) if plans else None,
            "filing_links": str(filing_links) if filing_links else None,
            "aircraft_types": str(aircraft_types) if aircraft_types else None,
            "altitudes": str(altitudes) if altitudes else None,
            "lower_altitudes": str(lower_altitudes) if lower_altitudes else None,
            "handoff_traces": str(handoff_traces) if handoff_traces else None,
            "aircraft_register": str(aircraft_register) if aircraft_register else None,
            "history_model": str(history_model) if history_model else None,
            "model_sha256": weights,
            "signatures": str(signatures) if signatures else None,
            "plan_comparison": str(check_plans) if check_plans else None,
            "callsign_comparison": str(check_callsigns) if check_callsigns else None,
            "as_of": str(as_of) if as_of else None,
            "since": str(since) if since else None,
            "pia_callsigns_hidden": hide_callsigns,
            "service_callsigns_only": service_callsigns_only,
            "profile_cache": str(profile_cache) if profile_cache else None,
            "profile_input": str(profiles) if profiles else None,
            "profiles": len(equipment),
            "policy": vars(Policy()),
            "known_mappings_supplied": 0,
        }
    )
    if check_absence:
        # Do this only after writing the normal predictions. No reference
        # label determines which candidates get scanned or profiled above.
        seen = solver.seen
        del solver
        # The union of reference sources can add labels and disqualify
        # conflicting ones. Keep the original control population intact.
        trials = {}
        for group, labels in (
            ("blind_controls", truth),
            ("withheld_combined", combined),
        ):
            targets = set(labels.values())
            removed = frozenset(targets & seen)
            if removed not in trials:
                predictions, remaining = result, rows
                if removed:
                    reduced = build_solver()
                    remaining = _add_histories(
                        reduced, prepared, as_of, len(pia), targets, since=since
                    )
                    background = (
                        collect_profiles(
                            reduced,
                            prepared,
                            trace_root,
                            as_of,
                            profile_cache,
                            since=since,
                        )
                        if trace_root
                        else {k: v for k, v in equipment.items() if k not in targets}
                    )
                    predictions = reduced.resolve(profiles=background)
                    if targets & reduced.seen:
                        raise ValueError("A withheld target survived the history scan")
                    del reduced
                trials[removed] = predictions.filter("accepted"), rows - remaining
            assigned, deleted = trials[removed]
            if targets & set(assigned["predicted_icao"]):
                raise ValueError("A withheld target survived the missing-history check")
            substitutes = assigned.filter(pl.col("pia_icao").is_in(sorted(labels)))
            metrics[group]["without_reference_histories"] = {
                "labelled": len(labels),
                "targets_removed": len(removed),
                "flight_rows_removed": deleted,
                "assigned": len(substitutes),
                "by_method": dict(Counter(substitutes["reason"])),
                "compared_to_original": substitution_counts(evaluated, substitutes),
            }
    summary = json.dumps(metrics, indent=2, sort_keys=True)
    (output / "metrics.json").write_text(summary + "\n")
    print(summary)
    return metrics


def study_defaults(args: argparse.Namespace) -> None:
    """Expand a prepared local study without guessing any raw-data paths.

    Route matches depend on the whole window. A bounded run must have
    rederived those matches at its own cutoff. Direct observations are
    date-filtered at read time.
    """
    files = study_files(args.study, args.as_of, args.since)
    args.prepared = files.prepared
    args.history_model = args.history_model or DEFAULT_MODEL
    args.signatures = args.signatures or files.measurements
    args.altitudes = args.altitudes or args.signatures / "altitudes.parquet"
    args.lower_altitudes = (
        args.lower_altitudes or args.signatures / "lower_altitudes.parquet"
    )
    # Service-ID matching may trigger confirmation on a raw track that
    # contains the registration. Keep such checks out of this benchmark.
    if not args.service_callsigns_only:
        args.handoff_traces = args.handoff_traces or args.trace_root
    if args.hide_callsigns or args.service_callsigns_only:
        args.check_plans = args.check_plans or files.direct
        args.check_callsigns = args.check_callsigns or files.callsigns
        return
    args.callsigns = args.callsigns or files.callsigns
    if not args.check_plans and not args.plans:
        args.plans = files.plans
        args.filing_links = args.filing_links or files.filing_links
        if args.aircraft_register:
            args.aircraft_types = args.aircraft_types or files.aircraft_types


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
    source.add_argument(
        "--study",
        type=Path,
        help="Use prepared flights, measurements, tracked signals and the bundled "
        "model. Supply --trace-root and --aircraft-register for raw checks.",
    )
    parser.add_argument(
        "--start", type=date.fromisoformat, help="First flight cache day (inclusive)"
    )
    parser.add_argument(
        "--end", type=date.fromisoformat, help="Last flight cache day (inclusive)"
    )
    parser.add_argument(
        "--since",
        type=date.fromisoformat,
        help="First UTC day of departures and dated observations. With --study, "
        "use direct registrations only. Training and the FAA register are unchanged.",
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
        "--aircraft-types",
        type=Path,
        help="Use scan_types.py reports with a local aircraft register in a full-window run",
    )
    parser.add_argument(
        "--filing-links",
        type=Path,
        help="Optional independently corroborated address changes from scan_plans.py",
    )
    parser.add_argument(
        "--altitudes",
        type=Path,
        help="Optional daily cruise offsets from scan_signatures.py",
    )
    parser.add_argument(
        "--lower-altitudes",
        type=Path,
        help="Separate daily measurements below 27,000 feet from scan_signatures.py",
    )
    parser.add_argument(
        "--history-model",
        type=Path,
        help="Optional local model fitted by train_history.py",
    )
    parser.add_argument(
        "--signatures",
        type=Path,
        help="Directory from scan_signatures.py for a model trained with measurements",
    )
    mask = parser.add_mutually_exclusive_group()
    mask.add_argument(
        "--hide-callsigns",
        action="store_true",
        help="Mask all PIA callsigns for a separate history-only benchmark",
    )
    mask.add_argument(
        "--service-callsigns-only",
        action="store_true",
        help="Keep only service flight numbers from PIA flights and --check-callsigns. "
        "Withhold all filings and disable raw handoff checks",
    )
    parser.add_argument(
        "--check-absence",
        action="store_true",
        help="Remove reference histories and rerun each distinct masked control "
        "with and without hidden callsign labels",
    )
    parser.add_argument(
        "--check-callsigns",
        type=Path,
        help="Compare hidden flight and ADS-B registrations after a masked run",
    )
    parser.add_argument(
        "--handoff-traces",
        type=Path,
        help="Verify mid-flight transitions in local readsb traces and report overlaps separately",
    )
    parser.add_argument(
        "--dated-registrations",
        action="store_true",
        help="Report supported UTC days separately for registration and timing conflicts",
    )
    parser.add_argument(
        "--aircraft-register",
        type=Path,
        help="Use a local OpenAirframes FAA CSV for dated certificate checks and an airframe report",
    )
    parser.add_argument(
        "--skip-sensitivity",
        action="store_true",
        help="Skip alternative policy runs while retaining interval audits and reference checks",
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
    parser.add_argument(
        "--profile-cache",
        type=Path,
        help="Reuse daily samples in this Parquet file for an unchanged --trace-root",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.study:
        study_defaults(args)
    masked = args.hide_callsigns or args.service_callsigns_only
    if masked and (
        args.callsigns or args.plans or args.filing_links or args.aircraft_types
    ):
        parser.error(
            "Calls masked for evaluation cannot be combined with identity observations"
        )
    if args.service_callsigns_only and args.handoff_traces:
        parser.error("--service-callsigns-only cannot use --handoff-traces")
    if args.check_callsigns and not masked:
        parser.error("--check-callsigns requires a masked run")
    if args.check_absence and not masked:
        parser.error("--check-absence requires a masked run")
    if args.filing_links and args.check_plans:
        parser.error("--filing-links cannot be combined with --check-plans")
    if args.aircraft_types and (args.check_plans or args.since or args.as_of):
        parser.error(
            "--aircraft-types cannot be combined with --check-plans, --since or --as-of"
        )
    if args.aircraft_types and not args.aircraft_register:
        parser.error("--aircraft-types requires --aircraft-register")
    if args.since and args.as_of and args.since > args.as_of:
        parser.error("--since cannot be later than --as-of")
    if args.since and args.filing_links:
        parser.error("--since cannot use precomputed filing links")
    if (args.as_of or args.since) and args.profiles:
        parser.error(
            "A bounded run requires dated inputs. Use --trace-root instead of --profiles"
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
        profile_cache=args.profile_cache,
        hide_callsigns=args.hide_callsigns,
        service_callsigns_only=args.service_callsigns_only,
        check_plans=args.check_plans,
        check_callsigns=args.check_callsigns,
        filing_links=args.filing_links,
        aircraft_types=args.aircraft_types,
        altitudes=args.altitudes,
        lower_altitudes=args.lower_altitudes,
        handoff_traces=args.handoff_traces,
        history_model=args.history_model,
        signatures=args.signatures,
        as_of=args.as_of,
        since=args.since,
        dated_registrations=args.dated_registrations,
        aircraft_register=args.aircraft_register,
        skip_sensitivity=args.skip_sensitivity,
        check_absence=args.check_absence,
    )


if __name__ == "__main__":
    main()
