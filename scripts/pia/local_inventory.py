"""Count compatible historical records separately from unseeded PIA predictions."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.history import compatible_histories, histories, prepare_history
from pia.local import CATALOGUE, RESOURCES, prepared_parts
from pia.solver import registration_target
from scripts.pia.evaluate_local import audit_intervals


def prior_records(excluded: set[str]) -> dict[str, dict[str, set[str]]]:
    """Use only raw broadcast and ground records. Never import graph predictions."""
    records = defaultdict(lambda: defaultdict(set))
    for file, address, tail, source in (
        ("pia_broadcast_adsb.csv", "pia_icao", "registration", "archived_broadcast"),
        ("groundcontrol_mappings.csv", "PIA ICAO", "Tail Number", "groundcontrol"),
    ):
        for i, reg in (
            pl.read_csv(RESOURCES / file).select(address, tail).drop_nulls().iter_rows()
        ):
            code = registration_target(reg, excluded)
            if code:
                records[i.strip().lower()][code].add(source)
    return records


def supplement(
    prepared: Path,
    result: pl.DataFrame,
    records: dict[str, dict[str, set[str]]],
):
    """Fill eligible gaps only after evaluation. Preserve all original decisions."""
    catalogue = set(result.filter("in_catalogue")["pia_icao"])
    chosen = dict(
        result.filter("accepted").select("pia_icao", "predicted_icao").iter_rows()
    )
    unassigned = result.filter(
        pl.col("in_catalogue")
        & ~pl.col("accepted")
        & pl.col("reason").is_in(
            [
                "weak_evidence",
                "ambiguous",
                "no_candidate",
                "no_input",
                "uncertain_history",
            ]
        )
        & (pl.col("registration_candidates").fill_null(0) == 0)
    )
    extra = {}
    for i, reason, tentative in unassigned.select(
        "pia_icao", "reason", "predicted_icao"
    ).iter_rows():
        candidates = records.get(i, {})
        if len(candidates) != 1:
            continue
        real = next(iter(candidates))
        # This history passed the initial score and margin but lacked
        # independent confirmation. Never replace it with a different lead.
        if reason != "uncertain_history" or tentative == real:
            extra[i] = real

    # Reject a new pairing if its chronology or aircraft category conflicts
    # with the ordinary address or any other alias of the same aircraft.
    targets = set(extra.values())
    groups = {code: [code] for code in targets}
    for i, code in (chosen | extra).items():
        if code in groups:
            groups[code].append(i)
    needed = [i for group in groups.values() for i in group]
    files = [prepared / "pia.parquet", *prepared_parts(prepared)]
    raw = (
        pl.scan_parquet(files, hive_partitioning=False)
        .filter(pl.col("icao").is_in(needed))
        .collect()
    )
    timelines = {h.icao: h for h in histories(prepare_history(raw))}
    blocked = set()
    for group in groups.values():
        present = [timelines[i] for i in group if i in timelines]
        fixed = [h for h in present if h.icao not in extra]
        if any(not h.valid for h in fixed):
            blocked.update(group)
            continue
        eligible = []
        for h in present:
            if h.icao not in extra:
                continue
            if not h.valid or any(
                not compatible_histories(h, anchor) for anchor in fixed
            ):
                blocked.add(h.icao)
            else:
                eligible.append(h)
        # Reject both sides of a conflict between otherwise eligible records.
        for a, b in combinations(eligible, 2):
            if not compatible_histories(a, b):
                blocked.update([a.icao, b.icao])
    additions = {i: r for i, r in extra.items() if i not in blocked}
    assignments = chosen | additions
    rows = []
    for i in sorted(catalogue & assignments.keys()):
        real = assignments[i]
        source = "solver" if i in chosen else "+".join(sorted(records[i][real]))
        conflicts = bool(records.get(i) and set(records[i]) != {real})
        rows.append((i, real, source, conflicts))
    inventory = pl.DataFrame(
        rows,
        schema={
            "pia_icao": pl.String,
            "predicted_icao": pl.String,
            "source": pl.String,
            "record_conflict": pl.Boolean,
        },
        orient="row",
    )
    if {"scope_start", "scope_end"} <= set(result.columns):
        inventory = inventory.join(
            result.select("pia_icao", "scope_start", "scope_end"),
            on="pia_icao",
            how="left",
            maintain_order="left",
            validate="1:1",
        )
    # Include out-of-catalogue assignments when checking physical collisions.
    audit = audit_intervals(
        prepared,
        pl.DataFrame(
            list(assignments.items()),
            schema={"pia_icao": pl.String, "predicted_icao": pl.String},
            orient="row",
        ).with_columns(pl.lit(True).alias("accepted")),
    )
    if audit["targets_with_cross_address_overlap"]:
        raise ValueError(
            "Inventory contains simultaneous flights of different addresses"
        )
    return inventory, {
        "catalogue": len(catalogue),
        "unseeded_predictions": len(catalogue & chosen.keys()),
        "added_prior_records": len(additions),
        "rejected_incompatible_records": len(extra) - len(additions),
        "records_without_alias_flights": len(additions.keys() - timelines.keys()),
        "by_source": dict(Counter(inventory["source"])),
        "predictions_conflicting_with_prior_records": inventory[
            "record_conflict"
        ].sum(),
        "inventory": len(inventory),
        "inventory_coverage": len(inventory) / len(catalogue) if catalogue else None,
        "interval_audit": audit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((args.results / "metrics.json").read_text())
    if metrics["as_of"] or metrics["known_mappings_supplied"]:
        raise ValueError("An undated inventory requires a full unseeded evaluation")
    results = pl.read_csv(args.results / "diagnostics.csv", infer_schema_length=None)
    if set(results.filter("in_catalogue")["pia_icao"]) != set(
        pl.read_csv(CATALOGUE)["icao"]
    ):
        raise ValueError("Results do not match the current catalogue")
    records = prior_records(set(results["pia_icao"]))
    inventory, stats = supplement(args.prepared, results, records)
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    inventory.write_csv(args.output / "inventory.csv")
    summary = json.dumps(stats, indent=2, sort_keys=True)
    (args.output / "inventory.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
