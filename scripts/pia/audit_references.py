"""Separate archived registrations from links inferred from shared flight IDs.

Read only completed, unseeded, full-window evaluations. No labels or
revisions from this audit are passed to inference or to a blind reviewer.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.local import RESOURCES
from pia.registration_days import transmitted_registrations
from scripts.pia.audit_windows import read_run
from scripts.pia.evaluate_local import (
    _filed_targets,
    _reference_groups,
    _references,
    reference_sensitivity,
)
from scripts.pia.local_inventory import prior_records


def provenance(labels, archive, times, controls):
    """Use exact archived matches. Source files can be from different dates."""
    emitted = set(archive.select("pia_icao", "registration").drop_nulls().iter_rows())
    nearby = defaultdict(set)
    for alias, address, call in (
        times.select("pia_icao", "ladd_icao", "callsign").drop_nulls().iter_rows()
    ):
        nearby[alias, address].add(call)
    result = {}
    for alias, address, tail, label in labels.select(
        "icao", "real_icao", "registration", "source"
    ).iter_rows():
        if not address or label not in {"callsign", "groundcontrol"}:
            continue
        if alias in result:
            raise ValueError("More than one historical reference for an alias")
        broadcast = (alias, tail) in emitted
        ids = nearby[alias, address]
        control = address in controls.get(alias, ())
        if label == "groundcontrol":
            kind = "ground_control" if control else "unclassified"
        elif broadcast:
            kind = "broadcast_and_shared" if ids else "broadcast"
        else:
            kind = "shared_only" if ids else "unclassified"
        result[alias] = {
            "historical": address,
            "historical_group": kind,
            "archived_registration": broadcast,
            "matched_ground_control": control,
            "shared_flight_ids": len(ids),
            "longest_shared_id": max(map(len, ids), default=None),
        }
    return result


def usable(flown, excluded, *sources):
    """Union first, then exclude ambiguous claims, including new conflicts."""
    unique, disputed = {}, {}
    for alias in flown:
        claims = set().union(*(s.get(alias, ()) for s in sources))
        if len(claims) == 1 and claims.isdisjoint(excluded):
            unique[alias] = next(iter(claims))
        elif claims:
            disputed[alias] = claims
    return unique, disputed


def policies(historical, controls, original, filed, calls, flown, excluded):
    merged = {i: {v["historical"]} for i, v in historical.items()}
    keep = {
        i: merged[i]
        for i, v in historical.items()
        if v["historical_group"] != "shared_only"
    }
    return {
        "historical": ({i: v["historical"] for i, v in historical.items()}, {}),
        "expanded": usable(flown, excluded, controls, merged, filed, calls),
        "without_shared_only": usable(flown, excluded, controls, keep, filed, calls),
        "original_tables": usable(flown, excluded, original, filed, calls),
    }


def compare(predicted, references, excluded):
    checked = predicted.keys() & references.keys()
    return {
        "labels": len(references),
        "excluded": len(excluded),
        "assigned_excluded": len(predicted.keys() & excluded.keys()),
        "compared": len(checked),
        "agree": sum(predicted[i] == references[i] for i in checked),
        "disagree": sum(predicted[i] != references[i] for i in checked),
    }


def summary(predicted, historical, panels):
    for name, (refs, excluded) in panels.items():
        yield {"comparison": name, **compare(predicted, refs, excluded)}
    for group in sorted({v["historical_group"] for v in historical.values()}):
        subset = {
            i: v["historical"]
            for i, v in historical.items()
            if v["historical_group"] == group
        }
        yield {"comparison": "historical_" + group, **compare(predicted, subset, {})}


def source_rows(catalogue, flown, historical, panels):
    """Show label changes without including the proposed lookup."""
    entries = []
    for alias in sorted(catalogue):
        row = {"pia_icao": alias, "flown": alias in flown, **historical.get(alias, {})}
        for name, (labels, discarded) in panels.items():
            row[name] = labels.get(alias)
            if name != "historical":
                row[name + "_excluded"] = alias in discarded
        entries.append(row)
    return pl.DataFrame(entries, infer_schema_length=None)


def read_labels(study, diag, catalogue, flown):
    signals = study / "tracked-signals"
    registrations = pl.read_parquet(signals / "registrations.parquet")
    calls = pl.read_parquet(signals / "callsigns.parquet")
    records = pl.read_parquet(study / "flight/prepared/pia.parquet")
    excluded = catalogue | set(diag["pia_icao"])
    if set(records["icao"]) & catalogue != flown:
        raise ValueError("Prepared flights differ from the evaluated aliases")
    mappings, _, _, controls = _references(catalogue)
    historical = provenance(
        mappings,
        pl.read_csv(RESOURCES / "pia_broadcast_adsb.csv"),
        pl.read_csv(RESOURCES / "real_and_pia_icao_equal_callsign_close.csv"),
        controls,
    )
    filed = _filed_targets(diag, registrations, catalogue)
    broadcasts = transmitted_registrations(records, calls, catalogue, excluded)
    panels = policies(
        historical,
        controls,
        prior_records(excluded),
        filed,
        broadcasts,
        flown,
        excluded,
    )
    baseline = _reference_groups(
        diag, catalogue, registrations, flown, excluded, transmissions=broadcasts
    )
    if panels["expanded"] != baseline:
        raise ValueError("Could not reconstruct the original reference policy")
    return historical, panels


def run(study: Path, output: Path, compare_runs: list[Path]):
    root = study / "final"
    info, catalogue, flown, chosen = read_run(root)
    diag = pl.read_csv(root / "diagnostics.csv", infer_schema_length=None)
    historical, panels = read_labels(study, diag, catalogue, flown)
    baseline = reference_sensitivity(chosen, *panels["expanded"])
    if baseline != info["reference_sensitivity"]["uncontested"]:
        raise ValueError("Reference counts differ from the original evaluation")
    reports = []
    names = set()
    for folder in [root, *compare_runs]:
        if folder.name in names:
            raise ValueError("Each evaluation needs a distinct folder name")
        names.add(folder.name)
        meta, codes, observed, lookup = read_run(folder)
        if (
            codes != catalogue
            or observed != flown
            or meta.get("as_of")
            or meta.get("since")
            or meta["flight_cache"] != info["flight_cache"]
            or meta["flight_rows"] != info["flight_rows"]
        ):
            raise ValueError("Expected a full-window replay with the same inputs")
        accepted = pl.read_csv(
            folder / "accepted.csv", infer_schema_length=None
        ).filter("in_catalogue")
        raw = dict(accepted.select("pia_icao", "predicted_icao").iter_rows())
        if (
            len(raw) != len(accepted)
            or not catalogue.issuperset(raw)
            or not all(raw.values())
        ):
            raise ValueError("Invalid accepted matches")
        for selection, addresses in [("uncontested", lookup), ("accepted", raw)]:
            for item in summary(addresses, historical, panels):
                reports.append(
                    {
                        "run": folder.name,
                        "selection": selection,
                        "assigned": len(addresses),
                        **item,
                    }
                )
    counts = pl.DataFrame(reports)
    labels = source_rows(catalogue, flown, historical, panels)
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    counts.write_csv(output / "comparisons.csv")
    labels.write_csv(output / "sources.csv")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-runs", nargs="+", type=Path, default=[])
    totals = run(**vars(parser.parse_args()))
    print(
        totals.filter(
            pl.col("run") == "final", pl.col("selection") == "uncontested"
        ).select("comparison", "labels", "compared", "agree", "disagree")
    )
