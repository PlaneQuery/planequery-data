"""Look for a PIA interval between two registrations of one aircraft.

The effective date of the change is unknown. Export the aircraft evidence
separately and never turn either ordinary address into an assignment.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.airframes import read_register, successive_registrations
from pia.history import _DAY_MS, History, _distance, compare, histories, prepare_history
from pia.local import prepared_parts
from pia.registration_days import self_identified
from pia.signature_model import SignatureModel
from pia.signatures import read_signatures
from pia.study import DEFAULT_MODEL, study_files

SCHEMA = {
    "pia_icao": pl.String,
    "earlier_icao": pl.String,
    "later_icao": pl.String,
    "last_earlier_day": pl.Date,
    "first_later_day": pl.Date,
    "shared_airports": pl.UInt32,
    "shared_routes": pl.UInt32,
}


def eligible(h: History) -> bool:
    return (
        h.valid
        and not h.stale_timing
        and not h.mixed_categories
        and h.category in {"A1", "A2", "A3", "A7"}
        and len(h.flights) >= 10
        and len(h.airports) >= 5
        and len({t // _DAY_MS for t in h.starts}) >= 5
        and h.speeds is not None
    )


def inside(a: History, old: History, new: History) -> bool:
    return (
        a.category == old.category == new.category
        and 0 < a.starts[0] - old.flights[-1].end <= 120 * _DAY_MS
        and 0 < new.starts[0] - a.flights[-1].end <= 120 * _DAY_MS
    )


def matches(a: History, old: History, new: History):
    """Check both sides of an eligible interval before scoring equipment."""
    if (
        a.base not in (old.base, new.base)
        or not _distance(old.flights[-1], a.flights[0]) <= 100
        or not _distance(a.flights[-1], new.flights[0]) <= 100
    ):
        return None
    routes = a.routes.keys() & (old.routes.keys() | new.routes.keys())
    if len(routes) < 3:
        return None
    evidence = []
    for h in (old, new):
        e = compare(a, h, corroborated_switch=True)
        if (
            not e
            or e.implausible_switch
            or e.stale_timing
            or e.speed_difference > 0.08
            or e.shared_airports < 5
            or not e.shared_routes
        ):
            return None
        evidence.append(e)
    return evidence


def audit(aliases, changes, signatures):
    """Require a unique candidate in both directions. Keep all rivals."""
    pairs = [(x, y) for x, y in changes if self_identified(x) and self_identified(y)]
    tested, options, evidence = 0, [], []
    for a in aliases:
        for old, new in pairs:
            if not inside(a, old, new):
                continue
            tested += 1
            if result := matches(a, old, new):
                options.append((a, old, new))
                evidence.extend(result)
    accepted = []
    if evidence:
        scores = signatures.scores(evidence).reshape(-1, 2)
        for trio, scores_for_pair in zip(options, scores, strict=True):
            if all(score >= 1.5 for score in scores_for_pair):
                accepted.append(trio)
    return tested, accepted


def unique(options):
    aliases = Counter(a.icao for a, _, _ in options)
    targets = Counter(h.icao for _, x, y in options for h in (x, y))
    return [
        (a, x, y)
        for a, x, y in options
        if aliases[a.icao] == targets[x.icao] == targets[y.icao] == 1
    ]


def report(options):
    def day(t):
        return date(1970, 1, 1) + timedelta(days=t // _DAY_MS)

    return pl.DataFrame(
        [
            (
                a.icao,
                x.icao,
                y.icao,
                day(x.flights[-1].end),
                day(y.starts[0]),
                len(a.airports.keys() & (x.airports.keys() | y.airports.keys())),
                len(a.routes.keys() & (x.routes.keys() | y.routes.keys())),
            )
            for a, x, y in unique(options)
        ],
        schema=SCHEMA,
        orient="row",
    ).sort("pia_icao")


def changes_in(prepared, register):
    pairs = successive_registrations(register)
    ids = sorted(pairs.keys() | pairs.values())
    flights = (
        pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
        .filter(pl.col("icao").is_in(ids))
        .collect(engine="streaming")
    )
    seen = {h.icao: h for h in histories(prepare_history(flights)) if eligible(h)}
    return [
        (seen[x], seen[y])
        for y, x in sorted(pairs.items())
        if x in seen
        and y in seen
        and seen[x].category == seen[y].category
        and seen[x].flights[-1].end < seen[y].starts[0]
    ]


def split(h, earlier, omit, token):
    """Hide one end of a history, optionally dropping the adjacent flight."""
    n = len(h.flights)
    length = min(30, n - 10 - omit, max(10, n // 3))
    if length < 10:
        return None
    if earlier:
        kept, hidden = h.flights[: n - length - omit], h.flights[-length:]
    else:
        kept, hidden = h.flights[length + omit :], h.flights[:length]
    remainder = History(kept)
    alias = History([f._replace(icao=token, callsign="", ladd=False) for f in hidden])
    if eligible(remainder) and eligible(alias):
        return remainder, alias
    return None


def validate(changes, measurements, earlier, omit):
    """Compare each masked interval with every eligible pair, including decoys."""
    trials, aliases, labels, days = [], [], [], []
    for index, (x, y) in enumerate(changes):
        source = x if earlier else y
        result = split(source, earlier, omit, f"hidden-{index}")
        if not result:
            trials.append((x, y))
            continue
        kept, a = result
        trials.append((kept, y) if earlier else (x, kept))
        aliases.append(a)
        labels.append((a.icao, source.icao))
        for h in (kept, a):
            days.extend((h.icao, f.start, f.end) for f in h.flights)
    if not aliases:
        raise ValueError("No eligible changes to validate")
    masked = pl.DataFrame(
        days, schema=["icao", "takeoff_time", "landing_time"], orient="row"
    ).with_columns(pl.col("takeoff_time", "landing_time").cast(pl.Datetime("ms")))
    answers = pl.DataFrame(labels, schema=["pia_icao", "real"], orient="row")
    signatures = load_signatures(measurements, masked=masked, labels=answers)
    tested, options = audit(aliases, trials, signatures)
    targets = dict(labels)

    def wrong(trio):
        a, old, new = trio
        return targets[a.icao] != (old if earlier else new).icao

    assigned = unique(options)
    return {
        "cases": len(aliases),
        "comparisons": tested,
        "assigned": len(assigned),
        "errors": sum(map(wrong, assigned)),
        "substitutes": len(unique([t for t in options if wrong(t)])),
    }


def load_signatures(measurements, **mask):
    return SignatureModel.load(
        DEFAULT_MODEL.with_suffix(".signatures.txt"),
        read_signatures(measurements, **mask),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--aircraft-register", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    files = study_files(args.study)
    changes = changes_in(files.prepared, read_register(args.aircraft_register))
    decisions = pl.read_csv(
        args.study / "final/diagnostics.csv", infer_schema_length=None
    )
    unresolved = decisions.filter(
        "in_catalogue",
        ~pl.col("accepted"),
        pl.col("registration_candidates") == 0,
        pl.col("reason").is_in(["weak_evidence", "no_candidate", "ambiguous"]),
    )
    # Include aliases outside the catalogue and previously solved cases
    # when checking for competition. Restrict the report only at the end.
    observations = pl.read_parquet(files.prepared / "pia.parquet")
    aliases = [h for h in histories(prepare_history(observations)) if eligible(h)]
    tested, options = audit(aliases, changes, load_signatures(files.measurements))
    # A registration already assigned to another alias can still prevent
    # a unique match. Never use an occupied address to explain a new alias.
    occupied = set(decisions.filter("accepted")["predicted_icao"])
    links = report(options).filter(
        pl.col("pia_icao").is_in(unresolved["pia_icao"].implode()),
        ~pl.col("earlier_icao").is_in(occupied),
        ~pl.col("later_icao").is_in(occupied),
    )
    counts = {
        "eligible_changes": len(changes),
        "eligible_aliases": len(aliases),
        "unresolved_aliases": len(
            {a.icao for a in aliases} & set(unresolved["pia_icao"])
        ),
        "comparisons": tested,
        "airframes": len(links),
    }
    if args.validate:
        counts["validation"] = {
            name + ("_skip_neighbor" if omit else ""): validate(
                changes, files.measurements, name == "earlier", omit
            )
            for name in ("earlier", "later")
            for omit in (0, 1)
        }
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    links.write_csv(args.output / "airframes.csv")
    summary = json.dumps(counts, indent=2, sort_keys=True)
    (args.output / "metrics.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
