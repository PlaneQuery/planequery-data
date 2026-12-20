"""Check registration claims made by matching callsigns, airports and times.

Hide every selected service flight under an artificial address, including
aircraft with no other flights. Scan local plans with the production parser.
Never pass the original address as a plan observation. A separate run can
remove the ordinary counterparts before either matching or scoring.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from aircraft.registration import n_number_to_icao
from pia.airframes import read_register
from pia.local import CATALOGUE, batches, prepared_parts
from pia.signatures import split_days
from pia.solver import IdentitySolver
from pia.study import DEFAULT_MODEL, load_model
from scripts.pia import masked_benchmark as mb
from scripts.pia.scan_plans import scan


def sample(prepared, services, since):
    """Use all eligible aircraft, preserving unmasked legs on either side."""
    source = pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
    mark = mb._service_legs(services) & (pl.col("landing_time").dt.date() >= since)
    codes = source.filter(mark).select("icao").unique().sort("icao").collect()
    if codes.is_empty():
        raise ValueError("No ordinary flights match the requested services and date")
    aliases = {h: f"masked{i}" for i, h in enumerate(codes["icao"])}
    subjects = (
        source.filter(pl.col("icao").is_in(codes["icao"].implode()))
        .with_columns(pia=mark.fill_null(False))
        .collect(engine="streaming")
    )
    masked = mb.strip_identity(subjects, keep_services=True).with_columns(
        icao=pl.when("pia")
        .then(pl.col("icao").replace_strict(aliases))
        .otherwise(pl.col("icao"))
    )
    labels = codes.select(
        pl.col("icao").replace_strict(aliases).alias("pia_icao"),
        pl.col("icao").alias("real"),
    )
    return masked, labels


def alias_days(masked, labels):
    """Keep only whole UTC days belonging exclusively to a synthetic alias.

    Removing the ordinary flights before splitting could attribute a mixed
    day's measurements to the alias. Allocate with both sides visible first.
    The resulting date ranges are for daily measurements, never for scoring
    flight histories or choosing equipment samples by duration.
    """
    physical = dict(labels.select("pia_icao", "real").iter_rows())
    calendar = (
        masked.select(
            pl.col("icao").replace(physical),
            pl.date_ranges(
                pl.col("takeoff_time").dt.date(),
                pl.col("landing_time").dt.date(),
            ).alias("day"),
        )
        .explode("day", empty_as_null=False)
        .unique()
    )
    day = pl.col("day").cast(pl.Datetime("ms", "UTC"))
    return (
        split_days(calendar, masked, labels)
        .filter(pl.col("icao").is_in(sorted(physical)))
        .select("icao", takeoff_time=day, landing_time=day)
    )


def stage(prepared, folder, masked, labels, *, remove, repeated_only):
    """Make the same ordinary histories visible to the parser and the solver."""
    masked.filter("pia").write_parquet(folder / "pia.parquet")
    if repeated_only:
        # Without ordinary parts, scan_plans uses only two-date route matches.
        return
    parts = folder / "parts"
    parts.mkdir()
    source = prepared_parts(prepared)
    ids = labels["real"].implode()
    for f in source:
        (
            pl.scan_parquet(f, hive_partitioning=False)
            .filter(~pl.col("icao").is_in(ids))
            .sink_parquet(parts / f.name, compression="lz4")
        )
    if not remove:
        masked.filter(~pl.col("pia")).write_parquet(parts / "part=visible.parquet")
    files = sorted(f.name for f in parts.glob("part=*.parquet"))
    (folder / "manifest.json").write_text(json.dumps({"partitions": files}))


def compare(expected, proposals, selected):
    """Count wrong answers, abstentions and corrections separately."""
    if (
        not proposals.keys() <= expected.keys()
        or not selected.keys() <= expected.keys()
    ):
        raise ValueError("Unknown masked aircraft in filing control")

    def count(ids):
        chosen = ids & selected.keys()
        return mb.recovery(
            len(ids), len(chosen), sum(selected[i] == expected[i] for i in chosen)
        )

    errors = {i for i, h in proposals.items() if expected[i] != h}
    return {
        "filed": mb.recovery(
            len(expected), len(proposals), len(proposals) - len(errors)
        ),
        "with_filing": count(proposals.keys()),
        "right_filing": count(proposals.keys() - errors),
        "wrong_filing": count(errors),
        "without_filing": count(expected.keys() - proposals.keys()),
        "all": count(expected.keys()),
    }


def evaluate(args):
    prepared = args.study / "flight" / "prepared"
    measurements = args.study / "measurements"
    masked, labels = sample(prepared, tuple(args.services), args.since)
    expected = dict(labels.iter_rows())
    subjects = set(expected.values())
    catalogue = set(pl.read_csv(CATALOGUE)["icao"])
    excluded = catalogue | set(
        pl.read_parquet(prepared / "pia.parquet", columns=["icao"])["icao"]
    )
    if subjects & excluded:
        raise ValueError("Ordinary flight pool contains a PIA")
    if args.through:
        last = (
            pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
            .select(pl.col("landing_time").dt.date().max())
            .collect()
            .item()
        )
        if args.through < last:
            raise ValueError("The final plan date must include all prepared landings")

    output = args.output
    output.mkdir(exist_ok=True, parents=True, mode=0o700)
    with TemporaryDirectory(dir=output) as tmp:
        stage(
            prepared,
            Path(tmp),
            masked,
            labels,
            remove=args.remove,
            repeated_only=args.repeated_only,
        )
        scan(
            args.raw_root,
            output,
            catalogue,
            args.workers,
            resume=True,
            prepared=Path(tmp),
            as_of=args.through,
            checkpoint_dir=args.checkpoint_dir,
        )

    routes = pl.read_parquet(output / "combined_registrations.parquet").filter(
        "via_route"
    )
    proposals = {
        alias: n_number_to_icao(reg)
        for alias, reg in routes.select("pia_icao", "registration").iter_rows()
    }
    if (
        len(proposals) != len(routes)
        or not proposals.keys() <= expected.keys()
        or not all(proposals.values())
    ):
        raise ValueError("Expected at most one valid route registration for each alias")
    flights = masked.filter("pia")
    measurement_dates = alias_days(masked, labels) if args.remove else masked

    def altitudes(name):
        return mb.masked_altitudes(measurements / name, measurement_dates, labels)

    solver = IdentitySolver(
        flights,
        registration_observations=routes,
        aircraft_register=read_register(args.aircraft_register),
        history_model=load_model(
            args.model, measurements, masked=measurement_dates, labels=labels
        ),
        altitude_observations=altitudes("altitudes.parquet"),
        lower_altitude_observations=altitudes("lower_altitudes.parquet"),
        excluded_icaos=excluded,
    )
    for batch in batches(prepared):
        solver.add_batch(batch.filter(~pl.col("icao").is_in(labels["real"].implode())))
    visible = masked.filter(~pl.col("pia"))
    if not args.remove and not visible.is_empty():
        solver.add_batch(visible)
    profiles = mb.masked_profiles(
        solver, prepared, masked, expected, args.trace_root, args.profile_cache
    )
    if args.remove and subjects.intersection(solver.seen | profiles.keys()):
        raise ValueError("A withheld ordinary history or profile was retained")
    rows = solver.resolve_identities(profiles)
    selected = dict(rows.select("pia_icao", "predicted_icao").iter_rows())
    if len(selected) != len(rows):
        raise ValueError("Duplicate resolved address")
    repeated = set(pl.read_parquet(output / "route_registrations.parquet")["pia_icao"])
    detail = compare(expected, proposals, selected)
    # Equal aggregate counts can hide substitutions between runs. Keep the
    # decisions for each artificial alias so refits can be compared directly.
    rows.sort("pia_icao").write_parquet(output / "lookups.parquet")
    return {
        "since": str(args.since),
        "through": str(args.through) if args.through else None,
        "services": args.services,
        "remove": args.remove,
        "repeated_only": args.repeated_only,
        "masked_flights": len(flights),
        "visible_subjects": 0 if args.remove else visible["icao"].n_unique(),
        "selection_sha256": mb.selection_digest(list(subjects)),
        "by_rule": {
            name: compare(
                {i: expected[i] for i in ids},
                {i: proposals[i] for i in ids},
                {i: selected[i] for i in ids & selected.keys()},
            )
            for name, ids in [
                ("two_days", repeated),
                ("additional", proposals.keys() - repeated),
            ]
            if ids
        },
        **detail,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "raw-root", "trace-root", "aircraft-register", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--profile-cache", type=Path)
    parser.add_argument("--services", nargs="+", required=True)
    parser.add_argument("--since", type=date.fromisoformat, required=True)
    parser.add_argument("--through", type=date.fromisoformat)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--remove", action="store_true", help="Remove every ordinary counterpart"
    )
    parser.add_argument(
        "--repeated-only",
        action="store_true",
        help="Test only matches on two or more UTC dates",
    )
    args = parser.parse_args()
    report = json.dumps(evaluate(args), indent=2, sort_keys=True)
    (args.output / "results.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
