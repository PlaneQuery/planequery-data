"""Export conservative PIA lookups from a prepared study, without evaluation labels."""

import argparse
import sys
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.local import CATALOGUE
from pia.study import DEFAULT_MODEL, load_study


def export_lookups(
    matches: pl.DataFrame, catalogue: set[str], output: Path
) -> pl.DataFrame:
    """Keep aliases outside the catalogue, with the same flag as uncontested.csv."""
    lookups = matches.select(
        "pia_icao",
        "predicted_icao",
        "reason",
        "scope_start",
        "scope_end",
        pl.col("pia_icao").is_in(sorted(catalogue)).alias("in_catalogue"),
        "timeline_compatible",
        "registered_serials",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete, private file even if the caller has a permissive umask.
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        lookups.write_csv(temp_path)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    return lookups


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination CSV")
    parser.add_argument("--trace-root", type=Path, help="Local extracted ADS-B traces")
    parser.add_argument("--profile-cache", type=Path, help="Cache for this trace tree")
    parser.add_argument("--aircraft-register", type=Path, help="Local FAA history CSV")
    parser.add_argument("--history-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--as-of", type=date.fromisoformat, help="Last UTC day")
    parser.add_argument(
        "--since",
        type=date.fromisoformat,
        help="First UTC day. Restricts filings to direct registrations.",
    )
    args = parser.parse_args(argv)
    if args.trace_root and not args.trace_root.is_dir():
        parser.error("--trace-root must be an existing local directory")
    solver, profiles = load_study(
        args.study,
        trace_root=args.trace_root,
        profile_cache=args.profile_cache,
        aircraft_register=args.aircraft_register,
        history_model=args.history_model,
        as_of=args.as_of,
        since=args.since,
    )
    catalogue = set(pl.read_csv(CATALOGUE)["icao"])
    lookups = export_lookups(
        solver.resolve_identities(profiles), catalogue, args.output
    )
    chosen = lookups.filter("in_catalogue")
    total = len(catalogue)
    flown = catalogue.intersection(solver.index.aliases)
    print(f"{len(lookups)} lookups including addresses outside the catalogue")
    print(f"{len(chosen)} / {total} catalogue addresses ({len(chosen) / total:.2%})")
    if flown:
        assigned = len(flown.intersection(chosen["pia_icao"]))
        print(f"{assigned} / {len(flown)} with flights ({assigned / len(flown):.2%})")
    compatible = chosen["timeline_compatible"].sum()
    print(
        f"{compatible} / {len(chosen)} catalogue lookups compatible with one timeline"
    )


if __name__ == "__main__":
    main()
