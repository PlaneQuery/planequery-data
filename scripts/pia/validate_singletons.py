"""Test the single-flight certificate rule on ordinary flights.

Remove the entire source address from the ordinary population. Use only
the transmitted flight ID to name the aircraft and test it against the
register, all competing broadcasters and the remaining ordinary addresses.
The expected address is the one actually recorded on the flight. A success
does not verify a PIA or prove that this was the legal registration.
"""

import argparse
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.airframes import read_register
from pia.history import canonical_flights, histories, prepare_history
from pia.local import CATALOGUE, prepared_parts
from pia.registration_days import certificate_broadcasts, transmitted_registrations

COLUMNS = ("icao", "callsign", "category", "takeoff_time", "landing_time")


def population(parts):
    """Read complete aircraft histories and retain only one-flight queries."""
    seen = set()
    unique = []
    broadcasters = []
    for frame in parts:
        rows = canonical_flights(frame.select(COLUMNS)).with_columns(
            pl.col("callsign").str.strip_chars().str.to_uppercase()
        )
        names = set(rows["icao"].unique())
        if names & seen:
            raise ValueError("An ordinary history spans several parts")
        seen.update(names)
        unique.append(rows.filter(pl.col("icao").is_unique()))
        broadcasters.append(
            rows.filter(pl.col("callsign").str.starts_with("N"))
            .select("icao", "callsign")
            .unique()
        )
    return pl.concat(unique), pl.concat(broadcasters), seen


def validate(parts, register, excluded):
    flights, users, seen = population(parts)
    if seen & excluded:
        raise ValueError("Ordinary addresses include an alias")
    # Never pass the expected addresses to the certificate check.
    labels = {f"masked{k}": code for k, code in enumerate(flights["icao"])}
    masked = flights.with_columns(pl.Series("icao", list(labels), dtype=pl.String))
    aliases = {h.icao: h for h in histories(prepare_history(masked))}
    claims = transmitted_registrations(masked, None, set(labels), excluded)
    pairs = certificate_broadcasts(
        aliases, claims, register, single_flights=set(labels)
    )
    counts = dict(users.group_by("callsign").len().iter_rows())
    assigned = correct = shared = occupied = 0
    for i, j in pairs:
        # For a registration flight ID its only user must be the masked
        # source. An unmasked namesake can veto even a single broadcast.
        if counts[aliases[i].flights[0].callsign] != 1:
            shared += 1
            continue
        if j in seen and j != labels[i]:
            occupied += 1
            continue
        assigned += 1
        correct += j == labels[i]
    return {
        "ordinary": len(seen),
        "single_flight": len(labels),
        "named": len(claims),
        "certificate": len(pairs),
        "other_broadcaster": shared,
        "ordinary_present": occupied,
        "assigned": assigned,
        "correct": correct,
        "precision": correct / assigned if assigned else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--aircraft-register", type=Path, required=True)
    args = parser.parse_args()
    excluded = set(pl.read_csv(CATALOGUE)["icao"])
    excluded.update(
        pl.read_parquet(args.prepared / "pia.parquet", columns=["icao"])["icao"]
    )
    result = validate(
        (
            pl.read_parquet(path, columns=COLUMNS)
            for path in prepared_parts(args.prepared)
        ),
        read_register(args.aircraft_register),
        excluded,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
