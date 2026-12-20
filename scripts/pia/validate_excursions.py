"""Test gap filling given an established series and a same-airport rival.

Retain the actual trip times of both jets. Give both the same service and
equipment, even for an unrelated flight. Every boundary gets the benefit of
the doubt on high-altitude truncation. This is a stress test of geography
and timing, conditional on the earlier sequence being right.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from random import Random

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.equipment import Profile
from pia.excursions import sequence_trips
from pia.history import History, histories, prepare_history
from pia.local import prepared_parts
from scripts.pia.validate_sequences import DAY, choose_pairs


def returns(h, hub, start, end):
    """Find non-overlapping trips out of the common airport."""
    first = None
    for k, f in enumerate(h.flights):
        if f.origin == hub:
            first = k
        if f.destination == hub:
            if (
                first is not None
                and 2 <= k - first + 1 <= 6
                and h.starts[first] >= start
                and f.end <= end
            ):
                yield range(first, k + 1)
            first = None


def trial(anchor, rival, start, rng):
    end = start + DAY * 450
    hub = anchor.base
    aliases = defaultdict(list)
    issued = {}
    hidden = set()
    known = {}
    for h in (anchor, rival):
        trips = list(returns(h, hub, start + 30 * DAY, end - 30 * DAY))
        if h is rival:
            if not trips:
                return
            rng.shuffle(trips)
            trips = trips[: rng.randint(1, 3)]
        else:
            trips = [trip for trip in trips if rng.random() < 0.13]
        for trip in trips:
            # Rotate once per leg or keep one address for a two-leg return.
            split = len(trip) > 2 or rng.random() < 0.5
            for k in trip:
                if h is anchor:
                    hidden.add(k)
                i = f"{h is rival}-{k if split else trip.start}"
                call = f"SIM{k + 3000 * (h is rival)}"
                aliases[i].append(h.flights[k]._replace(icao=i, callsign=call))
                issued[i] = h.icao

    ordinary = []
    left = 0
    for k, f in enumerate(anchor.flights):
        if k in hidden:
            left = 0
            continue
        if not start <= f.start <= end:
            ordinary.append(f)
            continue
        if not left:
            left = rng.randint(1, 3)
            key = f"known-{k}" if rng.random() < 0.64 else None
        if key:
            aliases[key].append(f._replace(icao=key, callsign=f"SIM{k}"))
            known[key] = anchor.icao
        else:
            ordinary.append(f)
        left -= 1
    if not ordinary or len(known) < 15:
        return

    profiles = dict.fromkeys(
        [anchor.icao, *aliases], Profile(1, 2, 2, True, True, 550, 41000)
    )
    heights = {f[:3]: (18000, 18000) for i in issued for f in aliases[i]}
    accepted = sequence_trips(
        {anchor.icao: History(ordinary)},
        {i: History(fs) for i, fs in aliases.items()},
        known,
        set(known),
        set(issued),
        {},
        profiles,
        heights,
    )
    errors = sum(issued[i] != r for i, r in accepted.items())
    return Counter(
        trials=1,
        own_aliases=sum(i == anchor.icao for i in issued.values()),
        rival_aliases=sum(i == rival.icao for i in issued.values()),
        accepted=len(accepted),
        correct=len(accepted) - errors,
        wrong=errors,
    )


def validate(prepared, exclude, seed, limit, repeats):
    flights = pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
    excluded = {
        i for path in exclude for i in pl.read_parquet(path, columns=["icao"])["icao"]
    }
    if excluded:
        flights = flights.filter(~pl.col("icao").is_in(sorted(excluded)))
    pairs = choose_pairs(
        flights, seed, limit, leg_range=(140, 1800), categories=("A2", "A3")
    )
    if not pairs:
        raise ValueError("No eligible shared-base jet pairs")
    ids = [i for pair in pairs for i in pair]
    rows = (
        flights.filter(pl.col("icao").is_in(ids))
        .with_columns(callsign=pl.lit(""), ladd=pl.lit(False))
        .collect(engine="streaming")
    )
    day = date.fromisoformat(
        json.loads((prepared / "manifest.json").read_text())["first"]
    )
    start = (day - date(1970, 1, 1)).days * DAY
    total = Counter()
    for offset in range(0, len(pairs), 250):
        part = pairs[offset : offset + 250]
        selected = rows.filter(pl.col("icao").is_in([i for pair in part for i in pair]))
        lookup = {h.icao: h for h in histories(prepare_history(selected))}
        for index, pair in enumerate(part, offset):
            a, b = (lookup[i] for i in pair)
            if (
                not a.valid
                or not b.valid
                or a.base != b.base
                or not a.base
                or a.category != b.category
                or not a.speeds
                or not b.speeds
                or a.speeds[0] < 700
            ):
                continue
            rng = Random(seed + 15731 * index)
            counts = Counter()
            for _ in range(repeats):
                result = trial(a, b, start + rng.randint(60, 460) * DAY, rng)
                if result:
                    counts.update(result)
            if counts:
                total.update(counts)
                total["pairs"] += 1
                total["pairs_assigned"] += bool(counts["accepted"])
                total["pairs_with_error"] += bool(counts["wrong"])
        del lookup
        print(f"Tested {offset + len(part)}/{len(pairs)} pairs", flush=True)
    return {
        "seed": seed,
        "excluded": len(excluded),
        "repeats": repeats,
        "sampled_pairs": len(pairs),
        "overall": total,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=120718)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or args.limit < 1:
        parser.error("limit and repeats must be positive")
    result = validate(args.prepared, args.exclude, args.seed, args.limit, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result["overall"]))


if __name__ == "__main__":
    main()
