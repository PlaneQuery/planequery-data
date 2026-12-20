"""Check for spurious ADS-R addresses without changing any assignments."""

import argparse
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from random import Random

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data_engineering.adsb.partitions import icao_bucket
from pia.local import CATALOGUE
from pia.rebroadcasts import (
    ADDRESS_FIELDS,
    RebroadcastAudit,
    matches,
    neighbors,
    tracks,
)


class Controls:
    """Compare the same positions to the neighbours of a random bit flip.

    These control aircraft differ from the observed address by *two* bits.
    Count a whole address-day as a hit even if only one point agrees. This
    tests accidental proximity, not the accuracy of assigning aircraft.
    """

    def __init__(self, seed: int):
        self.seed = seed
        self.rng = Random(seed)
        self.totals = Counter()

    def candidates(self, active: set[str], aliases: set[str]) -> dict[str, set[str]]:
        result = {}
        for i in sorted(active):
            choices = list(neighbors(i))
            if choices:
                result[i] = set(neighbors(self.rng.choice(choices))) - aliases
        return result

    def check(self, reports: pl.DataFrame, ordinary: pl.DataFrame, pairs: dict):
        sources = tracks(ordinary)
        for i, points in tracks(reports).items():
            self.totals["address_days"] += 1
            found = pairs.get(i, set()) & sources.keys()
            if not found:
                continue
            self.totals["days_with_controls"] += 1
            self.totals["comparisons"] += len(found)
            self.totals["days_with_any_match"] += any(
                matches(points, sources[j]) for j in found
            )


def scan(
    canonical_root: Path,
    output: Path,
    aliases: set[str],
    *,
    control_seed: int | None = None,
    as_of: date | None = None,
):
    audit = RebroadcastAudit()
    control = None if control_seed is None else Controls(control_seed)
    bucket = icao_bucket("a00000")
    days = set()
    for path in sorted(
        canonical_root.glob(f"year=*/month=*/day=*/icao_bucket={bucket}/data.parquet")
    ):
        d = date(*(int(part.split("=")[1]) for part in path.parts[-5:-2]))
        if as_of is not None and d > as_of:
            continue
        if d in days:
            raise ValueError(f"Duplicate canonical partition for {d}")
        days.add(d)
        source = pl.scan_parquet(path, hive_partitioning=False)
        reports = (
            source.filter(pl.col("icao").is_in(sorted(aliases)))
            .select(*ADDRESS_FIELDS, "type")
            .collect(engine="streaming")
        )
        shifted = control.candidates(set(reports["icao"]), aliases) if control else {}
        # Respect UTC date boundaries even if adjacent files share trace points.
        same_day = pl.col("time").dt.date() == d
        reports = reports.filter(same_day)
        relayed = reports.filter(pl.col("type") == "adsr_icao")
        candidates = {j for i in set(relayed["icao"]) for j in neighbors(i)} - aliases
        candidates.update(j for choices in shifted.values() for j in choices)
        if candidates:
            ordinary = (
                source.filter(pl.col("icao").is_in(sorted(candidates)), same_day)
                .select(ADDRESS_FIELDS)
                .collect(engine="streaming")
            )
        else:
            ordinary = reports.select(ADDRESS_FIELDS).clear()
        audit.add(reports, ordinary)
        if control:
            control.check(reports, ordinary, shifted)
        if len(days) == 1 or len(days) % 25 == 0:
            print(
                f"Checked {len(days)} partitions through {d}",
                file=sys.stderr,
                flush=True,
            )
    if not days:
        raise ValueError(f"No local US canonical partitions under {canonical_root}")
    write_results(output, days, audit, control)


def write_results(output: Path, days: set[date], audit: RebroadcastAudit, control):
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = audit.results()
    rows.write_parquet(output / "rebroadcasts.parquet")
    info = {
        "days": len(days),
        "first": str(min(days)),
        "last": str(max(days)),
        "addresses": len(audit.total),
        "with_rebroadcasts": len(audit.relayed),
        "reasons": Counter(rows["reason"]),
    }
    if control:
        info["controls"] = dict(control.totals, seed=control.seed)
    (output / "rebroadcasts.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-root", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--as-of", type=date.fromisoformat)
    parser.add_argument("--control-seed", type=int)
    args = vars(parser.parse_args())
    targets = set(pl.read_csv(CATALOGUE)["icao"])
    targets.update(
        pl.read_parquet(args.pop("prepared") / "pia.parquet", columns=["icao"])["icao"]
    )
    scan(**args, aliases=targets)
