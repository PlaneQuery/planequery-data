"""Check for different altimeter and altitude settings at a change of address.

Only examine observations recorded under the two addresses. A crew can
select different settings or an aircraft can change radios. Neither a
match nor a difference proves the identity of an aircraft. These results
are for review only and do not enter the solver.
"""

import argparse
import gzip
import json
import re
import sys
import zlib
from bisect import bisect_left
from collections import defaultdict
from datetime import UTC, date, datetime
from math import isfinite
from pathlib import Path
from statistics import fmean

import orjson
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.signatures import measurement_days

# In the local traces, standard pressure is often recorded as one of
# two adjacent settings. Use the fraction of readings on the high side.
PRESSURES = (1012.8, 1013.6)
MIN_SAMPLES = 15
MIN_DAYS = 3
MIN_DIFFERENCE = 0.9
FIELDS = ("pressure", "mcp8", "mcp16", "mcp24")


def settings(rows: list) -> dict[str, float]:
    """One vote per day, per measurement. Never impute a missing setting."""
    high = defaultdict(int)
    total = defaultdict(int)

    def record(key, above):
        total[key] += 1
        high[key] += int(above)

    for row in rows:
        if not isinstance(row, list) or len(row) < 10 or row[9] != "adsb_icao":
            continue
        level, speed, extras = row[3], row[4], row[8]
        if not (
            isinstance(level, (int, float))
            and 1500 < level <= 62000
            and isinstance(speed, (int, float))
            and 85 <= speed < 800
            and isinstance(extras, dict)
        ):
            continue
        qnh = extras.get("nav_qnh")
        if level >= 20000 and qnh in PRESSURES:
            record("pressure", qnh == PRESSURES[1])
        selected = extras.get("nav_altitude_mcp")
        if not isinstance(selected, (int, float)) or not 1000 <= selected <= 60000:
            continue
        # Compare rounding around whole thousands of feet. Pool only
        # values at the same position on the 32-foot reporting grid.
        nominal = round(selected / 1000) * 1000
        remainder = nominal % 32
        if remainder and selected % 32 == 0 and abs(selected - nominal) < 50:
            record(f"mcp{remainder}", selected > nominal)
    return {key: high[key] / n for key, n in total.items() if n >= MIN_SAMPLES}


def _read(root: Path, code: str, day: date) -> dict[str, float] | None:
    path = (
        root
        / f"year={day:%Y}/month={day:%m}/day={day:%d}/traces/{code[-2:]}/trace_full_{code}.json"
    )
    try:
        doc = orjson.loads(gzip.decompress(path.read_bytes()))
        if (
            doc["icao"] != code
            or not isinstance(doc["trace"], list)
            or not isfinite(doc["timestamp"])
        ):
            return None
        start = datetime.combine(day, datetime.min.time(), tzinfo=UTC).timestamp()
        offset = start - doc["timestamp"]
        return settings(
            [
                row
                for row in doc["trace"]
                if isinstance(row, list)
                and row
                and isinstance(row[0], (int, float))
                and offset <= row[0] < offset + 86400
            ]
        )
    except (
        OSError,
        EOFError,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        zlib.error,
    ):
        return None


def _nearest(days, other):
    """Choose dates by distance to the other history, breaking ties by date."""
    adjacent = sorted(other)

    def distance(day):
        pos = bisect_left(adjacent, day)
        return min(abs(d - day) for d in adjacent[max(0, pos - 1) : pos + 1])

    return sorted(days, key=lambda d: (distance(d), d))[:MIN_DAYS]


def compare(first, second):
    """Compare the three closest dates on each side and the full period."""
    results = []
    for name in FIELDS:
        a, b = first.get(name, {}), second.get(name, {})
        if min(len(a), len(b)) < MIN_DAYS:
            continue
        left, right = _nearest(a, b), _nearest(b, a)
        near = abs(fmean(a[d] for d in left) - fmean(b[d] for d in right))
        overall = abs(fmean(a.values()) - fmean(b.values()))
        gap = abs(left[0] - right[0])
        results.append((name, near, overall, gap))
    return results


def report(pairs, observations):
    rows = []
    for alias, target in pairs:
        values = compare(observations.get(alias, {}), observations.get(target, {}))
        nearest = max((v[1] for v in values), default=None)
        overall = max((v[2] for v in values), default=None)
        rows.append(
            (
                alias,
                target,
                len(values),
                min((v[3] for v in values), default=None),
                nearest,
                overall,
                ",".join(name for name, n, _, _ in values if n >= MIN_DIFFERENCE)
                or None,
                ",".join(name for name, _, f, _ in values if f >= MIN_DIFFERENCE)
                or None,
                nearest >= MIN_DIFFERENCE if values else None,
                overall >= MIN_DIFFERENCE if values else None,
            )
        )
    columns = {
        "pia_icao": pl.String,
        "predicted_icao": pl.String,
        "fields": pl.UInt32,
        "minimum_days_apart": pl.Int32,
        "nearest_difference": pl.Float64,
        "full_difference": pl.Float64,
        "nearest_fields": pl.String,
        "full_fields": pl.String,
        "nearest_flag": pl.Boolean,
        "full_flag": pl.Boolean,
    }
    return pl.DataFrame(rows, orient="row", schema=columns)


def audit(assignments: Path, measurements: Path, trace_root: Path):
    """Use only aliases in the catalogue, with full-window assignments."""
    data = pl.read_csv(assignments, infer_schema_length=None).filter("in_catalogue")
    pairs = data.select("pia_icao", "predicted_icao").rows()
    addresses = {i for pair in pairs for i in pair}
    if (
        not pairs
        or any(
            not isinstance(i, str) or not re.fullmatch("[0-9a-f]{6}", i)
            for i in addresses
        )
        or len(set(data["pia_icao"])) != len(pairs)
        or set(data["pia_icao"]) & set(data["predicted_icao"])
        or any(k in data and data[k].count() for k in ("scope_start", "scope_end"))
    ):
        raise ValueError("Expected unique, undated catalogue assignments")
    if not trace_root.is_dir():
        raise ValueError("Expected an existing directory of local traces")
    days = measurement_days(measurements, addresses).select("icao", "day")
    if len(days) != days.n_unique():
        raise ValueError("Duplicate daily measurement")
    readings = defaultdict(lambda: defaultdict(dict))
    missing = 0
    for n, (code, day) in enumerate(days.sort("day", "icao").iter_rows(), 1):
        if n % 5000 == 0:
            print(f"Reading day {n:,} of {len(days):,}", file=sys.stderr, flush=True)
        numbers = _read(trace_root, code, day)
        if numbers is None:
            missing += 1
        else:
            for name, value in numbers.items():
                readings[code][name][day.toordinal()] = value
    result = report(pairs, readings)
    counts = {
        "address_days": len(days),
        "unreadable": missing,
        "assignments": len(result),
        "compared": result["nearest_flag"].count(),
        "nearest_flagged": result["nearest_flag"].sum(),
        "full_flagged": result["full_flag"].sum(),
    }
    return result, counts


def main():
    args = argparse.ArgumentParser(description=__doc__)
    for parameter in ("assignments", "measurements", "trace-root", "output"):
        args.add_argument("--" + parameter, type=Path, required=True)
    options = vars(args.parse_args())
    dest = options.pop("output")
    result, counts = audit(**options)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    result.write_csv(dest / "settings.csv")
    (dest / "settings.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
