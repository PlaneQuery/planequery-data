"""Check for relayed position reports recorded under the wrong flight address.

Some addresses are used by real aircraft on one day and appear only on
rebroadcasts of other aircraft on other days. Check each flight interval
individually. A nearby address can explain an observation without being
a registration to assign to the flight.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import zlib
from bisect import bisect_left, bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import orjson
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pia.handoffs import _path
from pia.rebroadcasts import Report, matches

DAY = 86_400_000
C = pl.col
TIMES = ["takeoff_time", "landing_time"]


def _number(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


def _read(root, day, code):
    """Respect UTC boundaries even when a recording extends past midnight."""
    path = _path(root, day, code)
    try:
        doc = orjson.loads(gzip.decompress(path.read_bytes()))
        if doc["icao"] != code or not isinstance(doc["trace"], list):
            return "invalid", []
        result = []
        for row in doc["trace"]:
            if not isinstance(row, list) or len(row) < 10:
                return "invalid", []
            stamp = round((doc["timestamp"] + row[0]) * 1000)
            if stamp // DAY != day:
                continue
            point = Report(stamp, row[1], row[2], *map(_number, row[3:6]))
            if point.valid():
                result.append((point, row[9]))
        return "read", sorted(result, key=lambda x: x[0].time)
    except FileNotFoundError:
        return "missing", []
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        zlib.error,
    ):
        return "invalid", []


@dataclass
class Flight:
    dates: int = 0
    read: int = 0
    invalid: int = 0
    positions: int = 0
    direct: int = 0
    relayed: int = 0
    aligned: set[int] = field(default_factory=set)
    sources: set[str] = field(default_factory=set)
    comparisons: int = 0

    def result(self):
        if self.aligned:
            status = "mixed_relay" if self.direct else "suspect_relay"
        elif not self.positions:
            status = "unobserved"
        elif self.read < self.dates:
            status = "partial"
        elif self.direct:
            status = "direct"
        elif self.relayed:
            status = (
                "relay_only" if self.relayed == self.positions else "relay_and_other"
            )
        else:
            status = "other"
        return (
            status,
            self.dates,
            self.read,
            self.invalid,
            self.positions,
            self.direct,
            self.relayed,
            self.comparisons,
            len(self.aligned),
            len(self.sources),
        )


def requests(flights):
    needed = defaultdict(list)
    for index, i, start, end in flights.select(
        "prepared_row", "pia_icao", C(*TIMES).dt.epoch("ms")
    ).iter_rows():
        if not isinstance(i, str) or not re.fullmatch("[0-9a-f]{6}", i):
            raise ValueError("Use the original prepared six-digit addresses")
        if start is None or end is None or start > end:
            raise ValueError("Invalid prepared flight interval")
        for day in range(start // DAY, end // DAY + 1):
            needed[day, i].append((index, start, end))
    return sorted(needed.items())


def _intervals(root, item):
    (day, code), windows = item
    status, rows = _read(root, day, code)
    times = [p.time for p, _ in rows]
    findings = []
    for index, start, end in windows:
        subset = rows[bisect_left(times, start) : bisect_right(times, end)]
        direct = sum(k == "adsb_icao" for _, k in subset)
        relay = [p for p, k in subset if k == "adsr_icao"]
        findings.append((index, len(subset), direct, relay))
    return day, code, status, findings


def alternatives(code):
    for bit in range(24):
        yield f"{int(code, 16) ^ (1 << bit):06x}"


def _comparisons(root, item):
    (day, i), batches = item
    results = []
    count = 0
    for j in alternatives(i):
        _, rows = _read(root, day, j)
        if not rows:
            continue
        count += 1
        points = [x for x, _ in rows]
        for idx, relay in batches:
            times = matches(relay, points)
            if times:
                results.append((idx, j, times))
    return [idx for idx, _ in batches], count, results


def _map(workers, fn, items):
    # Bound queued task data while reading thousands of small local files.
    for k in range(0, len(items), 256):
        yield from workers.map(fn, items[k : k + 256])


def audit(flights, root, workers=2):
    if not root.is_dir():
        raise ValueError("Trace root must be an existing local directory")
    states = {i: Flight() for i in flights["prepared_row"]}
    if len(states) != len(flights):
        raise ValueError("Expected unique prepared rows")
    plans = requests(flights)
    relays = defaultdict(list)
    with ThreadPoolExecutor(workers) as pool:
        for n, (day, code, status, rows) in enumerate(
            _map(pool, partial(_intervals, root), plans), 1
        ):
            for idx, positions, direct, relay in rows:
                state = states[idx]
                state.dates += 1
                state.read += status == "read"
                state.invalid += status == "invalid"
                state.positions += positions
                state.direct += direct
                state.relayed += len(relay)
                if relay:
                    relays[day, code].append((idx, relay))
            if n % 2000 == 0:
                print("Flight dates", n, "of", len(plans), flush=True)
        print("Check one-bit neighbours on", len(relays), "address-days", flush=True)
        compared = _map(pool, partial(_comparisons, root), sorted(relays.items()))
        for n, (indices, count, results) in enumerate(compared, 1):
            for idx in indices:
                states[idx].comparisons += count
            for idx, source, hits in results:
                states[idx].sources.add(source)
                states[idx].aligned.update(hits)
            if n % 100 == 0:
                print("Checked", n, "of", len(relays), flush=True)
    names = [
        "trace_days",
        "read_days",
        "invalid_days",
        "positions",
        "direct_positions",
        "relayed_positions",
        "neighbour_days",
        "aligned_times",
        "aligned_addresses",
    ]
    extra = pl.DataFrame(
        [states[idx].result() for idx in flights["prepared_row"]],
        schema={"radio_check": pl.String, **dict.fromkeys(names, pl.UInt32)},
        orient="row",
    )
    return flights.hstack(extra)


def prepared_rows(prepared):
    return (
        pl.read_parquet(prepared / "pia.parquet", columns=["icao", *TIMES])
        .with_row_index("prepared_row")
        .rename({"icao": "pia_icao"})
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("prepared", "trace-root", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    result = audit(prepared_rows(args.prepared), args.trace_root, args.workers)
    totals = (
        result.group_by("radio_check")
        .agg(
            flights=pl.len(),
            addresses=C("pia_icao").n_unique(),
            positions=C("positions").sum(),
            aligned_times=C("aligned_times").sum(),
        )
        .sort("radio_check")
    )
    result.write_parquet(args.output / "sources.parquet")
    (args.output / "sources.json").write_text(
        json.dumps(totals.to_dicts(), indent=2) + "\n"
    )
    print(totals)


if __name__ == "__main__":
    main()
