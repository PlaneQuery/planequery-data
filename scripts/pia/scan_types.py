"""Compare filed aircraft types with the original local flight rows.

Read the service flight plans only on flight dates that could be useful for
a change. Keep the two sources separate. This command never loads previous
assignments or reference labels.
"""

import argparse
import gzip
import json
import re
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime, timedelta
from multiprocessing import get_context
from pathlib import Path
from xml.etree import ElementTree as ET

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia import filed_routes
from pia.history import histories, prepare_history
from pia.local import CATALOGUE, batches
from pia.plan_tracks import self_calls
from pia.typed_changes import adjacent, service_history, short_trip
from scripts.pia.scan_plans import _checkpoint, _chunks, log_days

_SCHEMA = {
    "icao": pl.String,
    "takeoff_time": pl.Datetime("ms"),
    "callsign": pl.String,
    "aircraft_type": pl.String,
    "source": pl.String,
}
_FLIGHT = re.compile(rb"<flight(?=[\s>]).*?</flight>", re.DOTALL)


def _candidates(aliases, batches):
    services = defaultdict(list)
    for a in histories(prepare_history(aliases)):
        if service_history(a):
            services[a.base].append(a)
    selected = set()
    trips = {}
    if services:
        for batch in batches:
            # A whole address is in one batch. Do not prune individual legs.
            rows = batch.filter(
                pl.col("ladd").all().over("icao"),
                pl.len().over("icao").is_between(2, 10),
            )
            for b in histories(prepare_history(rows)):
                if not short_trip(b):
                    continue
                for a in services.get(b.flights[0].origin, ()):
                    if adjacent(a, b):
                        selected.add(a.icao)
                        trips[b.icao] = b
    return selected, trips


def _original_types(files, trips):
    wanted = {}
    for h in trips.values():
        for f in h.flights:
            wanted[f.icao, f.start] = f.callsign
    days = {datetime.fromtimestamp(t / 1000, UTC).date() for _, t in wanted}
    for path in files:
        parts = Path(path).parts[-4:-1]
        day = date(*(int(part.split("=")[1]) for part in parts))
        if day not in days:
            continue
        path = Path(path)
        if not path.is_file() or "aircraft_type" not in pl.read_parquet_schema(path):
            continue
        rows = pl.read_parquet(
            path,
            columns=["icao", "takeoff_time", "callsign", "aircraft_type"],
            hive_partitioning=False,
        )
        rows = rows.with_columns(pl.col("takeoff_time").dt.epoch("ms").alias("stamp"))
        for i, t, call, model, stamp in rows.drop_nulls().iter_rows():
            i = i.strip().lower()
            call = call.strip().upper()
            if wanted.get((i, stamp)) == call:
                yield i, filed_routes._utc(t), call, model.strip().upper(), "flight"


def _updates(data, calls):
    """Read the model from the same flight as the route and identifier."""
    if not any(call in data for call in calls):
        return
    # Use exactly the route parser underlying scan_plans checkpoints.
    updates = filed_routes.updates(data, calls)
    if not updates:
        return
    for match in _FLIGHT.finditer(data):
        fragment = match[0]
        if not any(call in fragment for call in calls):
            continue
        row = filed_routes._extract(fragment)
        if row not in updates:
            continue
        node = ET.fromstring(filed_routes._WRAPPER + fragment + b"</root>")[0]
        models = {
            (element.text or "").strip().upper()
            for element in node.findall("aircraftDescription//icaoModelIdentifier")
        }
        for model in models or {""}:
            yield row, model


def _scan_file(task):
    path, calls = task
    try:
        with gzip.open(path, "rb") as stream:
            if path.stat().st_size:
                return {
                    report
                    for block in _chunks(stream, True)
                    for report in _updates(block, calls)
                }
    except (EOFError, OSError, zlib.error):
        pass
    return None


def _indexed_flights(aliases, selected, pending, days, plan_days):
    """Find days worth rereading from complete scan_plans checkpoints.

    A negative result requires the same inputs, parser and coverage
    for every date. Fall back to raw logs if any one is missing.
    Return all amendments for eligible flights, including untimed ones.
    """
    excluded = set(aliases["icao"]) | set(pl.read_csv(CATALOGUE)["icao"])
    routes = filed_routes.Routes(aliases, excluded)
    for day, calls in self_calls(aliases).items():
        routes.calls[day].update(calls)
    groups = defaultdict(set)
    for day, paths in pending.items():
        terms = routes.calls[day]
        if not terms.issuperset(days[day]):
            return None
        path = _checkpoint(plan_days, day, paths, excluded, terms, index_calls=True)
        if not path.is_file():
            return None
        _, reports, _ = json.loads(path.read_text())
        for fields in reports:
            row = filed_routes.Update(*fields)
            if row.callsign.encode() in days[day]:
                groups[row.gufi].add((day, row))
    return {
        gufi: group
        for gufi, group in groups.items()
        if any(
            i in selected
            for i, *_ in routes._matched_flights(group, allow_partial=True)
        )
    }


def _filed_types(aliases, selected, reports, *, required=None):
    routes = filed_routes.Routes(aliases, set())
    grouped = defaultdict(list)
    for day, row, model in reports:
        grouped[row.gufi].append((day, row, model))
    for gufi, group in grouped.items():
        rows = {(day, row) for day, row, _ in group}
        # Skipping an unrelated date must never hide a contradictory
        # amendment or make a previously ambiguous route appear unique.
        if required is not None and rows != required.get(gufi):
            continue
        for i, t, registration, address, match in routes._matched_flights(
            rows, allow_partial=True
        ):
            if i not in selected or registration or (address and address != i):
                continue
            source = (
                "precise"
                if match.precise_times
                else "both"
                if match.both_times
                else "partial"
            )
            for model in {model for _, _, model in group if model}:
                yield i, t, group[0][1].callsign, model, source


def scan(
    prepared: Path, logs: Path, workers: int, *, plan_days: Path | None = None
) -> pl.DataFrame:
    aliases = pl.read_parquet(prepared / "pia.parquet")
    selected, trips = _candidates(aliases, batches(prepared))
    files = json.loads((prepared / "manifest.json").read_text())["input_files"]
    original = list(_original_types(files, trips))
    days = defaultdict(set)
    for i, call, start, end in (
        aliases.select("icao", "callsign", "takeoff_time", "landing_time")
        .drop_nulls()
        .iter_rows()
    ):
        if i in selected:
            for day in {start.date(), end.date()}:
                for delta in (-1, 0, 1):
                    days[day + timedelta(days=delta)].add(call.strip().upper().encode())
    pending = {d: paths for d, paths in log_days(logs).items() if d in days}
    required = None
    if plan_days and pending:
        required = _indexed_flights(aliases, selected, pending, days, plan_days)
        if required is None:
            print("Incomplete or changed plan index, checking all dates", flush=True)
        else:
            relevant = {day for group in required.values() for day, _ in group}
            print(f"Validated {len(pending)} indexed dates", flush=True)
            pending = {d: paths for d, paths in pending.items() if d in relevant}
    print(
        f"Checking {len(selected)} service histories and {len(trips)} trips on {len(pending)} dates",
        flush=True,
    )
    reports = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        for n, (day, paths) in enumerate(pending.items(), 1):
            complete = True
            daily = set()
            for part in pool.map(_scan_file, ((path, days[day]) for path in paths)):
                if part is None:
                    complete = False
                else:
                    daily.update(part)
            if complete:
                reports.extend((day, *report) for report in daily)
            print(
                f"{n}/{len(pending)} {day} complete={complete} updates={len(daily)}",
                flush=True,
            )
    plans = _filed_types(aliases, selected, reports, required=required)
    return (
        pl.DataFrame([*original, *plans], schema=_SCHEMA, orient="row")
        .unique()
        .sort(list(_SCHEMA))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument(
        "--plan-days",
        type=Path,
        help="Use complete scan_plans.py checkpoints from --track-traces --resume to skip unrelated logs",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    rows = scan(args.prepared, args.logs, args.workers, plan_days=args.plan_days)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(args.output)
    print(f"Saved {len(rows)} aircraft type reports")


if __name__ == "__main__":
    main()
