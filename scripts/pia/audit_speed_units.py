"""Audit MLAT ground speeds used by an existing local PIA study.

Optionally build a separate measurement directory for a sensitivity
replay. The original traces, study and model weights remain unchanged.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import partial
from pathlib import Path

import orjson
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.handoffs import _path
from pia.signatures import aggregate
from scripts.pia.speed_units import DAY, EPOCH, corrections

C = pl.col
SPEED = ("p95_gs", "peak_ground_speed_kt")
FIELDS = ("nac_p", "nac_v", "nic_baro")
RESULTS = {
    "icao": pl.String,
    "day": pl.Date,
    "status": pl.String,
    "positions": pl.Int64,
    **{key: pl.Float32 for key in (*SPEED, "revised_p95", "revised_peak")},
}


def eligible() -> pl.Expr:
    """Find dates with little equipment information. The source still needs verification."""
    return (
        pl.all_horizontal(C(*FIELDS).is_null())
        & C("p95_gs").is_between(75, 700)
        & C("p95_alt").is_between(500, 60_000)
    )


def selection(
    measurements: Path, since: date | None = None, through: date | None = None
):
    paths = inputs(measurements)
    selected = [
        path
        for day, path in paths
        if (not since or day >= since) and (not through or day <= through)
    ]
    if not selected:
        raise ValueError("No measured dates in range")
    keys = (
        pl.scan_parquet(selected, hive_partitioning=False)
        .filter(eligible())
        .select("icao", "day", *SPEED)
        .collect(engine="streaming")
        .sort("day", "icao")
    )
    if (
        keys["icao"].has_nulls()
        or not keys["icao"].str.contains("^[a-f0-9]{6}$").all()
        or keys["day"].has_nulls()
        or keys.n_unique(["icao", "day"]) != len(keys)
    ):
        raise ValueError("Invalid daily measurements")
    return keys


def inputs(measurements):
    meta = json.loads((measurements / "signatures.json").read_text())
    days = sorted(date.fromisoformat(x) for x in meta["days"])
    if len(set(days)) != len(days) or not days:
        raise ValueError("Missing or repeated measurement dates")
    return [(day, measurements / "daily" / f"{day}.parquet") for day in days]


def _statistics(values):
    v = pl.Series(values, dtype=pl.Float32)
    return v.quantile(0.95, interpolation="nearest"), v.max()


def observed(trace, day, p95, peak):
    """Require the raw numbers to reproduce both measurements before editing a copy."""
    updates = corrections(trace, day)
    if not updates:
        return "no_evidence", 0, None, None
    raw = []
    revised = []
    times = set()
    epoch = (day - EPOCH).days
    for row in trace["trace"]:
        seconds = trace["timestamp"] + row[0]
        # The canonical reader truncates the timestamp before merging duplicates.
        stamp = int(seconds * 1000)
        if stamp in times or stamp // DAY != epoch:
            return "ambiguous_time", 0, None, None
        times.add(stamp)
        item = row[8] if isinstance(row[8], dict) else {}
        value = row[4] if row[4] is not None else item.get("gs")
        if value is not None and (
            not isinstance(value, (int, float)) or not math.isfinite(value)
        ):
            raise ValueError("Invalid speed")
        raw.append(value)
        revised.append(updates.get(round(seconds * 1000), value))
    if _statistics(raw) != (p95, peak):
        return "different_input", 0, None, None
    new_p95, new_peak = _statistics(revised)
    if (new_p95, new_peak) == (p95, peak):
        return "unchanged", len(updates), new_p95, new_peak
    return "revised", len(updates), new_p95, new_peak


def inspect_one(trace_root, key):
    code, day, p95, peak = key
    path = _path(trace_root, (day - EPOCH).days, code)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return code, day, "missing", 0, p95, peak, None, None
    trace = orjson.loads(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
    if trace["icao"] != code:
        raise ValueError("Trace and request refer to different addresses")
    outcome, n, v, w = observed(trace, day, p95, peak)
    return code, day, outcome, n, p95, peak, v, w


def revise(original, changes):
    """The speed and date checks must still hold at application time."""
    valid = changes.filter(C("status") == "revised")
    if valid.is_empty():
        return original
    if (
        valid.n_unique(["icao", "day"]) != len(valid)
        or valid.filter(
            C("revised_p95").is_null()
            | C("revised_peak").is_null()
            | ~C("revised_p95").is_finite()
            | ~C("revised_peak").is_finite()
            | (C("revised_p95") < C("p95_gs"))
            | (C("revised_peak") < C("peak_ground_speed_kt"))
            | (C("revised_peak") < C("revised_p95"))
        ).height
    ):
        raise ValueError("Invalid revised measurements")
    lookup = valid.select("icao", "day", *SPEED, "revised_p95", "revised_peak")
    combined = original.join(
        lookup,
        on=["icao", "day", *SPEED],
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    if combined.filter(eligible(), C("revised_peak").is_not_null()).height != len(
        valid
    ):
        raise ValueError("Source measurements changed")
    return combined.with_columns(
        pl.coalesce("revised_p95", "p95_gs").alias("p95_gs"),
        pl.coalesce("revised_peak", "peak_ground_speed_kt").alias(
            "peak_ground_speed_kt"
        ),
    ).select(original.columns)


def rebuild(source: Path, checks: pl.DataFrame, output: Path):
    """Write an independent set of daily inputs and recompute complete signatures."""
    files = inputs(source)
    edits = checks.filter(C("status") == "revised").partition_by("day", as_dict=True)
    if set(edits) - {(day,) for day, _ in files}:
        raise ValueError("Unknown day in speed review")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    daily = output / "daily"
    daily.mkdir(mode=0o700)
    paths = []
    for day, path in files:
        target = daily / path.name
        if (day,) in edits:
            revise(pl.read_parquet(path), edits[day,]).write_parquet(target)
        else:
            shutil.copyfile(path, target)
        paths.append(target)
    for name in ("altitudes.parquet", "lower_altitudes.parquet"):
        if (source / name).is_file():
            shutil.copyfile(source / name, output / name)
    meta = json.loads((source / "signatures.json").read_text())
    signatures = aggregate(paths, prefixes=tuple(meta.get("prefixes", ["a"])))
    if len(signatures) != meta["aircraft"]:
        raise ValueError("Unexpected number of aggregated profiles")
    signatures.write_parquet(output / "signatures.parquet")
    meta["mlat_speed_days"] = sum(len(x) for x in edits.values())
    (output / "signatures.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    )


def run(
    measurements: Path,
    traces: Path,
    output: Path,
    *,
    since=None,
    through=None,
    workers=4,
    build=False,
):
    if not traces.is_dir():
        raise FileNotFoundError(traces)
    if workers < 1 or (since and through and through < since):
        raise ValueError("Check date range and worker count")
    tasks = selection(measurements, since, through)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in tasks.iter_slices(1024):
            rows.extend(pool.map(partial(inspect_one, traces), batch.iter_rows()))
    results = pl.DataFrame(rows, schema=RESULTS, orient="row")
    results.write_parquet(output / "speed_checks.parquet")
    summary = (
        results.group_by("status")
        .agg(
            days=pl.len(), aircraft=C("icao").n_unique(), positions=C("positions").sum()
        )
        .sort("status")
    )
    summary.write_csv(output / "summary.csv")
    if build:
        rebuild(measurements, results, output / "measurements")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("measurements", "traces", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--since", type=date.fromisoformat)
    parser.add_argument("--through", type=date.fromisoformat)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--build", action="store_true", help="Also write a new measurements directory"
    )
    print(run(**vars(parser.parse_args())))
