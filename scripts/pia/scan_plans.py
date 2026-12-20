"""Extract PIA registration observations from existing local SFDPS archives."""

import argparse
import gzip
import hashlib
import json
import re
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from aircraft import registration as faa
from pia import filed_routes
from pia.local import CATALOGUE, prepared_parts

ADDRESS = re.compile(rb'\baircraftAddress="([a-fA-F0-9]{6})"')
REGISTRATION = re.compile(rb'\bregistration="([a-zA-Z0-9 ]{1,12})"')


def observations(data: bytes, aliases: set[str]) -> Counter:
    """Read only attributes of the same aircraftDescription start tag.

    Each message contains many other addresses and identifiers. Never join
    across tags, messages or days. Looking for the literal first keeps the
    scan affordable on multi-terabyte XML archives.
    """
    result = Counter()
    position = 0
    while True:
        k = data.find(b'aircraftAddress="', position)
        if k == -1:
            break
        position = k + len(b'aircraftAddress="')
        match = ADDRESS.match(data, k)
        if not match:
            continue
        alias = match[1].decode("ascii").lower()
        if alias not in aliases:
            continue
        start = data.rfind(b"<", max(0, k - 2048), k)
        end = data.find(b">", k, k + 2048)
        if (
            start < 0
            or end < 0
            or not data.startswith(b"<aircraftDescription", start)
            or data[start + len(b"<aircraftDescription")] not in b" \t\n\r"
            or b">" in data[start:k]
        ):
            continue
        registration = REGISTRATION.search(data, start, end)
        if registration:
            call = registration[1].decode("ascii").strip().upper()
            if faa.is_valid_n_number(call):
                result[alias, call] += 1
    return result


def _chunks(stream, include_routes):
    """Carry incomplete flight elements (or just tags) across block boundaries."""
    pending = b""
    delimiter = b"</flight>" if include_routes else b">"
    while block := stream.read(4 << 20):
        block = pending + block
        stop = block.rfind(delimiter)
        if stop >= 0:
            stop += len(delimiter)
        elif len(block) <= 4 << 20:
            pending = block
            continue
        else:
            # Limit memory even on malformed files. Preserve complete start
            # tags for direct observations, but never stitch disjoint flights.
            stop = max(block.rfind(b">") + 1, len(block) - 4096)
        yield block[:stop]
        pending = block[stop:]
    if pending:
        yield pending


def _read_file(item):
    path, aliases, calls, index_calls = item
    try:
        # A zero-byte placeholder looks like a successful empty stream to
        # gzip.open. It supplies no observations and is not a complete log.
        if not path.stat().st_size:
            return Counter(), set(), set(), f"{path}: empty file"
        with gzip.open(path, "rb") as f:
            rows = Counter()
            updates = set()
            names = set() if index_calls else None
            for block in _chunks(f, bool(calls)):
                rows.update(observations(block, aliases))
                if calls:
                    updates.update(filed_routes.updates(block, calls, names))
        return rows, updates, names or set(), None
    except (OSError, EOFError, zlib.error) as exc:
        return Counter(), set(), set(), f"{path}: {exc}"


def log_days(raw_root: Path) -> dict[date, list[Path]]:
    files = sorted(raw_root.glob("year=*/month=*/day=*/messages-*.log.gz"))
    if not files:
        raise ValueError(f"No local SFDPS logs under {raw_root}")
    days = {}
    for f in files:
        d = date(*(int(part.split("=")[1]) for part in f.parts[-4:-1]))
        days.setdefault(d, []).append(f)
    return days


def write_observations(
    raw_root: Path,
    output: Path,
    days: dict[date, list[Path]],
    records: list,
    errors: list[str],
    matched: list | None = None,
    *,
    readable_days: int,
    corroborated: list | None = None,
    links: pl.DataFrame | None = None,
):
    n = sum(len(paths) for paths in days.values())
    if not n or len(errors) == n:
        raise ValueError("No readable local SFDPS logs")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    result = pl.DataFrame(
        records,
        schema={
            "day": pl.Date,
            "pia_icao": pl.String,
            "registration": pl.String,
            "observations": pl.UInt64,
        },
        orient="row",
    )
    keys = ["day", "pia_icao", "registration"]
    result.sort(keys).write_parquet(output / "registrations.parquet")
    if links is not None:
        links.write_parquet(output / "filing_links.parquet")
    if matched is not None:
        routes = pl.DataFrame(matched, schema=result.schema, orient="row")
        routes.sort(keys).write_parquet(output / "route_registrations.parquet")
        extra = pl.DataFrame(corroborated or [], schema=result.schema, orient="row")
        extra.sort(keys).write_parquet(output / "corroborated_registrations.parquet")
        pl.concat(
            [
                result.with_columns(via_route=pl.lit(False)),
                routes.with_columns(via_route=pl.lit(True)),
                extra.with_columns(via_route=pl.lit(True)),
            ]
        ).sort(*keys, "via_route").write_parquet(
            output / "combined_registrations.parquet"
        )
    (output / "plans.json").write_text(
        json.dumps(
            {
                "root": str(raw_root),
                "files": n,
                "readable_files": n - len(errors),
                "readable_days": readable_days,
                "days": {str(d): len(paths) for d, paths in days.items()},
                "unreadable": errors,
                "addresses": result["pia_icao"].n_unique(),
                "route_pairs": len(matched) if matched is not None else None,
                "address_links": len(links) if links is not None else None,
                "corroborated_pairs": len(corroborated)
                if corroborated is not None
                else None,
            },
            indent=2,
        )
        + "\n"
    )


def _checkpoint(
    folder: Path,
    d: date,
    paths: list[Path],
    aliases: set[str],
    calls: set[bytes],
    *,
    index_calls=False,
) -> Path:
    """Invalidate a completed day if the input, parser or address list changed."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(faa.__file__).read_bytes())
    digest.update(Path(filed_routes.__file__).read_bytes())
    digest.update(bytes([index_calls]))
    digest.update(json.dumps(sorted(aliases)).encode())
    digest.update(b" ".join(sorted(calls)))
    for path in paths:
        info = path.stat()
        digest.update(
            json.dumps([str(path.absolute()), info.st_size, info.st_mtime_ns]).encode()
        )
    return folder / f"{d}-{digest.hexdigest()}.json"


def scan(
    raw_root: Path,
    output: Path,
    aliases: set[str],
    workers: int,
    *,
    resume: bool = False,
    prepared: Path | None = None,
    as_of: date | None = None,
    checkpoint_dir: Path | None = None,
    track_traces: Path | None = None,
    aircraft_register: Path | None = None,
):
    if aircraft_register and (not track_traces or not aircraft_register.is_file()):
        raise ValueError(
            "Equipment checks require a local aircraft register and track traces"
        )
    if track_traces and (
        not prepared or not (prepared / "parts").is_dir() or not track_traces.is_dir()
    ):
        raise ValueError(
            "Track checks require prepared flights and a local trace directory"
        )
    days = log_days(raw_root)
    if as_of:
        days = {d: files for d, files in days.items() if d <= as_of}
        if not days:
            raise ValueError("No local SFDPS logs on or before the cutoff")
    flights = None
    routes = None
    if prepared:
        flights = pl.read_parquet(prepared / "pia.parquet")
        aliases = aliases | set(flights["icao"])
        # Use the same search terms for each day of a full and a bounded
        # scan. This allows reuse of the raw updates. Only flights that
        # have landed by the cutoff can participate in a route match.
        routes = filed_routes.Routes(flights, aliases)
        if track_traces:
            from pia.plan_tracks import self_calls

            for day, names in self_calls(flights).items():
                routes.calls[day].update(names)
    cache = checkpoint_dir or output / "plan-days"
    if resume:
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    records = []
    updates = []
    reported_calls = {}
    errors = []
    readable_days = len(days)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        for d, paths in days.items():
            calls = routes.calls.get(d, set()) if routes else set()
            index_calls = bool(track_traces and calls)
            checkpoint = (
                _checkpoint(cache, d, paths, aliases, calls, index_calls=index_calls)
                if resume
                else None
            )
            if checkpoint and checkpoint.is_file():
                counts, reports, names = json.loads(checkpoint.read_text())
                if index_calls:
                    reported_calls[d] = set(names)
                records.extend((d, *row) for row in counts)
                updates.extend((d, filed_routes.Update(*row)) for row in reports)
                print(f"{d} reused {len(paths)} logs", flush=True)
                continue
            previous_errors = len(errors)
            daily = Counter()
            reports = set()
            names = set()
            for rows, partial, seen, error in pool.map(
                _read_file, ((f, aliases, calls, index_calls) for f in paths)
            ):
                daily.update(rows)
                reports.update(partial)
                names.update(seen)
                if error:
                    errors.append(error)
            if index_calls:
                reported_calls[d] = names
            if len(errors) - previous_errors == len(paths):
                readable_days -= 1
            print(
                f"{d}: {len(paths)} logs, {len(daily)} observed pairs, {len(errors)} errors so far",
                flush=True,
            )
            counts = [
                (alias, call, count) for (alias, call), count in sorted(daily.items())
            ]
            records.extend((d, *row) for row in counts)
            updates.extend((d, row) for row in reports)
            if checkpoint and len(errors) == previous_errors:
                with NamedTemporaryFile(mode="w", dir=cache, delete=False) as tmp:
                    json.dump([counts, sorted(reports), sorted(names)], tmp)
                Path(tmp.name).replace(checkpoint)
    if as_of and flights is not None:
        landed = flights.filter(pl.col("landing_time").dt.date() <= as_of)
        routes = filed_routes.Routes(landed, aliases)
    matched = routes.registrations(updates) if routes else None
    links = routes.address_links(updates) if routes else None
    if as_of and links is not None:
        links = links.filter(pl.col("day") <= as_of)
    if as_of and matched:
        matched = [row for row in matched if row[0] <= as_of]
    corroborated = None
    if routes and (prepared / "parts").is_dir():
        ordinary = pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
        if as_of:
            ordinary = ordinary.filter(pl.col("landing_time").dt.date() <= as_of)
        corroborated = routes.corroborated_registrations(
            updates, ordinary, {row[1] for row in matched}
        )
        corroborated.extend(
            routes.persistent_registrations(
                updates, ordinary, {row[1] for row in matched + corroborated}
            )
        )
        if track_traces:
            from pia.airframes import read_register
            from pia.plan_tracks import equipment_queries, queries
            from scripts.pia.track_plans import verify

            found = {row[1] for row in matched + corroborated}
            requested = queries(routes, ordinary, updates, found)
            register = (
                read_register(aircraft_register, as_of) if aircraft_register else None
            )
            requested.extend(
                equipment_queries(routes, ordinary, updates, found, register=register)
            )
            corroborated.extend(
                verify(
                    routes.flights,
                    requested,
                    days,
                    track_traces,
                    workers,
                    reported_calls,
                )
            )
        if as_of:
            corroborated = [row for row in corroborated if row[0] <= as_of]
    write_observations(
        raw_root,
        output,
        days,
        records,
        errors,
        matched,
        readable_days=readable_days,
        corroborated=corroborated,
        links=links,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--track-traces",
        type=Path,
        help="Use local readsb traces to check filings against SFDPS surveillance tracks",
    )
    parser.add_argument(
        "--aircraft-register",
        type=Path,
        help="Use a local FAA register to check explicit equipment codes with --track-traces",
    )
    parser.add_argument(
        "--prepared", type=Path, help="Also match filed routes to prepared PIA flights"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Checkpoint and reuse complete, unchanged days in the output directory",
    )
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        help="Use messages and landings through this UTC day",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Share a plan-days directory across output windows with --resume",
    )
    args = parser.parse_args()
    if args.checkpoint_dir and not args.resume:
        parser.error("--checkpoint-dir requires --resume")
    scan(
        args.raw_root,
        args.output,
        set(pl.read_csv(CATALOGUE)["icao"]),
        args.workers,
        resume=args.resume,
        prepared=args.prepared,
        as_of=args.as_of,
        checkpoint_dir=args.checkpoint_dir,
        track_traces=args.track_traces,
        aircraft_register=args.aircraft_register,
    )
