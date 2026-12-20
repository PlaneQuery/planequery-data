"""Verify selected plan identifications using local readsb and SFDPS positions."""

import gzip
import re
import zlib
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime, timedelta
from multiprocessing import get_context
from pathlib import Path
from xml.etree import ElementTree as ET

import orjson
import polars as pl

from pia.amendments import Amendment, same_flight
from pia.filed_routes import _WRAPPER, _attribute, _extract, _utc
from pia.history import distance_km
from pia.plan_tracks import Position, Query, matches_track
from scripts.pia.scan_plans import _chunks


def _trace(root: Path, day: date, code: str, callsign: str):
    if not re.fullmatch("[a-f0-9]{6}", code):
        return []
    path = (
        root
        / f"year={day:%Y}/month={day:%m}/day={day:%d}/traces/{code[-2:]}/trace_full_{code}.json"
    )
    points = []
    try:
        document = orjson.loads(gzip.decompress(path.read_bytes()))
        if document["icao"] != code:
            return []
        call = ""
        for row in document["trace"]:
            if isinstance(row[8], dict) and "flight" in row[8]:
                call = str(row[8]["flight"] or "").strip().upper()
            if (
                call != callsign
                or row[9] != "adsb_icao"
                or row[3] in {None, "ground"}
                or (row[4] or 0) < 50
            ):
                continue
            t = round((document["timestamp"] + row[0]) * 1000)
            point = Position(t, *row[1:4])
            if point.valid() and datetime.fromtimestamp(t / 1000, UTC).date() == day:
                points.append(point)
    except (
        OSError,
        EOFError,
        ValueError,
        IndexError,
        KeyError,
        TypeError,
        OverflowError,
        zlib.error,
    ):
        return []
    return sorted(points)


def _positions(data: bytes, call: str):
    """Read the observed position, never the projected target location."""
    token = b'aircraftIdentification="' + call.encode("ascii") + b'"'
    offset = 0
    while (index := data.find(token, offset)) >= 0:
        offset = index + len(token)
        start = data.rfind(b"<flight ", 0, index)
        end = data.find(b"</flight>", offset)
        if start < 0 or end < 0:
            continue
        try:
            doc = ET.fromstring(_WRAPPER + data[start : end + 9] + b"</root>")
            if len(doc) != 1 or doc[0].tag != "flight":
                continue
            flight = doc[0]
            gufi = flight.findtext("gufi", "").strip()
            if (
                not gufi
                or _attribute(flight, "flightIdentification", "aircraftIdentification")
                != call
            ):
                continue
            position = flight.find("enRoute/position")
            if (
                position is None
                or position.get("reportSource") != "SURVEILLANCE"
                or position.find("altitude[@uom='FEET']") is None
            ):
                continue
            t = datetime.fromisoformat(position.get("positionTime", ""))
            lat, lon = map(
                float, position.findtext("position/location/pos", "").split()
            )
            p = Position(
                round(_utc(t).replace(tzinfo=UTC).timestamp() * 1000),
                lat,
                lon,
                float(position.findtext("altitude", "")),
            )
            if p.valid():
                yield gufi, _attribute(flight, "aircraftDescription", "registration"), p
        except (ET.ParseError, ValueError, OverflowError):
            continue


def _read(item):
    path, call = item
    try:
        with gzip.open(path, "rb") as stream:
            return {
                p for block in _chunks(stream, True) for p in _positions(block, call)
            }
    except (OSError, EOFError, zlib.error):
        return set()


def _log_time(path):
    if m := re.match(r"messages-(\d{8}-\d{6})-", path.name):
        try:
            return datetime.strptime(m[1], "%Y%m%d-%H%M%S").replace(tzinfo=UTC)
        except ValueError:
            pass
    return None


def _nearby(paths, points):
    """Limit the extra archive reads to the vicinity of an airborne report."""
    times = [p.time for p in points]
    margin = 15 * 60_000
    for f in paths:
        if t := _log_time(f):
            end = round(t.timestamp() * 1000)
            j = bisect_left(times, end - margin)
            if j >= len(times) or times[j] > end + margin:
                continue
        yield f


def _matches(pool, files, trace, query: Query):
    call = query.broadcast if query.departures else query.reported or query.registration
    reports = defaultdict(set)
    blocked = set()
    expected = {g for g, _ in query.departures}
    items = ((path, call) for path in _nearby(files, trace))
    for rows in pool.map(_read, items):
        for gufi, reg, point in rows:
            if expected and gufi not in expected and not query.require_second_flight:
                continue
            if reg and reg != (query.filed_as or query.registration):
                blocked.add(gufi)
            reports[gufi].add(point)
    if query.reported and len(reports) != 1:
        return set()
    matches = {
        g
        for g in reports.keys() - blocked
        if matches_track(trace, reports[g], sustained=bool(query.reported))
    }
    if not query.require_second_flight:
        return matches
    # Without an ordinary history the same broadcast must be corroborated
    # independently. Two identifiers for one trip do not count twice.
    spans = {
        g: (min(p.time for p in reports[g]), max(p.time for p in reports[g]))
        for g in matches
    }
    return {
        g
        for g in matches & expected
        if any(
            end + 600_000 < spans[g][0] or spans[g][1] + 600_000 < start
            for start, end in spans.values()
        )
    }


def _read_amendments(item):
    """Keep other names on these flights, including any third name."""
    path, calls = item
    reports = set()
    points = defaultdict(set)
    try:
        with gzip.open(path, "rb") as stream:
            for data in _chunks(stream, True):
                for gufi, service in calls.items():
                    token = gufi.encode()
                    offset = 0
                    while (index := data.find(token, offset)) >= 0:
                        offset = index + len(token)
                        start = data.rfind(b"<flight ", 0, index)
                        end = data.find(b"</flight>", offset)
                        if start < 0 or end < 0:
                            continue
                        fragment = data[start : end + 9]
                        row = _extract(fragment)
                        if row is None or row.gufi != gufi:
                            continue
                        reports.add(row)
                        if row.callsign == service:
                            points[gufi].update(
                                p
                                for g, _, p in _positions(fragment, service)
                                if g == gufi
                            )
    except (OSError, EOFError, zlib.error):
        return None
    return reports, points


def _arrival(flights, query, rows, positions):
    """Check a prequalified arrival when only the flight endpoints survive.

    Both identifications must carry the same actual departure time.
    Compare the direction, speed and height of the approach with the
    observed endpoint, using at most a minute beyond the last report.
    """
    q = query
    if (
        not q.confirmed_arrival
        or not q.departure
        or {r.callsign for _, r in rows if r.departure} != {q.registration, q.broadcast}
        or not {"last_lat", "last_lon", "last_baro_altitude_ft"} <= set(flights.columns)
    ):
        return False
    endpoint = (
        flights.filter(
            pl.col("icao") == q.alias,
            pl.col("landing_time").dt.epoch("ms")
            == round(q.end.replace(tzinfo=UTC).timestamp() * 1000),
        )
        .select(
            pl.col("landing_time").dt.epoch("ms"),
            "last_lat",
            "last_lon",
            "last_baro_altitude_ft",
        )
        .drop_nulls()
    )
    if len(endpoint) != 1:
        return False
    end = Position(*endpoint.row(0))
    pts = sorted(positions)
    if (
        not end.valid()
        or len(pts) < 10
        or pts[-1].time - pts[0].time < 600_000
        or not 0 <= end.time - pts[-1].time <= 60_000
    ):
        return False
    last = pts[-1]
    prior = next((p for p in reversed(pts) if last.time - p.time >= 30_000), None)
    if prior is None or last.time - prior.time > 120_000:
        return False
    ratio = (end.time - last.time) / (last.time - prior.time)
    lat = last.lat + ratio * (last.lat - prior.lat)
    lon = last.lon + ratio * ((last.lon - prior.lon + 180) % 360 - 180)
    return (
        distance_km(end.lat, end.lon, last.lat, last.lon) <= 5
        and distance_km(end.lat, end.lon, lat, lon) <= 0.75
        and abs(end.altitude - last.altitude) <= 1500
    )


def _amended(pool, files, flights, traces, requests):
    """Read each relevant log only once even for competing candidates."""
    work = []
    for path in files:
        stamp = _log_time(path)
        if stamp is None:
            continue
        t = _utc(stamp)
        calls = {
            q.gufi: q.broadcast
            for q in requests
            if min(q.start, q.departure or q.start) - timedelta(hours=3)
            <= t
            <= q.end + timedelta(minutes=15)
        }
        if calls:
            work.append((t, (path, calls)))
    reports = defaultdict(set)
    positions = defaultdict(set)
    missing = set()
    for (t, (_, calls)), result in zip(
        work, pool.map(_read_amendments, (item for _, item in work)), strict=True
    ):
        if result is None:
            missing.update(calls)
            continue
        rows, points = result
        for row in rows:
            reports[row.gufi].add((t, row))
        for gufi, points0 in points.items():
            positions[gufi].update(points0)

    for q in requests:
        if q.gufi in missing or not same_flight(q, reports[q.gufi]):
            continue
        track = _trace(traces, q.start.date(), q.alias, q.broadcast)
        observed = positions[q.gufi]
        if q.revised:
            # The same callsign flew more than one trip today. Only
            # compare observations during this flight.
            start, end = (
                t.replace(tzinfo=UTC).timestamp() * 1000 for t in (q.start, q.end)
            )
            track = [p for p in track if start <= p.time <= end]
            observed = {p for p in observed if start <= p.time <= end}
            if not track:
                continue
        if not track:
            if _arrival(flights, q, reports[q.gufi], observed):
                yield q
            continue
        if not matches_track(track, observed):
            continue
        if q.revised or (q.filed_as and not q.address):
            # A revised time or conflicting name needs support over both halves
            # of the track, well beyond a single crossing or arrival.
            mid = (min(observed).time + max(observed).time) // 2
            if not all(
                matches_track(track, (p for p in observed if (p.time < mid) == first))
                for first in (True, False)
            ):
                continue
        yield q


def verify(
    flights: pl.DataFrame,
    requests: list[Query | Amendment],
    logs: dict[date, list[Path]],
    traces: Path,
    workers: int,
    reported_calls: dict[date, set[str]] | None = None,
) -> list[tuple]:
    """Require two dates, a precise amendment or a sustained track with a prior switch."""
    if not requests:
        return []
    dates = defaultdict(set)
    for i, start, end in flights.select(
        "icao", pl.col("takeoff_time", "landing_time").dt.date()
    ).iter_rows():
        dates[i].update((start, end))
    tasks = defaultdict(list)
    amendments = defaultdict(list)
    for q in requests:
        if isinstance(q, Amendment):
            d = q.start.date()
            if (
                reported_calls
                and d in logs
                and q.registration in reported_calls.get(d, ())
            ):
                amendments[d].append(q)
            continue
        if q.reported:
            # A repeated alternative identifier is not an isolated error.
            if not reported_calls:
                continue
            days = {d for d, names in reported_calls.items() if q.reported in names}
            if len(days) != 1 or not days <= dates[q.alias]:
                continue
        elif q.departures:
            days = {t.date() for _, t in q.departures}
            days.update({d + timedelta(days=1) for d in days})
        else:
            days = dates[q.alias]
            # Use the index from the first pass only to skip irrelevant
            # days. A registration in the index is never evidence.
            if reported_calls is not None:
                days = {
                    d
                    for d in days
                    if d not in reported_calls or q.registration in reported_calls[d]
                }
            if len(days & logs.keys()) < 2:
                continue
        for d in days & logs.keys():
            tasks[d].append(q)

    hits = defaultdict(dict)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        for d in sorted(tasks.keys() | amendments.keys()):
            if d in amendments:
                for q in _amended(pool, logs[d], flights, traces, amendments[d]):
                    hits[q][q.gufi] = d
            for q in tasks[d]:
                track = _trace(traces, d, q.alias, q.broadcast)
                if len(track) < 10:
                    continue
                for flight in _matches(pool, logs[d], track, q):
                    hits[q].setdefault(flight, d)

    output = []
    claims = defaultdict(set)
    for q in hits:
        claims[q.alias].add(q.registration)
    for q, matched in hits.items():
        if len(claims[q.alias]) == 1 and (
            isinstance(q, Amendment)
            or q.departures
            or q.reported
            or len(set(matched.values())) >= 2
        ):
            output.append(
                (
                    max(q.through, max(matched.values())),
                    q.alias,
                    q.registration,
                    len(matched),
                )
            )
    return sorted(output)
