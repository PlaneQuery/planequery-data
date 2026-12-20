"""Check in-flight address changes directly against local readsb observations.

An uninterrupted trajectory can corroborate two disjoint flight histories.
The flight extractor can also extend two partial tracks across one another.
Keep those cases separate from assignments that pass the interval audit.
"""

import gzip
import re
import zlib
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from itertools import pairwise
from math import atan2, cos, degrees, hypot, isfinite, radians, sin
from pathlib import Path
from typing import NamedTuple

import orjson
import polars as pl

from aircraft.registration import n_number_to_icao
from pia.equipment import Profile, compatibility, profile_from_rows
from pia.history import Evidence, History, HistoryIndex, Leg, _distance
from pia.rebroadcasts import Report, displacement

_DAY = 86_400_000


class _Point(NamedTuple):
    time: int
    code: str
    lat: float
    lon: float
    altitude: float | None
    speed: float | None
    track: float | None
    call: str
    source: str = "adsb_icao"

    def report(self) -> Report:
        return Report(
            self.time, self.lat, self.lon, self.altitude, self.speed, self.track
        )


def _path(root: Path, day: int, code: str) -> Path:
    d = datetime.fromtimestamp(day * 86400, UTC)
    return (
        root
        / f"year={d:%Y}/month={d:%m}/day={d:%d}/traces/{code[-2:]}/trace_full_{code}.json"
    )


class Recording(NamedTuple):
    points: list[_Point]
    profile: Profile
    calls: Counter[str]

    def covers(self, leg: Leg) -> bool:
        return any(abs(p.time - leg.start) <= 2000 for p in self.points) and any(
            abs(p.time - leg.end) <= 2000 for p in reversed(self.points)
        )


def recording(
    leg: Leg, root: Path, source: str | tuple[str, ...] = "adsb_icao"
) -> Recording | None:
    """Read a bounded interval. Count actual IDs separately from carried ones."""
    code = leg.icao
    if not re.fullmatch("[0-9a-f]{6}", code):
        return None
    sources = (source,) if isinstance(source, str) else source
    points = []
    rows = []
    calls = Counter()
    for n in range(leg.start // _DAY, leg.end // _DAY + 1):
        try:
            doc = orjson.loads(gzip.decompress(_path(root, n, code).read_bytes()))
            if doc["icao"] != code or not isinstance(doc["trace"], list):
                return None
            call = ""
            for row in doc["trace"]:
                if not isinstance(row, list) or len(row) < 10:
                    return None
                t = round((doc["timestamp"] + row[0]) * 1000)
                if not leg.start <= t <= leg.end:
                    continue
                if isinstance(row[8], dict) and "flight" in row[8]:
                    name = row[8]["flight"] or ""
                    if not isinstance(name, str):
                        return None
                    call = name.strip().upper()
                    if call:
                        calls[call] += 1
                lat, lon, height, speed, track = row[1:6]
                if row[9] not in sources or not (
                    -90 <= lat <= 90 and -180 <= lon <= 180
                ):
                    return None
                if height == "ground":
                    height = 0
                if any(
                    v is not None and not isfinite(v) for v in (height, speed, track)
                ):
                    return None
                rows.append(row)
                points.append(
                    _Point(t, code, lat, lon, height, speed, track, call, row[9])
                )
        except (
            OSError,
            EOFError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            zlib.error,
        ):
            return None
    profile = profile_from_rows(rows)
    if not profile:
        return None
    points.sort(key=lambda x: x.time)
    return Recording(points, profile, calls)


def _track(leg: Leg, root: Path) -> list[_Point]:
    if not leg.callsign:
        return []
    data = recording(leg, root)
    if (
        not data
        or len(data.points) < 10
        or not data.covers(leg)
        or data.calls.keys() != {leg.callsign}
    ):
        return []
    return data.points


def shared_departure(alias: History, ordinary: History, e: Evidence) -> Leg | None:
    """Look for a fixed flight ID on the ordinary flight preceding an alias."""
    if (
        not e.recent_callsign
        or e.stale_timing
        or not e.same_base
        or e.matches < 2
        or e.switches > e.matches + 1
        or e.shared_routes < 2
        or e.real_flights < 10
        or not alias.category
        or alias.category != ordinary.category
        or len(alias.specific) != 1
    ):
        return None
    first = alias.flights[0]
    pos = bisect_left(ordinary.starts, first.start)
    if pos and first.callsign in alias.specific:
        before = ordinary.flights[pos - 1]
        if (
            before.callsign == first.callsign
            and before.destination == first.origin == alias.base
            and 0 <= first.start - before.end <= 7 * _DAY
            and _distance(before, first) <= 1
            and len(alias.callsign_days[first.callsign]) >= 3
            and all(f.callsign == first.callsign for f in alias.flights)
            and sum(n_number_to_icao(f.callsign) == e.real for f in ordinary.flights)
            >= 0.9 * e.real_flights
        ):
            return before
    return None


def callsign_change(index: HistoryIndex, e: Evidence, before: Leg, root: Path) -> bool:
    """Confirm a change between the aircraft's own registration and the alias call.

    The two IDs must occur on a single direct trace under the ordinary
    address. Recheck uniqueness after all the ordinary batches have arrived.
    Do not retrieve hidden callsigns in a blind run.
    """
    name = before.callsign
    if index.by_callsign.get(name) != {e.pia} or index.ordinary_by_callsign.get(
        name
    ) != {e.real}:
        return False
    old = recording(before, root)
    if not old or not old.covers(before) or len(old.calls) != 2 or old.calls[name] < 10:
        return False
    own = next(c for c in old.calls if c != name)
    if n_number_to_icao(own) != e.real or old.calls[own] < 10:
        return False
    changes = [
        (a, b)
        for a, b in pairwise(old.points)
        if a.call and b.call and a.call != b.call
    ]
    if len(changes) != 1:
        return False
    a, b = changes[0]
    if (
        not 0 < b.time - a.time <= 10_000
        or None in (a.speed, b.speed, a.altitude, b.altitude)
        or min(a.speed, b.speed) < 60
        or abs(a.speed - b.speed) > 5
        or abs(a.altitude - b.altitude) > 150
        or _change(a, b) is None
    ):
        return False
    # Compare equipment at departure. Earlier daily samples may have been
    # rebroadcast by a ground station with different reported settings.
    first = index.aliases[e.pia].flights[0]
    new = recording(first._replace(end=min(first.end, first.start + 3_600_000)), root)
    return bool(
        new
        and new.points[0].time - first.start <= 2000
        and new.calls.keys() == {name}
        and new.calls[name] >= 10
        and compatibility(old.profile, new.profile) >= 4
    )


def parking_candidate(alias: History, ordinary: History, e: Evidence) -> bool:
    """A long run of one flight ID ends where the alias begins.

    An aircraft can start using a service after changing bases. Require
    both repeated self-identification on the ordinary address and regular
    use of the new callsign before searching the position files.
    """
    if (
        not e.ladd
        or e.stale_timing
        or e.matches != 1
        or e.switches != 1
        or e.shared_callsigns != 1
        or e.longest_hours > 45 * 24
        or e.pia_flights < 10
        or e.real_flights < 30
        or alias.category != "A1"
        or ordinary.category != alias.category
        or not alias.base
        or len(alias.specific) != 1
    ):
        return False
    call = next(iter(alias.specific))
    before, first = ordinary.flights[-1], alias.flights[0]
    return (
        before.end <= first.start
        and before.destination == first.origin == alias.base
        and _distance(before, first) <= 1
        and all(f.callsign == call for f in alias.flights)
        and len(alias.callsign_days[call]) >= 5
        and all(f.callsign == call for f in ordinary.flights[-5:])
        and sum(n_number_to_icao(f.callsign) == e.real for f in ordinary.flights)
        >= e.real_flights / 2
        and len(
            {
                f.start // _DAY
                for f in ordinary.flights
                if f.callsign == call and first.start - f.start <= 180 * _DAY
            }
        )
        >= 5
    )


def _parking_stops(h: History, first: Leg, root: Path):
    for f in h.flights:
        if (
            f.destination != first.origin
            or f.callsign != first.callsign
            or abs(f.end - first.start) > 180 * _DAY
        ):
            continue
        # Follow a landing through taxi and shutdown on the recorded day.
        end = min(f.end + 20 * 60_000, (f.end // _DAY + 1) * _DAY - 1)
        data = recording(f._replace(end=end), root)
        if (
            not data
            or not data.covers(f)
            or data.calls.keys() != {f.callsign}
            or data.calls[f.callsign] < 10
        ):
            continue
        p = data.points[-1]
        if p.altitude != 0 or p.speed is None or not 0 <= p.speed <= 1:
            continue
        profile = data.profile
        settings = (
            profile.nic_baro,
            profile.sda,
            profile.nac_v,
            profile.nav_modes,
            profile.nav_qnh,
        )
        if None not in settings:
            yield p.report(), settings


def repeated_parking(alias: History, ordinary: History, root: Path) -> bool:
    """Verify repeated arrivals at the same spot before and after the switch.

    Even a precise position can be shared. Require two visits separated
    by a week on each address, with the same equipment and flight ID on
    all four direct tracks. Only called for a qualified parking candidate.
    """
    first = alias.flights[0]
    earlier = list(_parking_stops(ordinary, first, root))
    if len(earlier) < 2:
        return False
    later = list(_parking_stops(alias, first, root))
    for center, settings in earlier:
        for visits in (earlier, later):
            times = [
                point.time
                for point, profile in visits
                if profile == settings and hypot(*displacement(center, point)) <= 3
            ]
            if not times or max(times) - min(times) < 7 * _DAY:
                break
        else:
            return True
    return False


def _change(a: _Point, b: _Point) -> bool | None:
    """Return None on a physically inconsistent change, even outside cruise."""
    dt = (b.time - a.time) / 1000
    dy = 111.2 * (b.lat - a.lat)
    dx = 111.2 * ((b.lon - a.lon + 180) % 360 - 180) * cos(radians((a.lat + b.lat) / 2))
    distance = hypot(dx, dy)
    if distance > 5 + dt * 1450 / 3600:
        return None
    if not (
        0 < dt <= 10
        and a.call == b.call != ""
        and None not in (a.speed, b.speed, a.altitude, b.altitude, a.track, b.track)
    ):
        return False
    expected = (a.speed + b.speed) / 2 * 1.852 * dt / 3600
    heading = degrees(atan2(dx, dy))
    return (
        300 <= min(a.speed, b.speed) <= max(a.speed, b.speed) <= 700
        and min(a.altitude, b.altitude) >= 10000
        and abs(a.speed - b.speed) <= 3
        and abs(a.altitude - b.altitude) <= 100
        and abs(distance - expected) <= 0.1
        and abs((b.track - a.track + 180) % 360 - 180) <= 3
        and abs((heading - b.track + 180) % 360 - 180) <= 3
    )


class _Boundary(NamedTuple):
    first: _Point
    last: _Point
    settings: tuple


def _boundary(
    root: Path, day: int, code: str, *, ordinary: bool, surface: bool = False
) -> _Boundary | None:
    """Keep only the outermost reports on a day, even if a leg was missed.

    Require repeated self-identification on the ordinary side. Do not
    inspect alias callsigns, including during the blind evaluation.
    """
    if not re.fullmatch("[0-9a-f]{6}", code):
        return None
    try:
        doc = orjson.loads(gzip.decompress(_path(root, day, code).read_bytes()))
        if doc["icao"] != code:
            return None
        rows = doc["trace"]
        if not isinstance(rows, list) or len(rows) < 20:
            return None
        prior = None
        direct = named = 0
        for row in rows:
            if not isinstance(row, list) or len(row) < 10:
                return None
            time = round((doc["timestamp"] + row[0]) * 1000)
            if time // _DAY != day or (prior is not None and time < prior):
                return None
            prior = time
            if row[9] != "adsb_icao":
                continue
            direct += 1
            if ordinary and isinstance(row[8], dict):
                value = row[8].get("flight")
                if isinstance(value, str) and (
                    address := n_number_to_icao(value.strip())
                ):
                    if address != code:
                        return None
                    named += 1
        # Radar fills are common near the runway. For a stop, compare only
        # direct ADS-B reports on both sides, including the equipment fields.
        limit = len(rows) // 10 if surface else 2
        if direct < 20 or len(rows) - direct > limit or (ordinary and named < 3):
            return None
        profile = profile_from_rows(
            [r for r in rows if r[9] == "adsb_icao"] if surface else rows
        )
        settings = (
            profile.nic_baro,
            profile.sda,
            profile.nac_v,
            profile.nav_modes,
            profile.nav_qnh,
        )
        if None in settings:
            return None

        def point(r):
            t = round((doc["timestamp"] + r[0]) * 1000)
            return _Point(t, code, r[1], r[2], r[3], r[4], r[5], "", r[9])

        first, last = point(rows[0]), point(rows[-1])
        if last.time - first.time >= 120_000:
            return _Boundary(first, last, settings)
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        zlib.error,
    ):
        pass
    return None


def repeated_taxi_positions(
    root: Path, previous: Leg, trip: tuple[Leg, Leg], following: tuple[Leg, Leg]
) -> bool:
    """Compare three taxi starts and two taxi ends around a short trip.

    Use the outermost reports of five days. The start and end locations
    must be distinguishable, and the two ordinary days must also contain
    the aircraft's own registration. Shared ramps alone prove little.
    """
    settings = None
    points = []
    for leg, departure, ordinary in (
        (previous, True, False),
        (trip[0], True, False),
        (following[0], True, True),
        (trip[1], False, False),
        (following[1], False, True),
    ):
        stamp = leg.start if departure else leg.end
        data = _boundary(root, stamp // _DAY, leg.icao, ordinary=ordinary, surface=True)
        if not data or (settings is not None and settings != data.settings):
            return False
        settings = data.settings
        point = data.first if departure else data.last
        elapsed = stamp - point.time if departure else point.time - stamp
        if (
            not 0 <= elapsed <= 1_800_000
            or point.source != "adsb_icao"
            or point.altitude != "ground"
            or not all(
                isinstance(v, (int, float)) for v in (point.lat, point.lon, point.speed)
            )
            or not 0 <= point.speed <= 9
            or not -90 <= point.lat <= 90
            or not -180 <= point.lon <= 180
        ):
            return False
        points.append(point.report())

    def distance(a, b):
        return hypot(*displacement(points[a], points[b]))

    return (
        max(distance(0, 1), distance(1, 2), distance(0, 2), distance(3, 4)) <= 10
        and distance(1, 3) >= 25
    )


def _airborne_point(p: _Point) -> bool:
    return (
        all(
            isinstance(v, (float, int)) and isfinite(v)
            for v in (p.lat, p.lon, p.speed, p.track, p.altitude)
        )
        and -90 <= p.lat <= 90
        and -180 <= p.lon <= 180
        and 80 <= p.speed <= 700
        and 0 <= p.track <= 360
        and 1000 <= p.altitude <= 60000
    )


def _continues(a: _Point, b: _Point) -> bool:
    """Compare time of flight, velocity and displacement in metres."""
    dt = (b.time - a.time) / 1000
    if not 0 < dt <= 90 or not _airborne_point(a) or not _airborne_point(b):
        return False
    # An occasional radar report can bridge a very short interruption.
    # At longer gaps require direct position reports and steady level flight.
    if b.source != "adsb_icao" or (
        a.source != "adsb_icao" and (a.source != "tisb_icao" or dt > 10)
    ):
        return False
    if a.altitude != b.altitude:
        return False
    dy = 111200 * (b.lat - a.lat)
    dx = (
        111200 * ((b.lon - a.lon + 180) % 360 - 180) * cos(radians((a.lat + b.lat) / 2))
    )
    heading = degrees(atan2(dx, dy))
    change = abs((a.track - b.track + 180) % 360 - 180)
    direction = abs((heading - a.track + 180) % 360 - 180)
    speed = abs(a.speed - b.speed)
    if dt <= 10:
        if speed > 10 or change > 1 or direction > 7:
            return False
    elif speed > 3 or change > 0.5 or direction > 0.5:
        return False
    scale = dt * (1852 / 3600) / 2
    x = scale * sum(p.speed * sin(radians(p.track)) for p in (a, b))
    y = scale * sum(p.speed * cos(radians(p.track)) for p in (a, b))
    return hypot(dx, dy) >= 100 and hypot(dx - x, dy - y) <= 35


def airborne_change(
    alias: History, candidates: Iterable[Evidence], root: Path
) -> Evidence | None:
    """Use raw measurements only to confirm a unique, disjoint candidate.

    One address can be absent from the extracted flights for the day of
    the change. In that case require multiple airport and route matches
    on other days. A transfer must touch an actual observed alias leg.
    """
    if not alias.valid or not alias.category or alias.changing_designators:
        return None
    possible = [
        e
        for e in candidates
        if not e.stale_timing
        and e.pia_flights >= 2
        and e.real_flights >= 5
        and e.matches >= 2
        and e.switches <= e.matches + 2
        and e.shared_airports >= 2
        and (
            e.shortest_hours <= 90 / 3600
            or (
                e.same_base
                and e.matches >= 4
                and e.shared_routes
                and e.shared_airports >= 3
            )
        )
    ]
    if not possible:
        return None
    starts = set(alias.starts)
    ends = {f.end for f in alias.flights}
    winner = None
    for day in sorted({t // _DAY for t in starts | ends}):
        a = _boundary(root, day, alias.icao, ordinary=False)
        if a is None:
            continue
        # Most daily tracks start and end on the ground. Qualify the
        # observed side before opening a file for each ordinary candidate.
        starts_airborne = _airborne_point(a.first) and any(
            abs(t - a.first.time) <= 2000 for t in starts
        )
        ends_airborne = _airborne_point(a.last) and any(
            abs(t - a.last.time) <= 2000 for t in ends
        )
        if not starts_airborne and not ends_airborne:
            continue
        for e in possible:
            b = _boundary(root, day, e.real, ordinary=True)
            if b is None or a.settings != b.settings:
                continue
            if (starts_airborne and _continues(b.last, a.first)) or (
                ends_airborne and _continues(a.last, b.first)
            ):
                if winner is not None and e.real != winner.real:
                    return None
                winner = e
    return winner


def _turn(a: _Point, b: _Point) -> bool | None:
    """Return True for a parked match, False for a plausible gap, None otherwise."""
    elapsed = (b.time - a.time) / 1000
    if not 0 < elapsed <= 3 * 3600:
        return None
    for p in (a, b):
        if p.source != "adsb_icao" or not all(
            isinstance(v, (float, int)) and isfinite(v) for v in (p.lat, p.lon, p.speed)
        ):
            return None
        if not (-90 <= p.lat <= 90 and -180 <= p.lon <= 180 and 0 <= p.speed <= 700):
            return None
    dy = 111_200 * (b.lat - a.lat)
    dx = 111_200 * ((b.lon - a.lon + 180) % 360 - 180) * cos(radians(a.lat))
    distance = hypot(dx, dy)
    if a.altitude == b.altitude == "ground" and a.speed == b.speed == 0:
        return True if distance <= 10 else None
    # A truncated descent and climb on the other day may be some way
    # from the field. Never use this weaker contact as the parked match.
    if not all(
        isinstance(p.altitude, (float, int)) and 0 <= p.altitude <= 60_000
        for p in (a, b)
    ):
        return None
    radius = min(100_000, 10_000 + 3 * (a.altitude + b.altitude))
    return False if distance <= min(radius, elapsed * 350) else None


def parked_change(
    alias: History, candidates: Iterable[Evidence], root: Path
) -> Evidence | None:
    """Bracket a trip by two short, independent changes on different days.

    Two aircraft can easily occupy the same parking stand. Check the other
    end of the trip as well, including the ordinary address's self-reports
    on each day and the equipment on all four tracks.
    """
    start, end = alias.starts[0], alias.flights[-1].end
    days = start // _DAY, end // _DAY
    if (
        not alias.valid
        or alias.category not in {"A2", "A3"}
        or alias.changing_designators
        or days[0] == days[1]
    ):
        return None
    possible = [
        e
        for e in candidates
        if not e.stale_timing
        and e.ladd
        and e.pia_flights >= 2
        and e.real_flights >= 20
        and e.switches == 2
        and e.breaks
        and e.nearby
        and e.shared_airports >= 2
        and e.longest_hours <= 3
    ]
    if not possible:
        return None
    a, b = [
        _boundary(root, day, alias.icao, ordinary=False, surface=True) for day in days
    ]
    if (
        not a
        or not b
        or a.settings != b.settings
        or not -2000 <= start - a.first.time <= 1_800_000
        or not -2000 <= b.last.time - end <= 1_800_000
    ):
        return None
    winner = None
    for e in possible:
        before, after = [
            _boundary(root, day, e.real, ordinary=True, surface=True) for day in days
        ]
        if (
            not before
            or not after
            or not before.settings == a.settings == after.settings
        ):
            continue
        contacts = _turn(before.last, a.first), _turn(b.last, after.first)
        if None not in contacts and any(contacts):
            if winner is not None and e.real != winner.real:
                return None
            winner = e
    return winner


def _overlaps(alias: History, ordinary: History):
    if (
        not alias.valid
        or not ordinary.valid
        or alias.stale_timing
        or ordinary.stale_timing
        or alias.icao == ordinary.icao
        or not alias.category
        or alias.category != ordinary.category
    ):
        return
    left = 0
    for a in alias.flights:
        while left < len(ordinary.flights) and ordinary.flights[left].end <= a.start:
            left += 1
        for j in range(left, len(ordinary.flights)):
            b = ordinary.flights[j]
            if b.start >= a.end:
                break
            if min(a.end, b.end) > max(a.start, b.start):
                yield a, b


def _crossings(first: list[_Point], second: list[_Point]):
    for x, y in pairwise(sorted(first + second, key=lambda row: row.time)):
        if x.code != y.code:
            yield x, y


def inspect_handoffs(alias: History, ordinary: History, root: Path) -> tuple[int, int]:
    """Require raw coverage of every overlapping leg, and independent changes."""
    collisions = 0
    transitions = set()
    for a, b in _overlaps(alias, ordinary):
        if a.callsign != b.callsign:
            return 0, 0
        first, second = _track(a, root), _track(b, root)
        if not first or not second:
            return 0, 0
        collisions += 1
        for x, y in _crossings(first, second):
            result = _change(x, y)
            if result is None:
                return 0, 0
            if result:
                transitions.add((x.time, y.time))
    return collisions, len(transitions)


def observed_handoffs(
    result: pl.DataFrame,
    aliases: Mapping[str, History],
    ordinary: Mapping[str, History],
    targets: Mapping[str, set[str]],
    root: Path,
) -> pl.DataFrame:
    """Show registration evidence only where three or more changes were observed."""
    rows = []
    occupied = set(result.filter("accepted")["predicted_icao"])
    for i in result.filter(pl.col("reason") == "registration_overlap")["pia_icao"]:
        if len(targets.get(i, ())) != 1 or i not in aliases:
            continue
        j = next(iter(targets[i]))
        if j in occupied or j not in ordinary:
            continue
        overlaps, changes = inspect_handoffs(aliases[i], ordinary[j], root)
        if changes >= 3:
            rows.append((i, j, overlaps, changes))
    return pl.DataFrame(
        rows,
        schema={
            "pia_icao": pl.String,
            "registered_icao": pl.String,
            "overlaps": pl.UInt32,
            "observed_changes": pl.UInt32,
        },
        orient="row",
    ).filter(pl.len().over("registered_icao") == 1)


def _flight_changes(a: Leg, b: Leg, root: Path):
    """Find two corroborating changes in the same pair of partial tracks.

    When an ordinary address appears mid-flight, readsb can lack a flight
    ID on the first report. Count that join separately only if the actual
    registration is observed soon afterwards and a second, fully labelled
    join returns to the alias. Never infer a service callsign this way.
    """
    if not a.callsign or a.callsign != b.callsign:
        return
    first, second = _track(a, root), _track(b, root)
    if not first or not second:
        return
    direct, delayed = defaultdict(set), defaultdict(set)
    for x, y in _crossings(first, second):
        matched = _change(x, y)
        if matched is None:
            return
        day = x.time // _DAY
        if day != y.time // _DAY:
            continue
        if matched:
            direct[day].add((x.time, y.time, x.code))
        elif (
            y == second[0]
            and not y.call
            and x.call == a.callsign
            and n_number_to_icao(x.call) == b.icao
            and _change(x, y._replace(call=x.call))
            and any(p.call == x.call and 0 < p.time - y.time <= 90_000 for p in second)
        ):
            delayed[day].add((x.time, y.time, x.code))
    for day, changes in direct.items():
        extra = delayed[day] if any(code == b.icao for _, _, code in changes) else set()
        if len(changes) + len(extra) >= 2:
            yield day, changes, extra


def handoff_days(
    result: pl.DataFrame,
    aliases: Mapping[str, History],
    ordinary: Mapping[str, History],
    targets: Mapping[str, set[str]],
    root: Path,
) -> pl.DataFrame:
    """Report dated links even when other days cannot be checked.

    Keep these observations out of the assignment timeline. The date is
    the UTC date of the actual transition. A competing accepted alias in
    use on that date blocks a link.
    """
    occupied = defaultdict(set)
    for i, j in (
        result.filter("accepted").select("pia_icao", "predicted_icao").iter_rows()
    ):
        if i in aliases:
            for leg in aliases[i].flights:
                occupied[j].update(range(leg.start // _DAY, leg.end // _DAY + 1))
    rows = []
    for i in result.filter(pl.col("reason") == "registration_overlap")["pia_icao"]:
        if len(targets.get(i, ())) != 1 or i not in aliases:
            continue
        j = next(iter(targets[i]))
        if j not in ordinary:
            continue
        seen = defaultdict(set)
        late = defaultdict(set)
        for a, b in _overlaps(aliases[i], ordinary[j]):
            for day, changes, extra in _flight_changes(a, b, root):
                if day not in occupied[j]:
                    seen[day].update(changes)
                    late[day].update(extra)
        for day, changes in seen.items():
            stamp = datetime.fromtimestamp(day * 86400, UTC).date()
            rows.append((i, j, stamp, len(changes), len(late[day] - changes)))
    return (
        pl.DataFrame(
            rows,
            schema={
                "pia_icao": pl.String,
                "registered_icao": pl.String,
                "day": pl.Date,
                "observed_changes": pl.UInt32,
                "delayed_identifications": pl.UInt32,
            },
            orient="row",
        )
        .filter(pl.len().over("registered_icao", "day") == 1)
        .sort("pia_icao", "day")
    )
