"""Check simultaneous direct broadcasts beyond the extracted flight intervals."""

import gzip
import re
import zlib
from array import array
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import orjson

from pia.anchors import withdraw_unsupported
from pia.handoffs import _path
from pia.history import History, distance_km
from pia.scoring import Decision

_DAY = 86_400_000


def _positions(root: Path, day: int, code: str) -> list[tuple[int, float, float]]:
    """Use only direct positions on this UTC day. Never read the callsign."""
    if not re.fullmatch("[0-9a-f]{6}", code):
        return []
    try:
        doc = orjson.loads(gzip.decompress(_path(root, day, code).read_bytes()))
        if doc["icao"] != code or not isinstance(doc["trace"], list):
            return []
        points = []
        for row in doc["trace"]:
            if not isinstance(row, list) or len(row) < 10 or row[9] != "adsb_icao":
                continue
            t = round((doc["timestamp"] + row[0]) * 1000)
            x, y = row[1:3]
            if t // _DAY == day and -90 <= x <= 90 and -180 <= y <= 180:
                points.append((t, x, y))
        return sorted(points)
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        zlib.error,
    ):
        return []


def _separate(first, second) -> bool:
    """Require simultaneous, separated reports on three occasions over 30 seconds."""
    i = j = count = 0
    last = None
    while i < len(first) and j < len(second):
        t, x, y = first[i]
        u, a, b = second[j]
        if t < u - 2000:
            i += 1
            continue
        if u < t - 2000:
            j += 1
            continue
        i += 1
        j += 1
        # A two-second timing difference accounts for under a kilometre
        # even at 1,500 km/h. Leave room for timestamp and location errors.
        if last is not None and min(t, u) - last < 15_000:
            continue
        if distance_km(x, y, a, b) > 5:
            last = min(t, u)
            count += 1
            if count == 3:
                return True
    return False


def _dates(history: History) -> set[int]:
    return {t // _DAY for f in history.flights for t in (f.start, f.end)}


class TrackConflicts:
    """Store flight dates, opening tracks only for final assignments.

    The extractor can stop a flight on landing while the aircraft is still
    taxiing. This leaves a short gap in which a different aircraft at the
    same airport appears to be a plausible continuation. Missing tracks and
    isolated bad reports provide no evidence either way.
    """

    def __init__(self, root: Path, aliases: dict[str, History]):
        self.root = root
        self.days = {i: _dates(h) for i, h in aliases.items()}
        self.ordinary: dict[str, array] = {}
        self.checked: dict[tuple[str, str], bool] = {}

    def observe(self, history: History) -> None:
        # A compact list per candidate keeps the cost proportional to observed days.
        self.ordinary[history.icao] = array("q", _dates(history))

    def conflict(self, i: str, j: str) -> bool:
        pair = (i, j)
        if pair not in self.checked:
            other = self.days.get(j) or self.ordinary.get(j)
            if other is None:
                # A later batch may introduce this ordinary address.
                return False
            days = self.days[i].intersection(other)
            self.checked[pair] = any(
                (a := _positions(self.root, day, i))
                and (b := _positions(self.root, day, j))
                and _separate(a, b)
                for day in sorted(days)
            )
        return self.checked[pair]

    def screen(self, choices: dict[str, Decision]) -> None:
        """Withhold physical contradictions and their dependents without promoting alternatives."""
        groups = defaultdict(list)
        rejected = set()
        for i, d in choices.items():
            if not d.accepted:
                continue
            if i not in self.days:
                continue
            if d.reason != "known" and self.conflict(i, d.predicted_icao):
                rejected.add(i)
            else:
                groups[d.predicted_icao].append(i)
        for aliases in groups.values():
            for i, j in combinations(sorted(aliases), 2):
                if self.conflict(i, j):
                    for k in (i, j):
                        if choices[k].reason != "known":
                            rejected.add(k)
        for i in rejected:
            choices[i].reason = "conflicting_tracks"
        if rejected:
            withdraw_unsupported(choices)
