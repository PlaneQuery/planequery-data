"""Optional transponder characteristics from existing local readsb traces."""

import gzip
import zlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite, log
from pathlib import Path

import orjson

_FIELDS = ("nic_baro", "sda", "nac_v")


@dataclass(frozen=True, slots=True)
class Profile:
    nic_baro: int | None
    sda: int | None
    nac_v: int | None
    nav_modes: bool
    nav_qnh: bool
    max_speed: float
    max_height: float


def _mode(values):
    votes = Counter(value for value in values if value is not None)
    return max(votes, key=votes.get, default=None)


def daily_profile(path: Path) -> Profile | None:
    """Read a single local trace. Missing or malformed files supply no evidence."""
    try:
        document = orjson.loads(gzip.decompress(path.read_bytes()))
    except (OSError, EOFError, ValueError, zlib.error):
        return None
    rows = document.get("trace") if isinstance(document, dict) else None
    if not isinstance(rows, list) or not rows:
        return None
    metadata = []
    speed = height = 0.0
    for row in rows:
        if not isinstance(row, list) or len(row) < 5:
            continue
        if len(row) > 8 and isinstance(row[8], dict):
            metadata.append(row[8])
        if isinstance(row[4], (int, float)) and isfinite(row[4]):
            speed = max(speed, row[4])
        if isinstance(row[3], (int, float)) and isfinite(row[3]):
            height = max(height, row[3])
    return Profile(
        *(
            _mode(m[key] for m in metadata if isinstance(m.get(key), int))
            for key in _FIELDS
        ),
        sum("nav_modes" in m for m in metadata) > 1,
        sum("nav_qnh" in m for m in metadata) > 1,
        speed,
        height,
    )


def combine_profiles(days: Iterable[Profile]) -> Profile | None:
    """Take one equipment vote per day so longer traces cannot dominate."""
    rows = list(days)
    modes = [_mode(getattr(row, key) for row in rows) for key in _FIELDS]
    if all(v is None for v in modes):
        return None
    return Profile(
        *modes,
        any(row.nav_modes for row in rows),
        any(row.nav_qnh for row in rows),
        max(row.max_speed for row in rows),
        max(row.max_height for row in rows),
    )


def compatibility(a: Profile | None, b: Profile | None) -> float:
    """Common settings supply little support. Inconsistencies count more."""
    if not a or not b:
        return 0
    score = 0.0
    for name in (*_FIELDS, "nav_modes", "nav_qnh"):
        first, second = getattr(a, name), getattr(b, name)
        if first is not None and second is not None:
            if first != second:
                score -= 4
            elif name in ("nac_v", "nav_modes", "nav_qnh"):
                score += 1
    if a.max_speed > 0 and b.max_speed > 0:
        ratio = abs(log(a.max_speed / b.max_speed))
        score += 1 if ratio < 0.11 else -min(10, 12 * max(0, ratio - 0.25))
    if a.max_height > 0 and b.max_height > 0:
        difference = abs(a.max_height - b.max_height)
        if difference <= 3000:
            score += 1
        elif difference >= 18000:
            score -= 3
    return score
