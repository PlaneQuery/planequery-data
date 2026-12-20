"""First-day discrepancies in otherwise repeated broadcasts of the alias itself."""

from collections import defaultdict
from collections.abc import Mapping
from itertools import combinations
from typing import NamedTuple

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.equipment import Profile, compatibility
from pia.history import _DAY_MS, Evidence, History, _distance, canonical_icao, compare
from pia.signature_model import SignatureModel


class Corrections(NamedTuple):
    shortened: dict[str, str]
    previous: dict[str, str]
    omitted_digit: frozenset[str] = frozenset()


def _omitted_digit(alias: History) -> bool:
    """A doubled digit in the alias allocation was entered just once.

    Limit this check to one initial flight followed by a consistent flight
    ID on different days. The corrected number would identify the alias
    itself and supplies no evidence for any other aircraft.
    """
    if not alias.valid or len(alias.flights) < 3 or len(alias.callsigns) != 2:
        return False
    call = alias.flights[0].callsign
    if len(call) != 5 or not n_number_to_icao(call):
        return False
    later = alias.flights[1:]
    return (
        len(alias.specific) == 1
        and all(f.callsign in alias.specific for f in later)
        and later[0].start // _DAY_MS != later[-1].start // _DAY_MS
        and any(
            c.isdigit() and n_number_to_icao(call[:k] + c + call[k:]) == alias.icao
            for k, c in enumerate(call)
        )
    )


def corrections(
    aliases: Mapping[str, History], observations: pl.DataFrame | None
) -> Corrections:
    """Identify first-day entry mistakes during a change of address.

    A shortened N-number may be another valid allocation. An overlong
    one may contain a previous callsign. Neither is trusted in isolation.
    """
    result = Corrections(
        {}, {}, frozenset(i for i, h in aliases.items() if _omitted_digit(h))
    )
    if observations is None or not {"day", "observations"} <= set(observations.columns):
        return result
    by_code = defaultdict(list)
    for i, value, day, n in observations.select(
        "pia_icao",
        "callsign",
        pl.col("day").cast(pl.Date, strict=False).cast(pl.Int32),
        pl.col("observations").cast(pl.Int64, strict=False),
    ).iter_rows():
        if i and value and (code := canonical_icao(i)) in aliases:
            call = value.strip().upper()
            if call.startswith("N"):
                by_code[code].append((call, day, n))

    stable = {}
    for i, reports in by_code.items():
        h = aliases[i]
        self_days = {
            f.start // _DAY_MS for f in h.flights if n_number_to_icao(f.callsign) == i
        }
        actual = {
            day
            for call, day, n in reports
            if day in self_days and n and n >= 20 and n_number_to_icao(call) == i
        }
        if len(actual) >= 2 and h.valid and not h.stale_timing:
            stable[i] = actual

    for i, days in stable.items():
        h = aliases[i]
        first = h.starts[0] // _DAY_MS
        if min(days) <= first:
            continue
        stray = [
            (call, d, n) for call, d, n in by_code[i] if n_number_to_icao(call) != i
        ]
        if len(stray) != 1:
            continue
        call, day, count = stray[0]
        if day != first or not count or count < 20:
            continue
        if len(call) == 5 and (other := n_number_to_icao(call)):
            if (
                any(
                    len(c) == 6 and c.startswith(call) and n_number_to_icao(c) == i
                    for c in h.callsigns
                )
                and all(
                    f.start // _DAY_MS == first for f in h.flights if f.callsign == call
                )
                and h.flights[0].callsign == call
            ):
                result.shortened[i] = other
        elif len(call) in (7, 8) and call[6:].isdigit():
            prior = n_number_to_icao(call[:6])
            if (
                prior != i
                and len(stable.get(prior, ())) >= 3
                and len(days) >= 3
                and max(stable[prior]) < first
                and all(n_number_to_icao(f.callsign) == i for f in h.flights)
            ):
                result.previous[i] = prior
    return result


def corroborated_prefix(
    alias: History,
    prior: History,
    ordinary: History,
    profiles: Mapping[str, Profile],
    signatures: SignatureModel,
) -> Evidence | None:
    """Require the same route, compatible equipment and a short break at home."""
    group = (alias, prior, ordinary)
    if (
        min(len(h.flights) for h in group) < 20
        or any(not h.category or h.changing_designators for h in group)
        or ordinary.flights[-1].end > prior.starts[0]
        or prior.flights[-1].end > alias.starts[0]
        or _distance(prior.flights[-1], alias.flights[0]) > 20
        or prior.flights[-1].destination != alias.base
        or len(alias.airports.keys() & prior.airports.keys() & ordinary.airports.keys())
        < 5
        or not (alias.routes.keys() & prior.routes.keys() & ordinary.routes.keys())
    ):
        return None
    pairs = []
    for a, b in combinations(group, 2):
        e = compare(a, b)
        if (
            not e
            or e.stale_timing
            or compatibility(profiles.get(a.icao), profiles.get(b.icao)) < 4
        ):
            return None
        pairs.append(e)
    neighbor, candidate, root = pairs
    if (
        not neighbor.same_base
        or not neighbor.matches
        or neighbor.longest_hours > 35 * 24
        or root.shared_airports < 10
        or root.shared_routes < 4
        or not all(score >= 2.5 for score in signatures.scores(pairs))
    ):
        return None
    return candidate
