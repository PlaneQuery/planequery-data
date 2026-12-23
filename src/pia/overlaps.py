"""Aircraft evidence for addresses that cannot share a flight timeline.

Intervals in the flight table can enclose long gaps in reception. Distinguish
alternating transmissions from a direct track accompanied by a second radio.
Neither explains how to split, discard or merge the original flight rows.
"""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping
from itertools import pairwise
from math import atan2, degrees, hypot
from pathlib import Path
from typing import NamedTuple

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.handoffs import (
    _DAY,
    _change,
    _crossings,
    _flight_changes,
    _overlaps,
    _path,
    _Point,
    observed_handoffs,
    recording,
)
from pia.history import (
    Evidence,
    History,
    HistoryIndex,
    Leg,
    _distance,
    compare,
    compatible_histories,
)
from pia.rebroadcasts import displacement, matches
from pia.scoring import Policy, history_score
from pia.signature_model import SignatureModel


class _Support(NamedTuple):
    reason: str
    overlaps: int
    observed_changes: int = 0
    aligned_reports: int = 0
    aligned_days: int = 0


def _self_identifies(h: History) -> bool:
    return all(n_number_to_icao(f.callsign) == h.icao for f in h.flights)


def landing_queries(aliases: Mapping[str, History]) -> pl.DataFrame:
    """Restrict the relay search to repeated broadcasts of the alias itself."""
    return pl.DataFrame(
        [
            (i, f.destination, f.end)
            for i, h in aliases.items()
            if len(h.flights) >= 3 and h.valid and h.category and _self_identifies(h)
            for f in h.flights
            if f.destination
        ],
        schema={"pia": pl.String, "destination": pl.String, "arrival": pl.Int64},
        orient="row",
    )


def relay_candidates(queries: pl.DataFrame, legs: pl.DataFrame) -> dict[str, set[str]]:
    candidates = defaultdict(set)
    if not queries.height:
        return candidates
    near = (
        legs.select("icao", "destination", "end", "callsign")
        .filter(pl.col("callsign").str.starts_with("N"))
        .join(queries, on="destination")
        .filter((pl.col("end") - pl.col("arrival")).abs() <= 600_000)
    )
    for j, i, call in near.select("icao", "pia", "callsign").iter_rows():
        if n_number_to_icao(call) == j:
            candidates[j].add(i)
    return candidates


def possible_common_service(a: History) -> bool:
    """Necessary conditions on one side of a common-service comparison."""
    return bool(a.specific) and not a.changing_designators and len(a.routes) >= 10


def common_service(a: History, b: History) -> bool:
    """Restrict gap checks to spatially similar, non-scheduled histories."""
    return (
        a.category == b.category
        and bool(a.specific & b.specific)
        and possible_common_service(a)
        and not b.changing_designators
        and a.base == b.base
        and len(a.routes.keys() & b.routes.keys()) >= 10
    )


def _outside(
    a: History, b: History, collisions: list[tuple[Leg, Leg]]
) -> Evidence | None:
    """Require independent support after removing both sides of every overlap."""
    if not collisions:
        return None
    omit = {leg for pair in collisions for leg in pair}
    first = [f for f in a.flights if f not in omit]
    second = [f for f in b.flights if f not in omit]
    if not first or not second:
        return None
    return compare(History(first), History(second))


def _aligned(first: list[_Point], second: list[_Point]) -> int:
    """Count distinct, unambiguous times and veto any inconsistent report.

    Some relayed samples arrive in groups with identical timestamps. Even
    those observations must lie on the trajectory. They cannot add votes.
    """
    track, reports = [p.report() for p in first], [p.report() for p in second]
    times = [r.time for r in track]
    for p in reports:
        k = bisect_left(times, p.time)
        if not 0 < k < len(track):
            return 0
        a, b = track[k - 1], track[k]
        dt = b.time - a.time
        if not 0 < dt <= 40_000 or None in (a.altitude, b.altitude, p.altitude):
            return 0
        x, y = displacement(a, p)
        dx, dy = displacement(a, b)
        t = (p.time - a.time) / dt
        if (
            hypot(x - t * dx, y - t * dy) > 225
            or abs(p.altitude - a.altitude - t * (b.altitude - a.altitude)) > 125
        ):
            return 0
    n = len(matches(reports, track))
    return n if n * 5 >= len(reports) * 4 else 0


def _dual_reports(
    a: History, b: History, collisions: list[tuple[Leg, Leg]], e: Evidence, root: Path
) -> _Support | None:
    if not (
        _self_identifies(a)
        and _self_identifies(b)
        and e.switches == e.matches >= 2
        and e.fast
        and e.same_base
        and e.shared_airports >= 3
        and e.shared_routes
        and all(f.start <= g.start and g.end <= f.end for f, g in collisions)
    ):
        return None
    days = set()
    count = 0
    for f in a.flights:
        inside = [g for x, g in collisions if x == f]
        # Short intervals of ADS-R may never have become flight rows.
        relay = recording(f._replace(icao=b.icao), root, "adsr_icao")
        if not relay and not inside:
            continue
        direct = recording(f, root)
        if (
            not direct
            or not direct.covers(f)
            or not relay
            or f.start // _DAY != f.end // _DAY
            or direct.calls.keys() != {f.callsign}
            or len(relay.calls) != 1
            or n_number_to_icao(next(iter(relay.calls))) != b.icao
            or min(sum(direct.calls.values()), sum(relay.calls.values())) < 2
            or any(not relay.covers(g) for g in inside)
        ):
            return None
        n = _aligned(direct.points, relay.points)
        if n < (100 if inside else 8):
            return None
        count += n
        days.add(f.start // _DAY)
    if len(days) >= 2:
        return _Support("dual_reports", len(collisions), 0, count, len(days))
    return None


def _gap(x: _Point, y: _Point) -> str | None:
    """Check every crossover, including ones without a velocity report."""
    dt = (y.time - x.time) / 1000
    dx, dy = displacement(x.report(), y.report())
    distance = hypot(dx, dy)
    if dt >= 120:
        if distance > dt * 340:
            return None
        return "stop" if distance <= 5_000 else "gap"
    if (
        not 0 < dt <= 10
        or None in (x.altitude, y.altitude)
        or min(x.altitude, y.altitude) < 1500
        or abs(x.altitude - y.altitude) > 75 + dt * 60
    ):
        return None
    heading = degrees(atan2(dx, dy))
    check = False
    for r in (x, y):
        if None in (r.track, r.speed):
            continue
        if (
            not 90 <= r.speed <= 600
            or abs(distance - dt * r.speed * (1852 / 3600)) > 40
            or abs((r.track - heading + 180) % 360 - 180) > 8
        ):
            return None
        check = True
    return "air" if check else None


def _surrounding(f: Leg, g: Leg, root: Path):
    # A short track outside f may have been dropped by the flight builder.
    # Check the surrounding observations on the recorded days as well.
    start = max(min(f.start, g.start), f.start // _DAY * _DAY)
    end = min(max(f.end, g.end), (f.end // _DAY + 1) * _DAY - 1)
    return recording(f._replace(start=start, end=end), root)


def _interleaved(
    a: History,
    b: History,
    collisions: list[tuple[Leg, Leg]],
    e: Evidence,
    root: Path,
    registered: bool,
) -> _Support | None:
    if (
        e.matches < 4
        or e.shared_routes < 3
        or e.shared_airports < 8
        or not e.fast
        or e.speed_difference > 0.08
        or not a.speeds
        or not b.speeds
        or sum(n_number_to_icao(f.callsign) == b.icao for f in b.flights)
        < 0.75 * len(b.flights)
    ):
        return None
    # Without a direct registration, require an unusually long series of
    # rapid changes including away stops and a repeated service callsign.
    if not registered and not (
        common_service(a, b)
        and e.fast >= 10
        and e.matches >= 15
        and e.matches * 4 >= e.switches * 3
        and e.away_switch_airports >= 4
        and any(
            min(len(a.callsign_days[c]), len(b.callsign_days[c])) >= 2
            for c in a.specific & b.specific
        )
    ):
        return None
    witnessed = False
    airborne = set()
    for f, g in collisions:
        left, right = _surrounding(f, g, root), _surrounding(g, f, root)
        if not left or not right or not left.covers(f) or not right.covers(g):
            return None
        settings = ("nic_baro", "sda", "nac_v", "nav_modes", "nav_qnh")
        if any(
            getattr(left.profile, k) is None
            or getattr(left.profile, k) != getattr(right.profile, k)
            for k in settings
        ):
            return None
        for data in (left, right):
            for call in data.calls:
                if (code := n_number_to_icao(call)) and code not in (a.icao, b.icao):
                    return None
        witnessed |= any(
            n >= 3 and n_number_to_icao(c) == b.icao for c, n in left.calls.items()
        )
        checks = [
            (x.time, _gap(x, y)) for x, y in _crossings(left.points, right.points)
        ]
        if len(checks) < 2 or any(kind is None for _, kind in checks):
            return None
        changes = {t for t, kind in checks if kind == "air"}
        if not any(kind == "stop" for _, kind in checks) and len(changes) < 3:
            return None
        airborne.update(changes)
    if registered and not (
        (len(airborne) >= 3 and max(airborne) - min(airborne) >= 60_000)
        or (
            witnessed
            and len(
                {
                    f.start // _DAY
                    for f in a.flights
                    if n_number_to_icao(f.callsign) == b.icao
                }
            )
            >= 3
        )
    ):
        return None
    return _Support("interleaved_tracks", len(collisions), len(airborne))


def _endpoints(f: Leg, g: Leg) -> list[tuple[int, Leg]]:
    """Turn each endpoint into a zero-length leg for distance comparisons."""
    endpoints = []
    for leg in (f, g):
        endpoints.append(
            (leg.start, leg._replace(last_lat=leg.first_lat, last_lon=leg.first_lon))
        )
        endpoints.append(
            (leg.end, leg._replace(first_lat=leg.last_lat, first_lon=leg.last_lon))
        )
    return sorted(endpoints, key=lambda r: r[0])


def _reachable(f: Leg, g: Leg) -> bool:
    """Can a single aircraft visit all four recorded endpoints in order?"""
    return all(
        t < u and _distance(x, y) <= 0.5 + 1100 * (u - t) / 3_600_000
        for (t, x), (u, y) in pairwise(_endpoints(f, g))
    )


def _in_flight(f: Leg, g: Leg) -> bool:
    """Could both overlapping rows be fragments of one continuous flight?

    Two aircraft serving the same route can pass the upper speed limit
    check. Require forward progress even between the two departures and
    the two arrivals, and little detour through the intermediate points.
    """
    points = _endpoints(f, g)
    direct = _distance(points[0][1], points[-1][1])
    if direct < 100:
        return False
    path = 0.0
    for (t, x), (u, y) in pairwise(points):
        km = _distance(x, y)
        hours = (u - t) / 3_600_000
        if km < 5 or not 150 * hours <= km <= 1100 * hours:
            return False
        path += km
    return path <= 1.15 * direct


def _corroborated_tracks(
    a: History,
    b: History,
    collisions: list[tuple[Leg, Leg]],
    signatures: SignatureModel,
    *,
    filed_transition: bool = False,
) -> bool:
    """Require support outside every day used to explain a track overlap.

    Remove the conflicting days on both sides and strip the flight IDs.
    The remaining airport connections must either repair gaps or support
    a one-way change of address independently of the flight ID. Exclude
    the same days from the equipment comparison.
    """
    omit = {
        day
        for f, g in collisions
        for day in range(min(f.start, g.start) // _DAY, max(f.end, g.end) // _DAY + 1)
    }

    def remaining(h):
        return [
            f._replace(callsign="")
            for f in h.flights
            if omit.isdisjoint(range(f.start // _DAY, f.end // _DAY + 1))
        ]

    first, second = remaining(a), remaining(b)
    if not first or not second:
        return False
    e = compare(History(first), History(second))
    if (
        not e
        or e.stale_timing
        or e.implausible_switch
        or e.unconfirmed_stop
        or not e.same_base
    ):
        return False
    if filed_transition:
        # A permanent change can have no connecting flights left. Require
        # a broad route match and stronger equipment similarity instead.
        if e.switches != 1 or e.shared_airports < 10 or e.shared_routes < 5:
            return False
    elif (
        not e.fast
        or not e.away_switch_airports
        or e.matches < 4
        or e.shared_routes < 3
        or e.breaks <= e.switches - e.matches
        or history_score(e) < 2 * Policy.minimum_score
    ):
        return False
    score = signatures.score_without_days(e, omit, minimum_days=10)
    return score is not None and score >= (2 if filed_transition else 1)


def _filed_transition(
    index: HistoryIndex,
    a: History,
    b: History,
    collisions: list[tuple[Leg, Leg]],
    e: Evidence,
    dates: set[int],
) -> bool:
    """A change to a unique flight ID, then direct filings on later flights.

    The first alias flight and the last ordinary flight must both be
    among the overlaps. No intervening ordinary flight can be unexplained.
    """
    call = a.flights[0].callsign
    if (
        not e.same_base
        or e.shared_routes < 5
        or e.shared_airports < 10
        or len(call) < 5
        or index.by_callsign.get(call) != {a.icao}
        or index.ordinary_by_callsign.get(call) != {b.icao}
        or any(f.callsign != call for f in a.flights)
        or not b.ladd
        or sum(n_number_to_icao(f.callsign) == b.icao for f in b.flights)
        < 0.75 * len(b.flights)
    ):
        return False
    if collisions[0][0] != a.flights[0] or collisions[-1][1] != b.flights[-1]:
        return False
    shared = {g for _, g in collisions}
    if any(g.end > a.starts[0] and g not in shared for g in b.flights):
        return False
    # The ordinary address already used this ID regularly before the switch.
    before = {t for t in b.callsign_days[call] if 0 < a.starts[0] // _DAY - t <= 30}
    after = {f.start // _DAY for f in a.flights if f.start > b.flights[-1].end} & dates
    return len(before) >= 3 and len(after) >= 10 and max(after) - min(after) >= 60


def _supported_overlaps(
    index: HistoryIndex,
    a: History,
    b: History,
    collisions: list[tuple[Leg, Leg]],
    e: Evidence,
    root: Path,
    dates: set[int],
    signatures: SignatureModel | None,
) -> _Support | None:
    """Identify the aircraft even if some dates have no local traces.

    Missing coverage supplies no votes. Screen every leg, including the
    unobserved ones. An unreadable or incomplete recording on an available
    day is a veto. Only direct ADS-B can supply a positive handoff.
    """
    if (
        not a.speeds
        or not b.speeds
        or e.speed_difference > 0.08
        or e.shared_routes < 2
        or len({f.start // _DAY for f, _ in collisions}) < 2
        or any(
            not f.callsign or f.callsign != g.callsign or not _reachable(f, g)
            for f, g in collisions
        )
    ):
        return None
    seen = set()
    days = set()
    for f, g in collisions:
        start = min(f.start, g.start) // _DAY
        end = max(f.end, g.end) // _DAY
        if not any(
            _path(root, day, a.icao).parent.parent.is_dir()
            for day in range(start, end + 1)
        ):
            continue
        tracks = []
        for leg in (f, g):
            data = recording(leg, root, ("adsb_icao", "tisb_icao"))
            if not data or not data.covers(leg) or data.calls.keys() != {leg.callsign}:
                return None
            tracks.append(data.points)
        if any(_change(x, y) is None for x, y in _crossings(*tracks)):
            return None
        for day, direct, delayed in _flight_changes(f, g, root):
            days.add(day)
            seen.update(direct | delayed)
    if _filed_transition(index, a, b, collisions, e, dates):
        if (
            signatures is not None
            and all(_in_flight(f, g) for f, g in collisions)
            and _corroborated_tracks(
                a, b, collisions, signatures, filed_transition=True
            )
        ):
            return _Support("corroborated_filings", len(collisions))
        return _Support("filed_transition", len(collisions))
    if len(days) >= 2 and len(seen) >= 4 and e.matches >= 20 and common_service(a, b):
        return _Support("repeated_handoffs", len(collisions), len(seen))
    # A single out-and-back change also needs the same registration
    # explicitly broadcast on many flights unrelated to the overlaps.
    outside = {f for f, _ in collisions}
    named = {
        f.start // _DAY
        for f in a.flights
        if f not in outside and n_number_to_icao(f.callsign) == b.icao
    }
    if (
        len(seen) >= 2
        and {code for _, _, code in seen} == {a.icao, b.icao}
        and len(named - days) >= 5
        and _self_identifies(b)
        and e.same_base
        and e.matches >= 5
        and e.switches <= e.matches + 1
    ):
        return _Support("registered_handoffs", len(collisions), len(seen))
    return None


def overlap_links(
    result: pl.DataFrame,
    index: HistoryIndex,
    ordinary: Mapping[str, History],
    targets: Mapping[str, set[str]],
    candidates: Mapping[str, set[str]],
    root: Path | None,
    forbidden: Mapping[str, str],
    filing_dates: Mapping[tuple[str, str], set[int]],
    signatures: SignatureModel | None = None,
) -> pl.DataFrame:
    """Report distinct, corroborated identities outside the accepted timeline."""
    schema = {
        "pia_icao": pl.String,
        "registered_icao": pl.String,
        "reason": pl.String,
        "overlaps": pl.UInt32,
        "observed_changes": pl.UInt32,
        "aligned_reports": pl.UInt32,
        "aligned_days": pl.UInt32,
    }
    if root is None:
        return pl.DataFrame(schema=schema)
    aliases = index.aliases
    occupied = defaultdict(list)
    for i, j in (
        result.filter("accepted").select("pia_icao", "predicted_icao").iter_rows()
    ):
        occupied[j].append(i)
    direct = {
        (i, j): _Support("observed_handoffs", count, changes)
        for i, j, count, changes in observed_handoffs(
            result, aliases, ordinary, targets, root
        ).iter_rows()
    }
    rows = []
    for i, reason in (
        result.filter(~pl.col("accepted")).select("pia_icao", "reason").iter_rows()
    ):
        if i not in aliases or reason not in {
            "registration_overlap",
            "no_candidate",
            "weak_evidence",
            "uncertain_history",
        }:
            continue
        a = aliases[i]
        registered = targets.get(i, set())
        if len(registered) > 1 or not a.callsigns:
            continue
        for j in registered or candidates.get(i, ()):
            if (
                j not in ordinary
                or forbidden.get(i) == j
                or any(
                    k not in aliases or not compatible_histories(a, aliases[k])
                    for k in occupied[j]
                )
            ):
                continue
            support = direct.get((i, j))
            if support is None:
                b = ordinary[j]
                collisions = list(_overlaps(a, b))
                e = _outside(a, b, collisions)
                if not e or e.stale_timing:
                    continue
                support = _interleaved(a, b, collisions, e, root, bool(registered))
                if (
                    support
                    and support.observed_changes < 2
                    and signatures is not None
                    and _corroborated_tracks(a, b, collisions, signatures)
                ):
                    support = support._replace(reason="corroborated_tracks")
                if not support and registered:
                    support = _supported_overlaps(
                        index,
                        a,
                        b,
                        collisions,
                        e,
                        root,
                        filing_dates.get((i, j), set()),
                        signatures,
                    )
                if not support and not registered:
                    support = _dual_reports(a, b, collisions, e, root)
            if support:
                rows.append((i, j, *support))
    return (
        pl.DataFrame(rows, schema=schema, orient="row")
        .filter(pl.len().over("pia_icao") == 1, pl.len().over("registered_icao") == 1)
        .sort("pia_icao")
    )


def identity_matches(
    decisions: pl.DataFrame, links: pl.DataFrame | None
) -> pl.DataFrame:
    """One address per identity, including corroborated overlapping transmissions.

    Supply conservative_selection() and overlap_links() for the same solve.
    For intersecting flight records require two observed airborne changes,
    repeated alignment, or a transition backed by independent route and
    equipment evidence. A consistent flight plan alone cannot qualify.
    Only timeline_compatible rows may be used to combine flights.
    """
    columns = ["pia_icao", "predicted_icao", "reason", "scope_start", "scope_end"]
    if "in_catalogue" in decisions:
        columns.append("in_catalogue")
    selected = decisions.filter("conservative")
    if (
        decisions["pia_icao"].n_unique() != len(decisions)
        or not selected["accepted"].fill_null(False).all()
        or selected["predicted_icao"].null_count()
        or selected.filter(
            pl.any_horizontal(pl.col("scope_start", "scope_end").is_not_null())
        ).height
    ):
        raise ValueError("Expected one unscoped conservative decision per alias")
    normal = selected.select(*columns, timeline_compatible=pl.lit(True))
    if links is None or links.is_empty():
        return normal.sort("pia_icao")
    # Validate all links before applying the extra evidence requirement.
    if (
        links["pia_icao"].n_unique() != len(links)
        or links["registered_icao"].n_unique() != len(links)
        or links["registered_icao"].null_count()
        or not set(links["pia_icao"])
        <= set(decisions.filter(~pl.col("accepted"))["pia_icao"])
        or set(links["registered_icao"]) & set(decisions["pia_icao"])
    ):
        raise ValueError("Expected unique overlap links for unassigned aliases")
    observed = links.filter(
        pl.col("overlaps") > 0,
        (pl.col("observed_changes") >= 2)
        | pl.col("reason").is_in(["corroborated_tracks", "corroborated_filings"])
        | ((pl.col("aligned_reports") >= 100) & (pl.col("aligned_days") >= 2)),
    )
    extra = (
        decisions.drop("predicted_icao", "reason")
        .join(
            observed.select(
                "pia_icao", "reason", pl.col("registered_icao").alias("predicted_icao")
            ),
            on="pia_icao",
            validate="1:1",
        )
        .select(*columns, timeline_compatible=pl.lit(False))
    )
    return pl.concat([normal, extra], how="vertical_relaxed").sort("pia_icao")
