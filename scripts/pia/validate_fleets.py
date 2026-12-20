"""Stress-test the fleet stage on groups of ordinary aircraft.

Supply a disjoint selection with columns group and icao. Within each group
use aircraft sharing a base, model and category. Assume indistinguishable
equipment and changing flight numbers. These are conditional tests of the
schedule rule given known anchors, not estimates of catalogue precision.
"""

import argparse
import json
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import groupby, pairwise
from pathlib import Path
from random import Random
from types import SimpleNamespace

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.altimetry import Altitudes
from pia.anchors import Witnesses
from pia.callsign_series import _between, _paired_trips, callsign_series
from pia.equipment import Profile
from pia.excursions import bracketed_trips
from pia.fleet import fleet_assignments
from pia.history import (
    MAX_ROUTE_USERS,
    History,
    HistoryIndex,
    compare,
    compatible_histories,
    histories,
    prepare_history,
)
from pia.local import prepared_parts
from pia.plan_links import filed_pair
from pia.registered_series import repeated_switches

DAY = 86_400_000


def _series_split(h: History, rng: Random):
    """Four consecutive aliases, each active on 10–40 days, with both flanks."""
    days = sorted({s // DAY for s in h.starts})
    if len(days) < 42 or not h.valid:
        return None
    width = rng.randint(10, min(40, (len(days) - 2) // 4))
    start = rng.randint(1, len(days) - 4 * width - 1)
    cuts = [days[start + i * width] * DAY for i in range(5)]
    return cuts


def _series_parts(h: History, cuts: list[int], fixed: bool):
    """Use identical service IDs on all aircraft, never the original ID."""
    indices = [bisect_left(h.starts, t) for t in cuts]
    before, after = indices[0], indices[-1]
    root = None
    if before and after < len(h.starts):
        root = History(
            [
                leg._replace(callsign="SYN101" if fixed else "")
                for leg in h.flights[:before] + h.flights[after:]
            ]
        )
    blocks = {}
    for i, (a, b) in enumerate(pairwise(indices)):
        legs = h.flights[a:b]
        dates = sorted({leg.start // DAY for leg in legs})
        if len(dates) < 10:
            continue
        numbers = {
            day: "SYN101" if fixed else f"SYN{101 + j % 3}"
            for j, day in enumerate(dates)
        }
        blocks[i] = History(
            [
                leg._replace(
                    icao=f"alias-{i}", callsign=numbers[leg.start // DAY], ladd=False
                )
                for leg in legs
            ]
        )
    return root, blocks


def _series_predictions(root: History, blocks: dict[int, History]) -> set[str]:
    """Test the series rule conditional on a registration and a history winner."""
    aliases = {h.icao: h for h in blocks.values()}
    calls = defaultdict(set)
    for h in aliases.values():
        for c in h.specific:
            calls[c].add(h.icao)
    # Only the call index is needed. The group has exactly one ordinary
    # candidate, no additional broadcasts and no competing observed users.
    index = SimpleNamespace(
        aliases=aliases,
        by_callsign=calls,
        ordinary_by_callsign={c: {root.icao} for c in root.specific},
        route_users=Counter(root.routes.keys()),
    )
    registration = {blocks[0].icao: root.icao}
    history = {blocks[1].icao: root.icao}
    known = registration | history
    sources = Witnesses(
        direct=registration, registrations=registration, histories=history
    )
    profiles = dict.fromkeys(
        aliases.keys() | {root.icao}, Profile(1, 2, 2, True, True, 450, 39000)
    )
    matches = callsign_series(
        index,
        {root.icao: root},
        {},
        sources,
        known,
        aliases.keys() - known.keys(),
        {},
        profiles,
    )
    return {k for match in matches for k in match}


def series_trial(group: list[History], rng: Random):
    """Challenge each series with a same-group intruder and a wrong ordinary address."""
    if len(group) < 2:
        return
    for source in group:
        cuts = _series_split(source, rng)
        if cuts is None:
            continue
        rival = rng.choice([h for h in group if h is not source])
        slot = rng.choice([2, 3])
        for fixed, mode in ((True, "fixed"), (False, "rotating")):
            root, blocks = _series_parts(source, cuts, fixed)
            other, competing = _series_parts(rival, cuts, fixed)
            tests = {blocks[i].icao for i in (2, 3)}

            chosen = _series_predictions(root, blocks)
            yield (
                mode,
                Counter(
                    trials=1,
                    cases=len(tests),
                    assigned=len(chosen),
                    correct=len(chosen),
                    wrong=0,
                ),
            )
            # Only score the planted alias. Its real ordinary address is
            # absent while the two supplied anchors still name the source.
            if slot in competing:
                repl = _series_predictions(root, blocks | {slot: competing[slot]})
                wrong = int(competing[slot].icao in repl)
                yield (
                    mode + "_intruder",
                    Counter(trials=1, cases=1, assigned=wrong, correct=0, wrong=wrong),
                )
            # Remove the source and create the same gap on the lookalike.
            # Both earlier anchors now point at the wrong aircraft.
            if other:
                wrong = len(_series_predictions(other, blocks))
                yield (
                    mode + "_wrong_anchors",
                    Counter(
                        trials=1,
                        cases=len(tests),
                        assigned=wrong,
                        correct=0,
                        wrong=wrong,
                    ),
                )


def _split(h, cuts, rng, loss, home_only):
    """Keep short trips on the ordinary address amidst longer masked periods."""
    cutoffs = [day + rng.randint(-8, 8) for day in cuts]
    probability = rng.uniform(0.04, 0.23)
    trips = defaultdict(list)
    for k, leg in enumerate(h.flights):
        if k == 0 or leg.origin == h.base or (not home_only and rng.random() < 0.25):
            period = (
                -1
                if rng.random() < probability
                else bisect_right(cutoffs, leg.start // DAY)
            )
        if rng.random() >= loss:
            trips[period].append(leg)
    if len(trips[-1]) < 3:
        return None
    ordinary = History([leg._replace(callsign="") for leg in trips.pop(-1)])
    aliases = {}
    for period, legs in trips.items():
        if len(legs) < 6 or len({leg.start // DAY for leg in legs}) < 3:
            continue
        code = f"{h.icao}/{period}"
        alias = History(
            [
                leg._replace(icao=code, callsign=f"ABC{k % 10000}", ladd=False)
                for k, leg in enumerate(legs)
            ]
        )
        if (
            alias.base == h.base
            and alias.category == h.category
            and not alias.stale_timing
        ):
            aliases[code] = alias
    if len(aliases) < 2:
        return None
    known = rng.sample(sorted(aliases), rng.randint(1, min(3, len(aliases) - 1)))
    return ordinary, aliases, known


def variants(aliases, roots, known, truth, rng):
    """Vary the evidence available while keeping the same real flight times."""
    yield "complete", aliases, roots, known, aliases.keys() - known.keys()
    for aircraft in sorted(roots):
        omitted = {i for i, j in truth.items() if j == aircraft}
        others = {j: h for j, h in roots.items() if j != aircraft}
        fixed = {i: j for i, j in known.items() if j != aircraft}
        yield "absent", aliases, others, fixed, omitted
        i = rng.choice(sorted(omitted))
        subset = {k: h for k, h in aliases.items() if k not in omitted or i == k}
        yield "added", subset, others, fixed, {i}
        # Replace a peer active in the same period with the extra aircraft.
        options = sorted(
            k
            for k in subset.keys() - fixed.keys() - {i}
            if k.split("/")[-1] == i.split("/")[-1]
        )
        if options:
            swapped = subset.copy()
            del swapped[rng.choice(options)]
            yield "replaced", swapped, others, fixed, {i}
    # Assign a known alias to an incorrect, individually feasible aircraft.
    errors = [
        (i, j)
        for i in sorted(known)
        for j in sorted(roots)
        if j != known[i] and compatible_histories(aliases[i], roots[j])
    ]
    if errors:
        i, j = rng.choice(errors)
        yield (
            "bad_anchor",
            aliases,
            roots,
            known | {i: j},
            aliases.keys() - known.keys(),
        )


def _split_offsets(roots, aliases, truth, observations):
    """Never let the same measurement identify both sides of a masked pair."""
    recipients = defaultdict(set)
    for code, h in (roots | aliases).items():
        for f in h.flights:
            for day in {f.start // DAY, f.end // DAY}:
                recipients[truth.get(code, code), day].add(code)
    rows = [
        (next(iter(codes)), key[1], observations[key])
        for key, codes in recipients.items()
        if len(codes) == 1 and key in observations
    ]
    if not rows:
        return None
    frame = pl.DataFrame(
        rows, schema=["icao", "day", "offset_ft"], orient="row"
    ).with_columns(pl.col("day").cast(pl.Date))
    return Altitudes(frame)


def trial(group: list[History], rng: Random, observations=None):
    group = [
        h for h in group if h.valid and h.base and h.category and not h.stale_timing
    ]
    if len(group) < 2:
        return
    common = Counter((h.base, h.category) for h in group).most_common(1)[0][0]
    group = [h for h in group if (h.base, h.category) == common]
    first = min(h.starts[0] for h in group) // DAY
    span = max(h.flights[-1].end for h in group) // DAY - first
    if len(group) < 2 or span < 700:
        return
    periods = rng.randint(4, 7)
    cuts = [
        first + round(span * i / periods) + rng.randint(-30, 30)
        for i in range(1, periods)
    ]
    home_only = rng.random() < 0.75
    loss = rng.choice([0, 0, 0.05, 0.1, 0.2])
    aliases, roots, known, truth = {}, {}, {}, {}
    rng.shuffle(group)
    for h in group:
        if masked := _split(h, cuts, rng, loss, home_only):
            ordinary, parts, labels = masked
            roots[h.icao] = ordinary
            aliases.update(parts)
            known.update(dict.fromkeys(labels, h.icao))
            truth.update(dict.fromkeys(parts, h.icao))
            if len(roots) == 4:
                break
    if len(roots) < 2:
        return
    profiles = dict.fromkeys(
        aliases.keys() | roots.keys(), Profile(1, 2, 2, True, True, 450, 39000)
    )
    evidence = {
        i: [e for h in roots.values() if (e := compare(a, h)) is not None]
        for i, a in aliases.items()
    }
    offsets = (
        _split_offsets(roots, aliases, truth, observations) if observations else None
    )
    for mode, members, aircraft, fixed, tests in variants(
        aliases, roots, known, truth, rng
    ):
        # Keep the single remaining ordinary aircraft in a missing-target
        # challenge. The repeated switch rule can still select it.
        switches = repeated_switches(
            members,
            {i: [e for e in evidence[i] if e.real in aircraft] for i in members},
            fixed,
            fixed,
            tests,
            {},
            profiles,
            altitudes=offsets,
        )
        correct = sum(e.real == truth[i] for i, (e, _) in switches.items())
        yield (
            "switches_" + mode,
            Counter(
                trials=1,
                cases=len(tests),
                assigned=len(switches),
                correct=correct,
                wrong=len(switches) - correct,
            ),
        )
        if len(aircraft) < 2:
            continue
        choices = fleet_assignments(
            members,
            aircraft,
            fixed,
            fixed,
            members.keys() - fixed.keys(),
            {},
            profiles,
            altitudes=offsets,
        )
        assigned = choices.keys() & tests
        correct = sum(choices[i][0].real == truth[i] for i in assigned)
        yield (
            mode,
            Counter(
                trials=1,
                cases=len(tests),
                assigned=len(assigned),
                correct=correct,
                wrong=len(assigned) - correct,
                paired=sum(bool(choices[i].partner) for i in assigned),
                paired_wrong=sum(
                    bool(choices[i].partner) and choices[i].evidence.real != truth[i]
                    for i in assigned
                ),
                collateral_wrong=sum(
                    choices[i][0].real != truth[i] for i in choices.keys() - tests
                ),
            ),
        )


def _fixed_split(h: History, rng: Random):
    """Give two different aliases the same callsign on separate blocks of trips."""
    n = len(h.flights)
    if n < 25 or not h.valid or h.stale_timing:
        return None
    cut = rng.randint(n // 3, n * 2 // 3)
    ordinary = []
    aliases = []
    for part, legs in enumerate((h.flights[:cut], h.flights[cut:])):
        hidden = set()
        length = rng.randint(2, 8)
        for _ in range(rng.randint(2, 5)):
            start = rng.randrange(1, len(legs) - 2)
            hidden.update(range(start, min(len(legs) - 1, start + length)))
        code = f"{h.icao}/{part}"
        alias = []
        for k, leg in enumerate(legs):
            if k in hidden:
                alias.append(leg._replace(icao=code, callsign="SYN91", ladd=False))
            else:
                ordinary.append(leg._replace(callsign=""))
        if len({f.start // DAY for f in alias}) < 3:
            return None
        aliases.append(History(alias))
    return History(ordinary), aliases


def paired_trial(group, rng):
    """Give the same callsign and equipment to an unrelated, feasible successor."""
    tests = [parts for h in group if (parts := _fixed_split(h, rng))]
    for root, (first, true) in tests:
        for _, (_, later) in tests:
            if (
                first.flights[-1].end > later.starts[0]
                or root.flights[-1].end <= later.flights[-1].end
                or not compatible_histories(later, root)
            ):
                continue
            correct = later is true
            assigned = bool(_paired_trips(later, first, root))
            yield (
                "complete" if correct else "replaced",
                Counter(
                    cases=1,
                    assigned=int(assigned),
                    correct=int(assigned and correct),
                    wrong=int(assigned and not correct),
                ),
            )


def _rename(legs, part):
    return History(
        [
            f._replace(icao=f"{f.icao}/{part}", callsign=f"SYN9{part}", ladd=False)
            for f in legs
        ]
    )


def _filed_split(h, rng):
    """Split at an away stop and a second stop with an observed connection."""
    if not h.valid or h.stale_timing or not h.base:
        return None
    legs = h.flights
    n = len(legs)

    def stops(indices, days):
        return [
            j
            for j in indices
            if legs[j].origin
            and legs[j].origin == legs[j - 1].destination
            and legs[j].start - legs[j - 1].end <= days * DAY
        ]

    first = [
        j
        for j in stops(range(max(20, n // 5), min(n - 39, n // 2 + 1)), 3)
        if legs[j].origin != h.base
    ]
    if not first:
        return None
    start = rng.choice(first)
    second = stops(range(start + max(20, n // 6), n - 19), 30)
    if not second:
        return None
    stop = rng.choice(second)
    return (
        History([f._replace(callsign="") for f in legs[:start]]),
        _rename(legs[start:stop], 0),
        _rename(legs[stop:], 1),
    )


def filed_trial(group, rng):
    """Assume the repeated filing and all equipment checks passed.

    Give each rival only flights on the desired side of the switch. This
    tests geography when an unrelated candidate cannot be excluded on
    timing, including the case where the filing itself was misleading.
    """
    for h in group:
        parts = _filed_split(h, rng)
        if not parts:
            continue
        root, first, last = parts
        options = [("complete", root, last)]
        for rival in group:
            if rival is h or not rival.valid or rival.stale_timing:
                continue
            end = bisect_left(rival.starts, first.starts[0])
            if end and rival.flights[end - 1].end > first.starts[0]:
                end -= 1
            if end >= 20:
                options.append(("wrong_root", History(rival.flights[:end]), last))
            start = bisect_left(rival.starts, first.flights[-1].end)
            if len(rival.flights) - start >= 20:
                options.append(
                    ("wrong_successor", root, _rename(rival.flights[start:], 1))
                )
        for mode, ordinary, second in options:
            a, b = first.flights[-1], second.flights[0]
            if (
                not a.destination
                or a.destination != b.origin
                or b.start - a.end > 30 * DAY
                or first.base != second.base
                or first.base != ordinary.base
            ):
                continue
            assigned = bool(filed_pair(first, second, ordinary))
            yield (
                mode,
                Counter(
                    cases=1,
                    assigned=int(assigned),
                    correct=int(assigned and mode == "complete"),
                    wrong=int(assigned and mode != "complete"),
                ),
            )


def _stop_split(h: History, rng: Random):
    """Mask two successive intervals, keeping ordinary flights on both sides."""
    legs = h.flights
    n = len(legs)
    if n < 78 or not h.valid or h.stale_timing or not h.base:
        return None
    stops = [
        j
        for j in range(20, n - 42)
        if legs[j].origin
        and legs[j].origin == legs[j - 1].destination
        and legs[j].start - legs[j - 1].end <= 14 * DAY
    ]
    if not stops:
        return None
    left = rng.choice(stops)
    next_stops = [j for j in stops if left + 10 <= j <= left + n // 3]
    if not next_stops:
        return None
    middle = rng.choice(next_stops)
    right = min(n - 2, middle + rng.randint(10, n // 3))
    return (
        History([f._replace(callsign="") for f in legs[:left] + legs[right:]]),
        _rename(legs[left:middle], 0),
        _rename(legs[middle:right], 1),
    )


def _busy_routes(prepared: Path):
    """Count users over the full candidate pool, including non-fleet traffic."""
    counts = []
    for path in prepared_parts(prepared):
        frame = pl.read_parquet(path, hive_partitioning=False)
        routes = HistoryIndex._routes(prepare_history(frame))
        counts.append(routes.group_by("a", "b").len())
    common = (
        pl.concat(counts)
        .group_by("a", "b")
        .agg(pl.col("len").sum())
        .filter(pl.col("len") > MAX_ROUTE_USERS)
        .select("a", "b")
    )
    return set(common.iter_rows())


def connected_trial(group, rng, busy_routes, observations=None):
    """Give another aircraft the same callsign and the desired transfer stop.

    Treat both other aliases as confirmed and assume compatible equipment.
    Include substitutions of the ordinary address and of either alias.
    """
    for h in group:
        parts = _stop_split(h, rng)
        if not parts:
            continue
        root, first, last = parts
        options = [("complete", *parts)]
        # Only expose the rival in the interval left open by the
        # other two histories. Neighboring legs would give away the
        # substitution through a trivial overlap.
        cut = bisect_left(root.starts, first.starts[0])
        before = root.flights[cut - 1].end
        after = root.starts[cut]
        for rival in group:
            if rival is h or not rival.valid or rival.stale_timing:
                continue
            legs = rival.flights
            middle = bisect_left(rival.starts, last.starts[0])
            start = bisect_left(rival.starts, before)
            if (
                middle - start >= 10
                and legs[middle - 1].destination == last.flights[0].origin
            ):
                options.append(
                    ("wrong_first", root, _rename(legs[start:middle], 0), last)
                )
            left = bisect_left(rival.starts, first.starts[0])
            if left >= 20:
                left -= int(legs[left - 1].end > first.starts[0])
                if legs[left - 1].destination == first.flights[0].origin:
                    right = bisect_left(rival.starts, last.flights[-1].end)
                    other = History(legs[:left] + legs[right:])
                    options.append(("wrong_root", other, first, last))
            start = bisect_left(rival.starts, first.flights[-1].end)
            end = bisect_left(rival.starts, after)
            if (
                end - start >= 10
                and legs[start].origin == first.flights[-1].destination
            ):
                options.append(("wrong_last", root, first, _rename(legs[start:end], 1)))
        for mode, ordinary, a, b in options:
            if not (
                compatible_histories(a, ordinary)
                and compatible_histories(b, ordinary)
                and compatible_histories(a, b)
            ):
                continue
            heights = None
            if observations and ordinary.starts[0] < a.starts[0] and a.base == b.base:
                aliases = {x.icao: x for x in (a, b)}
                truth = {i: i.rsplit("/", 1)[0] for i in aliases}
                heights = _split_offsets(
                    {ordinary.icao: ordinary}, aliases, truth, observations
                )
            match = _between(
                ordinary,
                a,
                b,
                exclusive=True,
                altitudes=heights,
                busy_routes=busy_routes,
            )
            yield (
                mode,
                Counter(
                    cases=1,
                    assigned=int(bool(match)),
                    correct=int(bool(match) and mode == "complete"),
                    wrong=int(bool(match) and mode != "complete"),
                ),
            )


def _changing(legs, label):
    return History(
        [
            f._replace(icao=label, callsign=f"SIM{k + 100}", ladd=False)
            for k, f in enumerate(legs)
        ]
    )


def _brackets(h, start, end):
    """Put earlier and later trips on two settled aliases, retaining all legs."""
    flights = h.flights
    split = bisect_left(h.starts, start)
    if (
        not 0 < split < len(flights)
        or flights[split - 1].end > start
        or flights[split].start < end
        or flights[split - 1].destination != h.base
        or flights[split].origin != h.base
    ):
        return None
    # Choose breakpoints from the schedule alone, before looking at offsets.
    before = [
        k
        for k in range(max(1, split - 24), split - 5)
        if flights[k - 1].destination == flights[k].origin == h.base
    ]
    after = [
        k
        for k in range(split + 6, min(len(flights), split + 25))
        if flights[k - 1].destination == flights[k].origin == h.base
    ]
    if not before or not after:
        return None
    left, right = before[0], after[-1]
    return (
        History(flights[:left] + flights[right:]),
        _changing(flights[left:split], h.icao + "/before"),
        _changing(flights[split:right], h.icao + "/after"),
    )


def bracketed_trial(group, rng, observations, limit=25):
    """Hide a whole trip. Let any lookalike in the group supply either bracket."""
    profile = Profile(1, 2, 2, True, True, 550, 41000)
    jets = [
        History([f._replace(callsign="", ladd=True) for f in h.flights])
        for h in group
        if h.valid and h.category in {"A2", "A3"} and h.base and not h.stale_timing
    ]
    if len(jets) < 2:
        return
    for source in jets:
        flights = source.flights
        periods = []
        for k in range(12, len(flights) - 15):
            if flights[k].origin != source.base:
                continue
            days = set()
            stops = []
            for t in range(k, min(k + 12, len(flights) - 12)):
                if flights[t].end - flights[k].start > 30 * DAY:
                    break
                for d in (flights[t].start // DAY, flights[t].end // DAY):
                    if (source.icao, d) in observations:
                        days.add(d)
                if (
                    t >= k + 3
                    and flights[t].destination == source.base
                    and len(days) >= 3
                ):
                    stops.append(t + 1)
            if stops:
                periods.append((k, rng.choice(stops)))
        for left, right in rng.sample(periods, min(len(periods), limit)):
            test = _changing(flights[left:right], "masked")
            roots, aliases, known = {}, {test.icao: test}, {}
            for jet in jets:
                h = jet
                if jet is source:
                    h = History(flights[:left] + flights[right:])
                parts = _brackets(h, test.starts[0], test.flights[-1].end)
                if not parts:
                    continue
                roots[h.icao] = parts[0]
                for peer in parts[1:]:
                    aliases[peer.icao] = peer
                    known[peer.icao] = h.icao
            truth = known | {test.icao: source.icao}
            offsets = _split_offsets(roots, aliases, truth, observations)
            if offsets is None:
                continue
            for mode in ("complete", "absent"):
                available = roots.copy()
                if mode == "absent":
                    available.pop(source.icao, None)
                settled = {i: j for i, j in known.items() if j in available}
                visible = {i: aliases[i] for i in [test.icao, *settled]}
                proposals = bracketed_trips(
                    available,
                    visible,
                    settled,
                    settled,
                    {test.icao},
                    {},
                    dict.fromkeys(available.keys() | visible.keys(), profile),
                    offsets,
                )
                correct = bool(
                    proposals and proposals[test.icao][0].real == source.icao
                )
                yield (
                    mode,
                    Counter(
                        trials=1,
                        with_rival=bool(available.keys() - {source.icao}),
                        accepted=len(proposals),
                        correct=correct,
                        wrong=len(proposals) - correct,
                    ),
                )


def validate(
    prepared: Path,
    selection: Path,
    seed: int,
    altitudes: Path | None = None,
    *,
    paired_calls: bool = False,
    filed_pairs: bool = False,
    connected_stops: bool = False,
    bracketed: bool = False,
    callsign_groups: bool = False,
):
    if sum(
        [paired_calls, filed_pairs, connected_stops, bracketed, callsign_groups]
    ) > 1 or (
        altitudes is not None and (paired_calls or filed_pairs or callsign_groups)
    ):
        raise ValueError("Choose only one type of fleet challenge")
    if bracketed and altitudes is None:
        raise ValueError("Supply --altitudes to test bracketed trips")
    ids = pl.read_parquet(selection, columns=["group", "icao"]).sort("group", "icao")
    if (
        ids.is_empty()
        or ids.null_count().sum_horizontal().item()
        or ids["icao"].n_unique() != len(ids)
    ):
        raise ValueError("Select disjoint groups of ordinary aircraft")
    flights = pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
    observations = {}
    busy = _busy_routes(prepared) if connected_stops else set()
    if altitudes:
        values = pl.read_parquet(altitudes).filter(
            pl.col("icao").is_in(ids["icao"].implode())
        )
        observations = {
            (i, day): offset
            for i, day, offset in values.select(
                "icao", pl.col("day").cast(pl.Int32), "offset_ft"
            ).iter_rows()
        }
        if not observations or len(observations) != len(values):
            raise ValueError("Expected unique offsets for the selected aircraft")
    counts = defaultdict(Counter)
    errors = Counter()
    groups = [
        [code for _, code in rows]
        for _, rows in groupby(ids.iter_rows(), key=lambda r: r[0])
    ]
    rng = Random(seed)
    for start in range(0, len(groups), 300):
        batch = groups[start : start + 300]
        codes = [i for members in batch for i in members]
        rows = flights.filter(pl.col("icao").is_in(codes)).collect(engine="streaming")
        data = {h.icao: h for h in histories(prepare_history(rows))}
        if data.keys() != set(codes):
            raise ValueError("Selected address missing from prepared histories")
        for members in batch:
            failed = set()
            group = [data[i] for i in members]
            if callsign_groups:
                results = series_trial(group, rng)
            elif paired_calls:
                results = paired_trial(group, rng)
            elif filed_pairs:
                results = filed_trial(group, rng)
            elif connected_stops:
                results = connected_trial(group, rng, busy, observations)
            elif bracketed:
                results = bracketed_trial(group, rng, observations)
            else:
                results = trial(group, rng, observations)
            for mode, stats in results:
                counts[mode].update(stats)
                if stats["wrong"]:
                    failed.add(mode)
            errors.update(failed)
        print(start + len(batch), "groups processed", file=sys.stderr, flush=True)
    return {
        "seed": seed,
        "groups": len(groups),
        "aircraft": len(ids),
        "altitude_days": len(observations),
        "paired_calls": paired_calls,
        **({"callsign_groups": True} if callsign_groups else {}),
        "filed_pairs": filed_pairs,
        "connected_stops": connected_stops,
        "bracketed": bracketed,
        "results": counts,
        "groups_with_errors": errors,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--altitudes", type=Path)
    parser.add_argument(
        "--callsign-groups",
        action="store_true",
        help="Substitute another aircraft into a series of four aliases sharing flight IDs",
    )
    parser.add_argument(
        "--bracketed",
        action="store_true",
        help="Mask trips between two established aliases, then remove their true aircraft",
    )
    parser.add_argument(
        "--paired-calls",
        action="store_true",
        help="Test fixed callsign pairs with a genuine or unrelated second alias",
    )
    parser.add_argument(
        "--filed-pairs",
        action="store_true",
        help="Test repeated filing pairs with a substituted ordinary address or successor",
    )
    parser.add_argument(
        "--connected-stops",
        action="store_true",
        help="Substitute a lookalike into a chain of three neighboring addresses",
    )
    parser.add_argument("--seed", type=int, default=242871)
    print(json.dumps(validate(**vars(parser.parse_args())), indent=2, sort_keys=True))
