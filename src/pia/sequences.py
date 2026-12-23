"""Recognize coordinated address changes across one densely interleaved schedule.

Short aliases can complete a longer sequence of flights even when none of
them alone can bridge the gap in the ordinary aircraft's history. Require
repeated returns to the ordinary address and evidence away from its usual
airport. A long, internally consistent sequence can otherwise attach to an
unrelated aircraft that happens to be idle.
"""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping
from itertools import groupby, pairwise
from math import isfinite
from typing import NamedTuple

from networkx.utils import UnionFind

from pia.equipment import Profile, compatibility
from pia.history import (
    Evidence,
    History,
    Leg,
    _distance,
    combined_history,
    compare,
    histories_overlap,
)
from pia.sequence_fit import Fit, JointFit, SequenceFit, Timeline

_HOUR = 3_600_000
_DAY = 24 * _HOUR
_MIN_ALIASES = 5
_MAX_TIMELINE_VARIABLES = 25_000


class SequenceMatch(NamedTuple):
    evidence: Evidence
    gain: float
    margin: float
    adjustment: float


def _same_airport(a: Leg, b: Leg) -> bool:
    return bool(a.destination and a.destination == b.origin)


def _regular_airports(anchor: History, flights: list[Leg]) -> set[str]:
    """A shuttle may use either end as its most frequent airport.

    A different airport can become the primary one once hidden legs
    rejoin the schedule. Do not treat a handoff at such a common stop
    as independent evidence of an away trip.
    """
    counts = Counter(
        airport for f in flights for airport in (f.origin, f.destination) if airport
    )
    frequent = {k for k, count in counts.items() if 3 * count >= 2 * len(flights)}
    # A shuttle with side trips can use both terminals on most flights
    # without either one reaching two thirds. Require repeated use of
    # both ends before counting the less frequent stop as another base.
    terminals = {
        k for k, count in counts.items() if count >= 10 and 2 * count >= len(flights)
    }
    if len(terminals) >= 2:
        frequent.update(terminals)
    if anchor.base:
        frequent.add(anchor.base)
    return frequent


def _transition(a: Leg, b: Leg, anchor: History) -> float:
    """Score a single adjacency. This is applied to both sides of a merge."""
    hours = (b.start - a.end) / _HOUR
    distance = _distance(a, b)
    prompt = 3 / (1 + hours / 100)
    if _same_airport(a, b):
        # Discount the aircraft's most frequent airport. A matching
        # terminal area can help, but cannot establish a switch by itself.
        weight = 0.6 if a.destination == anchor.base else 2.0
        proximity = 2.5 / (1 + distance / 0.12) + 0.5 / (1 + distance)
        return weight + prompt + proximity + 0.75 * (hours < 6)
    if distance < 15:
        return 0.25 * prompt
    if not a.destination or not b.origin:
        return -2
    if 40 + 1300 * hours < distance < 20_000:
        return -25
    return -(3 + prompt + min(3, distance / 500))


def _prior(a: History, anchor: History, adjustment: float) -> float:
    """Charge once per added address, irrespective of the number of flights."""
    common = anchor.airports.keys() & a.airports.keys()
    routes = anchor.routes.keys() & a.routes.keys()
    share = sum(
        min(a.airports[k] / len(a.flights), anchor.airports[k] / len(anchor.flights))
        for k in sorted(common)
    )
    geography = min(2, len(routes) * 0.55) + min(1.5, len(common) * 0.35)
    geography += share + anchor.airports.get(a.base, 0) / len(anchor.flights)
    speed = 0
    if a.speeds and anchor.speeds:
        diff = min(abs(x / y - 1) for x, y in zip(a.speeds, anchor.speeds))
        speed = 16 * max(0, diff - 0.2)
    return geography + adjustment - 5 - speed - 3 * (not common) - 2 * (not anchor.ladd)


def _reachable(anchor: History, options: Mapping[str, History]) -> set[str]:
    """Connect possible airport handoffs inside each fixed gap before fitting."""
    gaps = defaultdict(list)
    for h in options.values():
        for leg in h.flights:
            gaps[bisect_left(anchor.starts, leg.start)].append(leg)
    links = defaultdict(set)
    for pos, flights in gaps.items():
        flights.sort(key=lambda f: f.start)
        if pos:
            flights.insert(0, anchor.flights[pos - 1]._replace(icao=anchor.icao))
        if pos < len(anchor.flights):
            flights.append(anchor.flights[pos]._replace(icao=anchor.icao))
        arrivals = defaultdict(list)
        for b in flights:
            for a in arrivals.get(b.origin, ()):
                if a.icao != b.icao and 0 <= b.start - a.end <= 90 * _DAY:
                    links[a.icao].add(b.icao)
                    links[b.icao].add(a.icao)
            if b.destination:
                arrivals[b.destination].append(b)
    seen = {anchor.icao}
    todo = [anchor.icao]
    while todo:
        new = links[todo.pop()] - seen
        todo.extend(new)
        seen.update(new)
    return seen - {anchor.icao}


def _candidates(
    anchor: History,
    aliases: Mapping[str, History],
    accepted: Mapping[str, str],
    forbidden: Mapping[str, str],
) -> dict[str, History]:
    candidates = {}
    for i, h in aliases.items():
        if (
            accepted.get(i, anchor.icao) != anchor.icao
            or forbidden.get(i) == anchor.icao
            or not h.valid
            or h.stale_timing
            or h.category != anchor.category
            or h.starts[0] > anchor.flights[-1].end + 180 * _DAY
            or h.flights[-1].end < anchor.starts[0] - 180 * _DAY
        ):
            continue
        outside = (
            h.starts[0] < anchor.starts[0] - 75 * _DAY
            or h.flights[-1].end > anchor.flights[-1].end + 75 * _DAY
        )
        if outside and len(h.routes.keys() & anchor.routes.keys()) < 2:
            continue
        if len(h.flights) > 30 and not h.airports.keys() & anchor.airports.keys():
            continue
        if not histories_overlap(anchor, h):
            candidates[i] = h
    if len(candidates) < _MIN_ALIASES:
        return {}
    reachable = _reachable(anchor, candidates)
    return {i: h for i, h in candidates.items() if i in reachable}


def _one_period(selected: Mapping[str, History]) -> bool:
    """A later outage cannot justify a detached, earlier set of aliases."""
    end = None
    for history in sorted(selected.values(), key=lambda h: h.flights[0].start):
        if end is not None and history.flights[0].start > end:
            return False
        last = history.flights[-1].end
        end = last if end is None else max(end, last)
    return end is not None


def _interrupted(a: Leg, b: Leg, missing_days: tuple[int, ...]) -> bool:
    """A whole missing UTC day must fall strictly between the two reports."""
    pos = bisect_right(missing_days, a.end // _DAY)
    return pos < len(missing_days) and missing_days[pos] < b.start // _DAY


def _contacts(
    anchor: History,
    selected: Mapping[str, History],
    merged: list[Leg],
    *,
    final: bool,
    missing_days: tuple[int, ...] = (),
) -> bool:
    """Check airport continuity, including changes between aliases."""
    events = misses = away = prompt = 0
    switches = matches = repairs = 0
    skipped = False
    previous: dict[bool, Leg] = {}
    airports = set()
    regular = _regular_airports(anchor, merged)
    for a, b in pairwise(merged):
        left, right = a.icao in selected, b.icao in selected
        if a.icao == b.icao or not (left or right):
            continue
        if missing_days:
            if left != right:
                # A leg repairs a discontinuity only when both ends of
                # the original gap lie in the same observed period.
                old = previous.get(right)
                previous[left] = a
                if (
                    old
                    and old.destination
                    and b.origin
                    and old.destination != b.origin
                    and not _interrupted(old, b, missing_days)
                ):
                    repairs += 1
            if _interrupted(a, b, missing_days):
                # Skip favorable connections as well as mismatches.
                skipped = True
                continue
        events += 1
        switches += left != right
        if not _same_airport(a, b):
            misses += 1
        elif left != right:
            matches += 1
            airports.add(a.destination)
            away += a.destination not in regular
            prompt += b.start - a.end <= 7 * _DAY
    if missing_days:
        lost = switches - matches
        if not skipped or switches < 12 or lost * 10 > switches or repairs - lost < 4:
            return False
    return (
        misses * (10 if final else 7) <= events
        and away >= 3
        and len(airports) >= 3
        and (not final or 2 * prompt >= matches)
    )


def _credible(
    anchor: History, selected: Mapping[str, History], *, final: bool = False
) -> bool:
    """Require both a strong combined track and a strong tie to the aircraft."""
    if len(selected) < _MIN_ALIASES:
        return False
    flights = sorted(
        (f for h in selected.values() for f in h.flights), key=lambda f: f.start
    )
    evidence = compare(History(flights), anchor, corroborated_switch=True)
    if not evidence or evidence.stale_timing or evidence.implausible_switch:
        return False
    missing = evidence.switches - evidence.matches
    if (
        evidence.switches < 12
        or missing * (10 if final else 6) > evidence.switches
        or evidence.breaks - missing < 4
    ):
        return False
    merged = sorted(anchor.flights + flights, key=lambda f: f.start)
    return _contacts(anchor, selected, merged, final=final)


def _supported(
    anchor: History, selected: Mapping[str, History], alias: str
) -> Evidence | None:
    """Assess one member in context, excluding all its own legs from the anchor."""
    h = selected[alias]
    peers = [a for k, a in selected.items() if k != alias]
    start = h.starts[0] - 60 * _DAY
    end = h.flights[-1].end + 60 * _DAY
    nearby = sum(any(start <= t <= end for t in a.starts) for a in peers)
    if nearby < 2:
        return None
    rest = combined_history(anchor, peers)
    evidence = compare(h, rest, corroborated_switch=True)
    if not evidence or evidence.matches < 2 or evidence.longest_hours > 60 * 24:
        return None
    if nearby < 3 and (evidence.matches < 4 or evidence.switches != evidence.matches):
        return None
    if evidence.matches < evidence.switches and (
        evidence.matches < 5 or 4 * evidence.matches < 3 * evidence.switches
    ):
        return None
    return evidence


def _alternative_day(
    flights: list[Leg], before: Leg, first: Leg, last: Leg, after: Leg
) -> bool:
    """Could the same excursion fit another day at least as well?

    Keep the time of day and duration fixed. Only count a different
    gap with prompt contacts at the same airports, no longer maximum
    wait and at least as close a pair of reported positions.
    """
    duration = last.end - first.start
    wait = min(6 * _HOUR, max(first.start - before.end, after.start - last.end))
    distance = _distance(before, first) + _distance(last, after)
    for left, right in pairwise(flights):
        free = right.start - left.end - duration
        if not 0 <= free <= 2 * wait:
            continue
        if not _same_airport(left, first) or not _same_airport(last, right):
            continue
        inbound = (first.start - left.end) % _DAY
        if inbound > wait or not 0 <= free - inbound <= wait:
            continue
        if _distance(left, first) + _distance(last, right) <= distance:
            return True
    return False


def _home_visits(
    flights: list[Leg],
    trips: Mapping[str, str],
    regular: set[str],
    *,
    anchor: History,
    strong: set[str],
) -> set[str]:
    """Check both ends of each excursion made entirely under aliases."""
    local = anchor.airports[anchor.base] > len(anchor.flights)
    supported = set()
    incomplete = set()
    seen = defaultdict(set)
    counts = Counter()
    ambiguous = set()
    right = 0
    for group, legs in groupby(flights, key=lambda f: trips.get(f.icao)):
        left = right
        block = list(legs)
        right += len(block)
        if group is None:
            continue
        counts[group] += 1
        if left == 0 or right == len(flights):
            incomplete.add(group)
            continue
        before, after = flights[left - 1], flights[right]
        inbound = block[0].start - before.end
        outbound = after.start - block[-1].end
        # Consecutive local circuits fit the same gaps as one circuit.
        # Even when another visit is convincing, require a short gap
        # on both sides of a visit made up entirely of circuits.
        circuit = all(f.origin == f.destination for f in block)
        if (
            not _same_airport(before, block[0])
            or not _same_airport(block[-1], after)
            or before.destination not in regular
            or after.origin not in regular
            or max(inbound, outbound) > (_DAY if circuit else 14 * _DAY)
        ):
            incomplete.add(group)
            continue
        # A quick solo trip cannot corroborate a change of address on
        # another visit. Require the change inside this very excursion.
        # On a local schedule an otherwise unseen destination links the
        # two aliases to each other, but tells us little about the home
        # aircraft. Require prompt contacts on both sides in that case.
        prompt = max(inbound, outbound) <= 6 * _HOUR
        if (
            max(inbound, outbound) <= _DAY
            and min(inbound, outbound) <= 6 * _HOUR
            and any(
                a.icao != b.icao
                and _same_airport(a, b)
                and a.destination not in regular
                and (not local or prompt or a.destination in anchor.airports)
                for a, b in pairwise(block)
            )
        ):
            supported.add(group)
            if (
                local
                and group not in strong
                and _alternative_day(flights, before, block[0], block[-1], after)
            ):
                ambiguous.add(group)
        elif not local:
            stops = {
                a.destination
                for a, b in pairwise(block)
                if _same_airport(a, b) and a.destination not in regular
            }
            if seen[group] & stops:
                supported.add(group)
            seen[group].update(stops)
    return supported - incomplete - {i for i in ambiguous if counts[i] == 1}


def _short_turnaround(a: Leg, b: Leg) -> bool:
    """A rapid airport crossing can represent two aircraft, even on long legs.

    Only screen measurable flights. Short local flights can make touch
    and go landings and a single flight can be split into fragments.
    """
    if b.start - a.end >= 5 * 60_000:
        return False
    distance = _distance(a, b)
    if not isfinite(distance) or distance <= 0.5:
        return False
    left, right = _distance(a, a), _distance(b, b)
    return isfinite(left) and isfinite(right) and min(left, right) >= 200


class _Meeting(NamedTuple):
    arrival: Leg
    departure: Leg
    peer: bool

    @property
    def wait(self) -> int:
        return self.departure.start - self.arrival.end

    @property
    def distance(self) -> float:
        return _distance(self.arrival, self.departure)


def _weak_contacts(
    anchor: History,
    meetings: list[_Meeting],
    regular: set[str],
    margin: float | None,
) -> bool:
    """Screen an alias supported by only two same-airport contacts."""
    if len(meetings) != 2:
        return False
    if any(_short_turnaround(m.arrival, m.departure) for m in meetings):
        return True
    # A long wait at home cannot support a distant meeting with another
    # alias several hours later at an away airport.
    late_return = any(
        m.arrival.destination in regular and m.wait > 14 * _DAY for m in meetings
    )
    if late_return and any(
        m.peer
        and m.arrival.destination not in regular
        and m.wait > 6 * _HOUR
        and m.distance > 3
        for m in meetings
    ):
        return True
    if anchor.cadence_hours >= 24 or not all(m.peer for m in meetings):
        return False
    # On a schedule averaging more than one flight a day, a distant
    # overnight contact with another alias needs a prompt meeting on
    # the other side. Infrequent schedules routinely have longer stops.
    shortest, longest = sorted(m.wait for m in meetings)
    if shortest > 6 * _HOUR and any(
        m.wait >= _DAY and m.distance > 3 for m in meetings
    ):
        return True
    # On a busy shuttle both meetings can be routine stops. A wait
    # exceeding five typical intervals then needs the same margin as
    # a missing airport connection.
    return (
        margin is not None
        and margin < 8
        and longest > 5 * anchor.cadence_hours * _HOUR
        and all(
            4 * anchor.airports[m.arrival.destination] >= len(anchor.flights)
            for m in meetings
        )
    )


def _connected(
    anchor: History,
    selected: Mapping[str, History],
    accepted: Mapping[str, str],
    margins: Mapping[str, float] | None = None,
) -> set[str]:
    """Count real contacts for each component after removing the anchor.

    A disconnected set of aliases can repair many of its own gaps without
    ever meeting the ordinary aircraft. Require at least two actual meetings
    per component and a non-home switch for each proposed member. A
    round trip made entirely by aliases could be inserted anywhere the
    aircraft is idle at home. Check the boundaries of such trips as a unit.
    """
    flights = sorted(
        anchor.flights + [f for h in selected.values() for f in h.flights],
        key=lambda f: f.start,
    )
    groups = UnionFind(selected)
    trips = UnionFind(selected)
    regular = _regular_airports(anchor, flights)
    contacts = []
    adjacent = defaultdict(list)
    away = set()
    rooted = selected.keys() & accepted.keys()
    for a, b in pairwise(flights):
        if a.icao == b.icao or not _same_airport(a, b) or b.start - a.end > 90 * _DAY:
            continue
        keys = selected.keys() & {a.icao, b.icao}
        meeting = _Meeting(a, b, len(keys) == 2)
        for i in keys:
            adjacent[i].append(meeting)
        if a.destination not in regular:
            away.update(keys)
            if len(keys) == 1:
                rooted.update(keys)
            elif keys:
                trips.union(a.icao, b.icao)
        if len(keys) == 1:
            contacts.extend(keys)
        elif keys:
            groups.union(a.icao, b.icao)
    counts = Counter(groups[i] for i in contacts)
    tied = {trips[i] for i in rooted}
    # Several switches can all belong to the same unrelated round trip.
    # Require a decisive removal test for at least one of its members.
    decisive = {trips[i] for i in selected if margins is None or margins.get(i, 0) >= 4}
    # Multiple home visits can reflect two busy aircraft interleaved over
    # many months. Do not count just the convenient contacts. A schedule
    # dominated by local circuits needs a particularly quick turnaround.
    detached = decisive - tied
    candidates = {i: trips[i] for i in selected if trips[i] in detached}
    # A lone round trip through a busy local base may fit many gaps.
    # If so, require the larger margin used for a missing connection.
    strong = {trips[i] for i in candidates if margins is None or margins.get(i, 0) >= 8}
    departures = (
        _home_visits(flights, candidates, regular, anchor=anchor, strong=strong)
        if candidates
        else set()
    )
    return {
        i
        for i in away
        if counts[groups[i]] >= 2
        and (trips[i] in tied or trips[i] in departures)
        and not _weak_contacts(
            anchor, adjacent[i], regular, None if margins is None else margins.get(i, 0)
        )
    }


def _verify(
    timeline: Timeline,
    selected: dict[str, History],
    margins: Mapping[str, float],
    accepted: Mapping[str, str],
    initial: Mapping[str, Evidence] | None = None,
    *,
    missing_days: tuple[int, ...] = (),
) -> dict[str, Evidence]:
    """Recheck the actual published sequence whenever a member drops out."""
    anchor = timeline.anchor
    while _credible(anchor, selected):
        attached = _connected(anchor, selected, accepted, margins)
        evidence = {}
        for i in selected.keys() - accepted.keys():
            if i not in attached or i not in margins:
                continue
            e = (
                initial.get(i)
                if initial is not None
                else _supported(anchor, selected, i)
            )
            if e and (e.matches == e.switches or margins[i] >= 8):
                evidence[i] = e
        retained = evidence.keys() | accepted.keys()
        if not evidence:
            return {}
        if selected.keys() <= retained:
            if _credible(anchor, selected, final=True):
                return evidence
            # The full history passed the initial check, and every
            # retained member passed its own tests on the original data.
            if not missing_days or not _one_period(selected):
                return {}
            merged = combined_history(anchor, list(selected.values())).flights
            if _contacts(
                anchor, selected, merged, final=True, missing_days=missing_days
            ):
                return evidence
            return {}
        selected = {i: h for i, h in selected.items() if i in retained}
        # Each member's support was measured against all its peers.
        # A smaller group needs new measurements for every remaining alias.
        initial = None
    return {}


def _confirmed_margins(
    timeline: Timeline,
    members: Mapping[str, History],
    evidence: Mapping[str, Evidence],
    accepted: Mapping[str, str],
    margins: Mapping[str, float],
    minimum: float,
) -> tuple[float, dict[str, float]] | None:
    """Require the same support after removing every unpublished alias.

    The original joint problem measures competition with other aircraft.
    Repeating the removal test on just the published timeline prevents a
    marginal, subsequently withdrawn link from inflating that margin.
    """
    real = timeline.anchor.icao
    options = {
        i: timeline.options[i] for i in members if i in evidence or i in accepted
    }
    model = SequenceFit({real: Timeline(timeline.anchor, options)}, _transition)
    single = model.solve()
    if not single or single.gain < 100 or single.assignments.keys() != options.keys():
        return None
    confirmed = {}
    for i, e in evidence.items():
        other = model.solve(without=(i, real))
        if not other:
            return None
        margin = min(margins[i], round(single.gain - other.gain, 3))
        if margin <= 0 or margin < minimum or (e.switches > e.matches and margin < 8):
            return None
        confirmed[i] = margin
    selected = {i: members[i] for i in options}
    if not evidence.keys() <= _connected(
        timeline.anchor, selected, accepted, confirmed
    ):
        return None
    return single.gain, confirmed


def sequence_matches(
    anchors: Mapping[str, History],
    aliases: Mapping[str, History],
    occupied: Mapping[str, list[History]],
    accepted: Mapping[str, str],
    forbidden: Mapping[str, str],
    profiles: Mapping[str, Profile],
    *,
    profile_weight: float,
    minimum_margin: float,
    recurring: Mapping[str, set[str]] | None = None,
    missing_days: tuple[int, ...] = (),
) -> dict[str, SequenceMatch]:
    """Screen individual aircraft, then fit competitors jointly and test removals."""
    timelines = {}
    individual: dict[str, Fit] = {}
    for real, anchor in sorted(anchors.items()):
        if not anchor.valid or anchor.stale_timing or not anchor.category:
            continue
        possible = _candidates(anchor, aliases, accepted, forbidden)
        options = {}
        for i, a in possible.items():
            # Apply this before fitting. Removing the member afterwards
            # could leave adjacent assignments relying on its flights.
            if (
                i not in accepted
                and recurring
                and i in recurring
                and real not in recurring[i]
            ):
                continue
            if i not in accepted and any(
                histories_overlap(a, other) for other in occupied.get(real, ())
            ):
                continue
            adjustment = profile_weight * compatibility(
                profiles.get(i), profiles.get(real)
            )
            if adjustment < -1:
                continue
            options[i] = (a, _prior(a, anchor, adjustment))
        if len(options) < _MIN_ALIASES or not options.keys() - accepted.keys():
            continue
        candidate = Timeline(anchor, options)
        # Fixed flights split the graph into gaps. Many aliases in separate
        # gaps can cost far less than a few aliases competing in one gap.
        if not candidate.fits(_MAX_TIMELINE_VARIABLES):
            continue
        fit = SequenceFit({real: candidate}, _transition).solve()
        if not fit or fit.gain < 100:
            continue
        if _credible(anchor, {k: aliases[k] for k in fit.assignments}):
            timelines[real] = candidate
            individual[real] = fit

    if not timelines:
        return {}
    joint = JointFit(timelines, _transition, individual)
    solution = joint.solve()
    if solution is None:
        return {}
    matches = {}
    for real, timeline in timelines.items():
        members = {i: aliases[i] for i, r in solution.assignments.items() if r == real}
        if not _credible(timeline.anchor, members):
            continue
        margins = {}
        initial = {}
        for i in sorted(
            _connected(timeline.anchor, members, accepted) - accepted.keys()
        ):
            support = _supported(timeline.anchor, members, i)
            if not support:
                continue
            initial[i] = support
            alternative = joint.gain_without(i, real)
            if alternative is not None:
                difference = round(solution.gain - alternative, 3)
                if difference > 0 and difference >= minimum_margin:
                    margins[i] = difference
        passed = _verify(
            timeline, members, margins, accepted, initial, missing_days=missing_days
        )
        if not passed:
            continue
        confirmed = _confirmed_margins(
            timeline, members, passed, accepted, margins, minimum_margin
        )
        if not confirmed:
            continue
        gain, margins = confirmed
        for i, evidence in passed.items():
            adjustment = profile_weight * compatibility(
                profiles.get(i), profiles.get(real)
            )
            matches[i] = SequenceMatch(evidence, gain, margins[i], adjustment)
    return matches
