from dataclasses import replace
from datetime import date, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from pia.altimetry import Altitudes
from pia.equipment import Profile
from pia.fleet import _cropped_block, _placements, fleet_assignments
from pia.history import History, Leg
from pia.solver import IdentitySolver, Policy


def fleet(*, ambiguous=False, sparse=False, tie=False):
    roots = [n_number_to_icao(f"N{k}") for k in (1, 2)]
    ordinary = {r: [] for r in roots}
    aliases = {}
    answers = {}
    for period in range(5):
        for member, real in enumerate(roots):
            code = f"alias-{period}-{member}"
            legs = []
            for trip in range(12):
                ordinary_trip = trip in {2 + member, 8 + member}
                if period == 4 and ambiguous:
                    ordinary_trip = False
                elif period == 4 and tie:
                    ordinary_trip = trip in {2, 8}
                other = "ABCD"[(trip + period) % 4]
                if period == 4 and sparse and not ordinary_trip:
                    other = "X"
                for step, (a, b) in enumerate((("H", other), (other, "H"))):
                    t = (period * 100 + 2 * trip + step) * 86_400_000
                    f = Leg(
                        real if ordinary_trip else code,
                        t,
                        t + 3_600_000,
                        a,
                        b,
                        None,
                        None,
                        None,
                        None,
                        "" if ordinary_trip else f"ABC{2 * trip + step}",
                        "A2",
                        False,
                    )
                    (ordinary[real] if ordinary_trip else legs).append(f)
            aliases[code] = History(legs)
            answers[code] = real
    return aliases, {i: History(rows) for i, rows in ordinary.items()}, answers


def infer(*, missing=False, changed=False, outsider=False, forbidden=False, **options):
    aliases, ordinary, answers = fleet(**options)
    known = {i: j for i, j in answers.items() if i.startswith("alias-0-")}
    target = "alias-4-0"
    if outsider:
        aliases["extra"] = History(
            [f._replace(icao="extra") for f in aliases[target].flights]
        )
    profile = Profile(1, 2, 2, True, True, 450, 39000)
    profiles = dict.fromkeys(aliases, profile)
    if changed:
        profiles[target] = replace(profile, nac_v=1)
    if missing:
        del ordinary[answers[target]]
    result = fleet_assignments(
        aliases,
        ordinary,
        known,
        known,
        aliases.keys() - known.keys(),
        {target: answers[target]} if forbidden else {},
        profiles,
    )
    for i, (e, witness, paired) in result.items():
        assert not paired
        assert e.real == answers[i] == known[witness]
    return set(result)


def test_overlaps_need_corresponding_positive_evidence():
    assert len(infer()) == 8
    assert len(infer(sparse=True)) == 6
    assert not infer(missing=True)
    assert not infer(outsider=True)
    assert not infer(forbidden=True)
    assert "alias-4-0" not in infer(changed=True)


def test_two_possible_completions_cannot_choose_the_winner():
    assert len(infer(ambiguous=True)) == 6
    aliases, ordinary, answers = fleet(ambiguous=True)
    # The undecided part is now a triangle. All three cannot fit on two
    # aircraft, even though each is individually compatible with both.
    aliases["extra"] = History(
        [f._replace(icao="extra") for f in aliases["alias-4-0"].flights]
    )
    known = {i: j for i, j in answers.items() if i.startswith("alias-0-")}
    assert not _placements(aliases, ordinary, known)


def test_distinct_periods_are_required():
    aliases, ordinary, answers = fleet()
    # Leave only two periods with a full set of simultaneous flights.
    shifted = {}
    for i, h in aliases.items():
        if i.endswith("-0") and not i.startswith(("alias-0-", "alias-1-")):
            dt = 30 * 86_400_000
            h = History(
                [f._replace(start=f.start + dt, end=f.end + dt) for f in h.flights]
            )
        shifted[i] = h
    assert not _placements(shifted, ordinary, answers)


def test_missed_endpoints_must_align_with_both_flights_and_earlier_evidence():
    def trips(code, start, count):
        for k in range(count):
            other = "ABCDEFG"[k // 2 % 7]
            t = (start + k) * 86_400_000
            a, b, x, y = (other, "H", 3, 0) if k % 2 else ("H", other, 0, 3)
            yield Leg(code, t, t + 3_600_000, a, b, 0, x, 0, y, "", "A2", False)

    ordinary = History([*trips("real", 0, 20), *trips("real", 46, 20)])
    known = [History(list(trips(f"prior-{t}", t, 14))) for t in (-30, -16)]
    legs = list(trips("alias", 22, 22))
    legs[0] = legs[0]._replace(origin="X", first_lon=0.4)
    legs[-1] = legs[-1]._replace(destination="Y", last_lon=0.6)
    alias = History(legs)
    e = _cropped_block(alias, ordinary, known, known)
    assert e and e.matches == 0 and e.switches == 2
    assert not _cropped_block(alias, ordinary, known[:1], known)
    interrupted = History(list(trips("other", 29, 2)))
    assert not _cropped_block(alias, ordinary, known, [*known, interrupted])
    for leg in (
        legs[0]._replace(first_lon=None),
        legs[0]._replace(first_lon=1.1),
        legs[0]._replace(first_lon=-0.4),
        legs[0]._replace(first_lat=0.4, first_lon=0),
    ):
        assert not _cropped_block(History([leg, *legs[1:]]), ordinary, known, known)
    legs[-1] = legs[-1]._replace(last_lon=-0.6)
    assert not _cropped_block(History(legs), ordinary, known, known)


@pytest.mark.parametrize(
    "variant",
    ["pass", "forbidden", "near", "sparse", "missing", "stale", "drift", "same"],
)
def test_altitude_tie_needs_two_complete_independent_matches(variant):
    aliases, ordinary, answers = fleet(tie=True)
    known = {i: r for i, r in answers.items() if i.startswith("alias-2-")}
    profiles = dict.fromkeys(aliases, Profile(1, 2, 2, True, True, 450, 39000))
    a, b = "alias-4-0", "alias-4-1"
    blocked = {b: answers[b]} if variant == "forbidden" else {}
    rows = []
    for label, real in {**answers, **{r: r for r in ordinary}}.items():
        start = 200 if label in ordinary else 100 * int(label.split("-")[1])
        offset = 0 if real == answers[a] else (16 if variant == "near" else 50)
        if variant == "same" and label == b:
            offset = 0
        if variant == "drift" and label == answers[a]:
            offset = 45
        if variant == "missing" and label == answers[b]:
            continue
        if variant == "stale" and label in known:
            start -= 400
        for k in range(9 if variant == "sparse" and label == a else 12):
            rows.append((label, date(1970, 1, 1) + timedelta(days=start + k), offset))
    frame = pl.DataFrame(rows, schema=["icao", "day", "offset_ft"], orient="row")
    result = fleet_assignments(
        aliases,
        ordinary,
        known,
        known,
        aliases.keys() - known.keys(),
        blocked,
        profiles,
        altitudes=Altitudes(frame),
    )
    paired = {k: v.evidence.real for k, v in result.items() if v.partner}
    assert paired == ({a: answers[a], b: answers[b]} if variant == "pass" else {})
    assert len(result) == 6 + len(paired)


@pytest.mark.parametrize(
    "options",
    [{}, {"joint": False}, {"profile_weight": 0}, {"use_sequences": False}],
)
def test_end_to_end_fleet_and_policy_controls(options):
    aliases, ordinary, answers = fleet()

    def flights(group):
        return pl.DataFrame(
            [
                {
                    "icao": f.icao,
                    "takeoff_time": f.start,
                    "landing_time": f.end,
                    "takeoff_airport_ident": f.origin,
                    "landing_airport_ident": f.destination,
                    "callsign": f.callsign,
                    "category": f.category,
                }
                for h in group.values()
                for f in h.flights
            ]
        ).with_columns(pl.col("takeoff_time", "landing_time").cast(pl.Datetime("ms")))

    plans = pl.DataFrame(
        {"pia_icao": ["alias-0-0", "alias-0-1"], "registration": ["N1", "N2"]}
    )
    solver = IdentitySolver(flights(aliases), registration_observations=plans)
    solver.add_batch(flights(ordinary))
    policy = Policy(minimum_score=1000, minimum_sequence_margin=1000, **options)
    profiles = dict.fromkeys(aliases, Profile(1, 2, 2, True, True, 450, 39000))
    result = solver.resolve(policy, profiles).filter("accepted")
    if options:
        assert result.height == 2
        return
    assert dict(result.select("pia_icao", "predicted_icao").rows()) == answers
    recovered = result.filter(pl.col("reason") == "fleet_schedule")
    assert recovered.height == 8
    assert recovered["joint"].all()
    assert recovered["supporting_alias"].null_count() == 0
