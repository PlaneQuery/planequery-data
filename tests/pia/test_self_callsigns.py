from datetime import date, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from pia.equipment import Profile
from pia.history import History, Leg
from pia.history_model import Assessment
from pia.self_callsigns import corrections, corroborated_prefix
from pia.solver import IdentitySolver, Policy

DAY = 86_400_000
EARLIER, LATER, REAL, SHORT = map(n_number_to_icao, ("N1234X", "N4567B", "N2", "N4567"))
PROFILE = Profile(1, 2, 1, True, True, 280, 27000)


def trips(code, first, call, count=20):
    result = []
    for day in range(first, first + count):
        t = day * DAY
        other = "ABCDEFGHIJ"[(day // 2) % 10]
        a, b, x, y = (other, "H", 3, 0) if day % 2 else ("H", other, 0, 3)
        result.append(Leg(code, t, t + 3_600_000, a, b, 0, x, 0, y, call, "A2", False))
    return result


def reports(rows):
    return pl.DataFrame(
        [(i, call, date(1970, 1, 1) + timedelta(days=d), n) for i, call, d, n in rows],
        schema=["pia_icao", "callsign", "day", "observations"],
        orient="row",
    )


def frame(legs):
    return (
        pl.DataFrame(legs, orient="row")
        .rename(
            {"origin": "takeoff_airport_ident", "destination": "landing_airport_ident"}
        )
        .with_columns(
            takeoff_time=pl.col("start").cast(pl.Datetime("ms")),
            landing_time=pl.col("end").cast(pl.Datetime("ms")),
        )
    )


@pytest.mark.parametrize(
    "variant", ["match", "late", "repeat", "rare", "letters", "other", "undated"]
)
def test_an_overlong_number_is_only_a_pointer_to_an_earlier_alias(variant):
    earlier = History(trips(EARLIER, 40, "N1234X"))
    later = History(trips(LATER, 80, "N4567B"))
    variant_call = {"letters": "N1234XAB", "other": "N1234Y22"}.get(variant, "N1234X22")
    raw = [
        *[(EARLIER, "N1234X", day, 40) for day in (40, 41, 42)],
        *[(LATER, "N4567B", day, 40) for day in (81, 82, 83)],
        (
            LATER,
            variant_call,
            81 if variant == "late" else 80,
            3 if variant == "rare" else 25,
        ),
    ]
    if variant == "repeat":
        raw.append((LATER, variant_call, 84, 50))
    rows = reports(raw)
    if variant == "undated":
        rows = rows.drop("day")
    found = corrections({EARLIER: earlier, LATER: later}, rows)
    assert found.previous == ({LATER: EARLIER} if variant == "match" else {})
    assert not found.shortened


def test_all_three_histories_must_agree_for_a_transfer():
    earlier = History(trips(EARLIER, 40, "N1234X"))
    later = History(trips(LATER, 80, "N4567B"))
    real = History(trips(REAL, 20, "N2"))
    profiles = dict.fromkeys([EARLIER, LATER, REAL], PROFILE)

    class Signatures:
        value = 3

        def scores(self, pairs):
            assert len(pairs) == 3
            return [4, 4, self.value]

    signals = Signatures()
    match = corroborated_prefix(later, earlier, real, profiles, signals)
    assert match and match.real == REAL and match.pia == LATER
    assert not corroborated_prefix(later, real, earlier, profiles, signals)
    assert not corroborated_prefix(later, earlier, real, {}, signals)
    assert not corroborated_prefix(
        History(trips(LATER, 100, "N4567B")), earlier, real, profiles, signals
    )
    signals.value = 1
    assert not corroborated_prefix(later, earlier, real, profiles, signals)


class Ranker:
    extended = False
    signatures = None
    signal = 4

    def assess(self, evidence, forbidden, **kwargs):
        return {
            e.pia: Assessment(e, 4, 6, self.signal)
            for rows in evidence.values()
            for e in rows
            if e.real == REAL and forbidden.get(e.pia) != REAL
        }


@pytest.mark.parametrize(
    "variant",
    ["match", "later", "different_digit", "seen", "filing", "weak", "forbid", "busy"],
)
def test_dropped_repeat_cannot_by_itself_establish_either_address(variant):
    code = n_number_to_icao("N1123X")
    ordinary = []
    group = []

    def flight(day, icao, airport, dest, offset, call):
        t = day * DAY + 3_600_000 * offset
        return Leg(icao, t, t + 1_800_000, airport, dest, 0, 0, 0, 1, call, "A2", True)

    for day, (start, end) in enumerate([("A", "B"), ("C", "D"), ("E", "F")], 1):
        ordinary.append(flight(day, REAL, "H", start, 0, "N2"))
        group.append(flight(day, code, start, end, 1, "ALT454"))
        ordinary.append(flight(day, REAL, end, "H", 2, "N2"))

    initial = "N123Y" if variant == "different_digit" else "N123X"
    k = 1 if variant == "later" else 0
    group[k] = group[k]._replace(callsign=initial)
    ranker = Ranker()
    if variant == "weak":
        ranker.signal = 1
    if variant == "seen":
        ordinary.extend(trips(n_number_to_icao(initial), 30, initial))
    if variant == "busy":
        ordinary.extend(trips(SHORT, 30, "ALT454"))
    filing = pl.DataFrame({"pia_icao": [code], "registration": [initial]})
    solver = IdentitySolver(
        frame(group),
        history_model=ranker,
        registration_observations=filing if variant == "filing" else None,
    )
    solver.add_batch(frame(ordinary))
    row = solver.resolve(
        profiles={code: PROFILE, REAL: PROFILE},
        forbidden_mapping={code: REAL} if variant == "forbid" else {},
    ).row(0, named=True)
    if variant == "match":
        assert row["reason"] == "corrected_broadcast"
        assert row["predicted_icao"] == REAL
        for conservative in (False, True):
            careful = solver.resolve(
                Policy(conservative=conservative, reject_registration_conflicts=True),
                {code: PROFILE, REAL: PROFILE},
            )
            assert not careful["accepted"].item()
            assert careful["reason"].item() == "contrary_registration"
        profiles = {code: PROFILE, REAL: PROFILE}
        assert solver.resolve_identities(profiles).is_empty()
        identities = solver.resolve_identities(
            profiles, reject_registration_conflicts=False
        )
        assert identities.select("predicted_icao", "timeline_compatible").rows() == [
            (REAL, True)
        ]
        assert solver.resolve_identities(
            profiles,
            reject_registration_conflicts=False,
            forbidden_mapping={code: REAL},
        ).is_empty()
        assert solver.resolve(profiles={code: PROFILE, REAL: PROFILE})[
            "accepted"
        ].item()
    else:
        assert not row["accepted"]


@pytest.mark.parametrize(
    "variant", ["match", "repeat", "filing", "forbid", "absent", "weak", "disabled"]
)
def test_a_valid_shorter_allocation_needs_strong_contradictory_evidence(variant):
    legs = trips(LATER, 41, "N4567B")
    legs[0] = legs[0]._replace(callsign="N4567")
    raw = [
        (LATER, "N4567", 41, 50),
        (LATER, "N4567B", 42, 60),
        (LATER, "N4567B", 43, 60),
    ]
    if variant == "repeat":
        raw.append((LATER, "N4567", 45, 30))
    ranker = Ranker()
    if variant == "weak":
        ranker.signal = 1
    filing = pl.DataFrame({"pia_icao": [LATER], "registration": ["N4567"]})
    solver = IdentitySolver(
        frame(legs),
        callsign_observations=reports(raw),
        history_model=ranker,
        registration_observations=filing if variant == "filing" else None,
    )
    solver.add_batch(frame(trips(REAL, 21, "N2")))
    if variant != "absent":
        other = [
            f._replace(
                origin="X",
                destination="Y",
                start=f.start + 7_200_000,
                end=f.end + 7_200_000,
            )
            for f in trips(SHORT, 41, "N4567")[::4]
        ]
        solver.add_batch(frame(other))
    row = solver.resolve(
        Policy(profile_weight=0 if variant == "disabled" else 0.5),
        {LATER: PROFILE, REAL: PROFILE},
        forbidden_mapping={LATER: REAL} if variant == "forbid" else {},
    ).row(0, named=True)
    assert (row["reason"] == "corrected_broadcast") == (variant == "match")
    if variant == "match":
        assert row["accepted"] and row["predicted_icao"] == REAL
    else:
        assert not row["accepted"]
