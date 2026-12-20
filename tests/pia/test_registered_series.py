from datetime import UTC, datetime, timedelta
from itertools import pairwise

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from pia.altimetry import Altitudes
from pia.equipment import Profile
from pia.history import History, Leg, compare
from pia.registered_routes import repeated_routes
from pia.registered_series import continuations, repeated_switches
from pia.solver import IdentitySolver, Policy


def timeline(code, day, airports, call="ABC41"):
    rows = []
    for k, (a, b) in enumerate(pairwise(airports)):
        t = (day + k) * 86_400_000
        rows.append(
            Leg(code, t, t + 3_600_000, a, b, None, None, None, None, call, "A2", False)
        )
    return History(rows)


def _route_gap(*, previous=50, next_day=162, shift=0, other=False, forbidden=False):
    day = 86_400_000
    locations = {"H": 0, "A": 27, "B": 23, "C": 25}

    def trip(code, start, stops):
        rows = []
        for index, (a, b) in enumerate(pairwise(stops)):
            t = (start + 2 * index) * day
            rows.append(
                Leg(
                    code,
                    t,
                    t + 4 * 3_600_000,
                    a,
                    b,
                    locations[a],
                    2.0,
                    locations[b],
                    2.0,
                    "ABC10",
                    "A2",
                    False,
                )
            )
        return rows

    journey = "H" + "AHAHBHAHCH" * 2 + "A"
    alias = History(trip("alias", 120, journey))
    witness = History(trip("peer", previous, "AHA"))
    root = History(trip("root", 0, journey) + trip("root", next_day, "AHAH"))
    aliases = {"alias": alias, "peer": witness}
    accepted = {"peer": "root"}
    if other:
        aliases["other"] = History(trip("other", 130, "AH"))
        accepted["other"] = "root"
    profile = Profile(1, 2, 2, True, True, 450, 39000)
    offsets = Altitudes(
        pl.DataFrame(
            [
                (h.icao, f.start // day, bias)
                for h, bias in ((alias, 0), (root, shift))
                for f in h.flights
            ],
            schema=["icao", "day", "offset_ft"],
            orient="row",
        )
    )
    return repeated_routes(
        aliases,
        {"root": root},
        {"peer": "root"},
        accepted,
        {"alias"},
        {"alias": "root"} if forbidden else {},
        dict.fromkeys([*aliases, "root"], profile),
        offsets,
    )


def test_long_route_requires_a_clear_return_and_no_occupancy_or_short_discontinuity():
    e, peer = _route_gap()["alias"]
    assert e.real == "root" and peer == "peer"
    assert not _route_gap(previous=90)
    assert not _route_gap(next_day=165)
    assert not _route_gap(shift=35)
    assert not _route_gap(other=True)
    assert not _route_gap(forbidden=True)


def extend(
    *,
    last="A",
    first="A",
    start=20,
    another=False,
    prior=False,
    call="ABC41",
    conflict=False,
    forbidden=False,
    missing=False,
):
    ordinary = {"real": timeline("real", 0, "HAH")}
    aliases = {
        "before": timeline("before", 4, "HAHBHCHDH" + last),
        "new": timeline("new", start, first + "HBHCHDHAHBH", call),
    }
    accepted = {"before": "real"}
    if prior:
        aliases["after"] = timeline("after", 35, "HAHBHCHDH")
        accepted["after"] = "real"
    if another:
        ordinary["other"] = timeline("other", 0, "HAH")
        aliases["second"] = timeline("second", 4, "HAHBHCHDH" + last)
        accepted["second"] = "other"
    established = accepted.copy()
    if conflict:
        aliases["occupied"] = timeline("occupied", start + 1, "HAH")
        accepted["occupied"] = "real"
    profile = Profile(1, 2, 2, True, True, 450, 39000)
    profiles = dict.fromkeys(aliases, profile)
    if missing:
        del profiles["before"]
    return continuations(
        aliases,
        ordinary,
        established,
        accepted,
        {"new"},
        {"new": "real"} if forbidden else {},
        profiles,
    )


def test_matching_away_change_needs_one_explanation_and_all_boundaries():
    e, source = extend()["new"]
    assert e.real == "real"
    assert e.matches == e.switches == 1
    assert source == "before"
    assert not extend(another=True)
    assert not extend(first="H")
    assert not extend(start=40)
    assert not extend(conflict=True)
    assert not extend(forbidden=True)
    assert not extend(missing=True)
    assert not extend(call="XYZ41")


def test_at_home_require_a_recurring_call_and_more_than_one_contact():
    assert not extend(last="H", first="H")
    assert not extend(last="H", first="H", prior=True, call="ABC22")
    assert extend(last="H", first="H", prior=True)["new"][0].matches == 2


def test_change_away_from_home_must_involve_the_supporting_peer():
    # The ordinary address resumes at A, but the peer only met us at H.
    aliases = {
        "before": timeline("before", 0, "HAHBHCHDH"),
        "new": timeline("new", 10, "HBHCHDHAHBHA", "ABC22"),
    }
    assert not continuations(
        aliases,
        {"real": timeline("real", 23, "AH")},
        {"before": "real"},
        {"before": "real"},
        {"new"},
        {},
        dict.fromkeys(aliases, PROFILE),
    )


def cropped(*, height=16000, resume=22000, offset=80, gap=3, rival=False):
    """A handover at A, with a poorly observed return to H."""
    day = 86_400_000
    rows = []
    pressure = []
    plans = []
    xy = {"H": 35.0, "Z": 35.4, **dict.fromkeys("ABCDE", 42.0)}

    def add(code, start, airports, bias):
        for d, (a, b) in enumerate(pairwise(airports), start):
            t = d * day
            pressure.append((code, d, bias))
            rows.append(
                {
                    "icao": code,
                    "takeoff_time": t,
                    "landing_time": t + 3_600_000,
                    "takeoff_airport_ident": a,
                    "landing_airport_ident": b,
                    "category": "A2",
                    "callsign": f"ABC{d + 100}",
                    "first_lat": xy[a],
                    "last_lat": xy[b],
                    "first_lon": 0.0,
                    "last_lon": 0.0,
                    "first_baro_altitude_ft": resume if a == "Z" else 50,
                    "last_baro_altitude_ft": height if code == "new" else 100,
                }
            )

    route = "AHBHCHDHEH"
    add("new", 41, "AH" + route * 2, offset)
    for n in range(1, 3 if rival else 2):
        peer = f"before{n}"
        add(peer, 0, "H" + route * 3 + "A", 78)
        add(n_number_to_icao(f"N{n}"), 63 + gap, "ZH" + "BH" * 10, 82)
        plans.append((peer, f"N{n}"))
    frame = pl.DataFrame(rows).with_columns(
        pl.col("takeoff_time", "landing_time").cast(pl.Datetime("ms"))
    )
    ordinary = pl.col("icao").str.starts_with("a")
    solver = IdentitySolver(
        frame.filter(~ordinary),
        registration_observations=pl.DataFrame(
            plans, schema=["pia_icao", "registration"], orient="row"
        ),
        altitude_observations=pl.DataFrame(
            pressure, schema=["icao", "day", "offset_ft"], orient="row"
        ),
    )
    solver.add_batch(frame.filter(ordinary))
    return solver, dict.fromkeys(frame["icao"], PROFILE)


def test_incomplete_return_preserves_the_mismatch_and_needs_independent_support():
    solver, profiles = cropped()
    new = resolve(solver, profiles=profiles)["new"]
    assert new["reason"] == "truncated_continuation"
    assert new["supporting_alias"] == "before1"
    assert new["matches"] == 1 and new["switches"] == 2
    assert "new" not in resolve(solver, profiles=profiles, forbidden={"new": "a00001"})
    for case in [
        cropped(offset=120),
        cropped(height=None),
        cropped(resume=500),
        cropped(gap=10),
        cropped(rival=True),
    ]:
        assert "new" not in resolve(case[0], profiles=case[1])


def series(*, prior=True, trips=True, change=None, extra=None):
    rows = []
    # Only the middle two aliases have a direct contact with the
    # ordinary address. One change of alias also takes place away.
    for k, route in enumerate(("HABHCDHEFH", "HABHCDHEF", "FHABHCDHEFH", "HABHCDHEFH")):
        for day, (a, b) in enumerate(pairwise(route)):
            start = datetime(2024, 1, 1, tzinfo=UTC).replace(tzinfo=None) + timedelta(
                days=k * 15 + day
            )
            ordinary = trips and k in (1, 2) and a == "C"
            rows.append(
                {
                    "icao": "a00001" if ordinary else f"p{k}",
                    "takeoff_time": start,
                    "landing_time": start + timedelta(hours=1),
                    "takeoff_airport_ident": a,
                    "landing_airport_ident": b,
                    "category": "A2",
                    "callsign": "N1" if ordinary else f"ABC1{k}",
                }
            )
    if change:
        change(rows)
    if extra:
        rows.extend(extra(rows))
    data = pl.DataFrame(rows)
    ordinary = pl.col("icao") == "a00001"
    plans = (
        pl.DataFrame({"pia_icao": ["p1"], "registration": ["N1"]}) if prior else None
    )
    solver = IdentitySolver(data.filter(~ordinary), registration_observations=plans)
    solver.add_batch(data.filter(ordinary))
    return solver


PROFILE = Profile(1, 2, 1, True, True, 400, 37000)
PROFILES = {f"p{k}": PROFILE for k in range(4)}


def switch_trial(
    *,
    rival=False,
    overlap=False,
    forbidden=False,
    stale=False,
    weak=False,
    home=False,
    altitudes=None,
):
    aliases = {}
    ordinary = []
    for i, code in enumerate(("before", "after")):
        legs = timeline(code, 40 * i, "H" + "AHBHCHDHEH" * 3).flights
        hidden = []
        for k, f in enumerate(legs):
            if k in ({2, 3, 6, 7, 10, 11} if home else {2, 3, 5, 6, 10, 11}):
                ordinary.append(f._replace(icao="real", callsign=""))
            else:
                c = "ABC1" if weak else f"ABC{k}"
                hidden.append(f._replace(callsign=c))
        aliases[code] = History(hidden)
    if stale:
        ordinary[-1] = ordinary[-1]._replace(destination="Z")
    history = History(ordinary)
    evidence = {i: [compare(a, history)] for i, a in aliases.items()}
    accepted = {"before": "real"}
    if rival:
        other = History([f._replace(icao="other") for f in ordinary])
        evidence["after"].append(compare(aliases["after"], other))
    if overlap:
        aliases["occupied"] = timeline("occupied", 40, "HAH")
        accepted["occupied"] = "real"
    profiles = dict.fromkeys([*aliases, "real"], PROFILE)
    return repeated_switches(
        aliases,
        evidence,
        {"before": "real"},
        accepted,
        {"after"},
        {"after": "real"} if forbidden else {},
        profiles,
        altitudes=altitudes,
    )


def test_repeated_ordinary_trips_must_be_unique_and_match_both_periods():
    decision, source = switch_trial()["after"]
    assert source == "before"
    assert decision.real == "real" and decision.matches == decision.switches
    assert not switch_trial(rival=True)
    assert not switch_trial(stale=True)
    assert not switch_trial(overlap=True)
    assert not switch_trial(forbidden=True)
    assert not switch_trial(weak=True)


def test_home_only_switches_need_independent_agreement_over_both_periods():
    def observations(offset, days=5):
        rows = [
            (code, t, diff)
            for code, start, count, diff in [
                ("before", 0, 5, 80),
                ("after", 40, days, offset),
                ("real", 10, 20, 86),
            ]
            for t in range(start, start + count)
        ]
        return Altitudes(
            pl.DataFrame(rows, schema=["icao", "day", "offset_ft"], orient="row")
        )

    assert not switch_trial(home=True)
    assert not switch_trial(home=True, altitudes=observations(40))
    assert not switch_trial(home=True, altitudes=observations(82, 4))
    assert switch_trial(home=True, altitudes=observations(82))


def resolve(solver, *, forbidden=None, profiles=PROFILES, **options):
    result = solver.resolve(
        Policy(minimum_score=1000, **options),
        profiles,
        forbidden_mapping=forbidden,
    )
    return {
        row["pia_icao"]: row for row in result.filter("accepted").iter_rows(named=True)
    }


def test_series_requires_direct_registration_and_multiple_away_connections():
    result = resolve(series())
    assert set(result) == set(PROFILES)
    assert result["p1"]["reason"] == "registration"
    for key in ("p0", "p2", "p3"):
        decision = result[key]
        assert decision["reason"] == "registered_series"
        assert decision["predicted_icao"] == "a00001"
        assert decision["supporting_alias"] == "p1"
        assert decision["matches"] == decision["switches"]
        assert decision["score"] is decision["margin"] is None
    assert not resolve(series(prior=False))
    assert set(resolve(series(trips=False))) == {"p1"}


@pytest.mark.parametrize(
    "scenario",
    [
        "verified",
        "far",
        "late",
        "missing",
        "offset",
        "other_user",
        "forbidden",
        "prior",
    ],
)
def test_relocation_requires_a_verified_series_and_independent_altitude_data(scenario):
    def change(rows):
        for r in rows:
            if r["icao"] in ("p2", "p3"):
                r["callsign"] = "ABC71"
        rows[-1].update(landing_airport_ident="B", last_lat=34.0, last_lon=0.0)

    def extra(rows):
        last = rows[-1]
        added = []
        for day, (a, b) in enumerate(pairwise("BABDBEB")):
            stamp = last["landing_time"] + timedelta(
                days=day + (46 if scenario == "late" else 40)
            )
            added.append(
                dict(
                    last,
                    icao="new",
                    takeoff_airport_ident=a,
                    landing_airport_ident=b,
                    takeoff_time=stamp,
                    landing_time=stamp + timedelta(hours=1),
                    first_lon=0.0,
                    first_lat=34.1 if scenario == "far" else 34.0,
                )
            )
        if scenario == "other_user":
            added.append(dict(last, icao="other"))
        return added

    solver = series(change=change, extra=extra, prior=scenario != "prior")
    offsets = [
        (code, t // 86400000, 30 if code == "new" and scenario == "offset" else 80)
        for code in ("p2", "p3", "new")
        for t in solver.index.aliases[code].starts
    ]
    if scenario != "missing":
        solver.altitudes = Altitudes(
            pl.DataFrame(offsets, schema=["icao", "day", "offset_ft"], orient="row")
        )
    result = resolve(
        solver,
        profiles=PROFILES | {"new": PROFILE},
        forbidden={"new": "a00001"} if scenario == "forbidden" else None,
    )
    if scenario == "verified":
        assert result["new"]["reason"] == "registered_series"
        assert result["new"]["predicted_icao"] == "a00001"
    else:
        assert "new" not in result
    if scenario != "prior":
        assert set(PROFILES) <= result.keys()


@pytest.mark.parametrize(
    "options",
    [
        {"joint": False},
        {"use_sequences": False},
        {"use_registered_histories": False},
        {"profile_weight": 0},
        {"profiles": {}},
        {"profiles": PROFILES | {"p0": Profile(1, 2, 1, True, True, 100, 9000)}},
        {"profiles": PROFILES | {"p2": Profile(None, 2, 1, True, True, 400, 37000)}},
        {"forbidden": {"p3": "A00001"}},
    ],
)
def test_series_is_atomic_and_respects_policy(options):
    assert set(resolve(series(), **options)) == {"p1"}


def test_series_does_not_skip_a_conflicting_member_or_unmatched_boundary():
    def mismatch(rows):
        rows[8]["landing_airport_ident"] = "X"

    def duplicate(rows):
        return [dict(row, icao="p4") for row in rows if row["icao"] == "p2"]

    assert set(resolve(series(change=mismatch))) == {"p1"}
    assert set(
        resolve(series(extra=duplicate), profiles=PROFILES | {"p4": PROFILE})
    ) == {"p1"}
