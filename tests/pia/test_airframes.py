import itertools
from dataclasses import replace
from datetime import date, datetime, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.airframes import (
    filing_changes,
    read_register,
    same_airframe,
    successive_registrations,
)
from pia.equipment import Profile
from pia.solver import IdentitySolver, Policy

FIRST = n_number_to_icao("N101")
SECOND = n_number_to_icao("N102")
START = date(2025, 6, 1)


def _records():
    return pl.DataFrame(
        {
            "icao": [FIRST, SECOND],
            "registration_number": ["N101", "N102"],
            "aircraft_manufacturer": ["Test"] * 2,
            "aircraft_model": ["Model"] * 2,
            "serial_number": ["007"] * 2,
            "openairframes_id": ["aircraft1"] * 2,
        }
    )


def _decisions():
    return pl.DataFrame(
        {
            "pia_icao": ["alias"],
            "accepted": [False],
            "reason": ["conflicting_registrations"],
            "registration_candidates": [2],
        }
    )


def _days():
    return pl.DataFrame(
        {
            "pia_icao": ["alias"] * 4,
            "predicted_icao": [FIRST, FIRST, SECOND, SECOND],
            "day": [START + timedelta(days=k) for k in (0, 1, 6, 7)],
            "flight_rows": [1, 3, 2, 1],
        }
    )


def test_registry_cutoff_uses_when_records_were_observed(tmp_path):
    f = tmp_path / "register.csv"
    rows = _records().rename({"icao": "transponder_code_hex"})
    rows = rows.with_columns(
        status=pl.lit("Valid Registration"),
        download_date=pl.Series([START, START + timedelta(days=1)]),
        unrelated=pl.lit("ignore"),
    )
    pl.concat(
        [rows, rows.with_columns(status=pl.lit("Registration pending"))]
    ).write_csv(f)
    early = read_register(f, START)
    assert early["icao"].to_list() == [FIRST]
    assert "unrelated" not in early
    assert same_airframe(_days(), _decisions(), early).is_empty()
    records = read_register(f)
    assert records["serial_number"].to_list() == ["007"] * 2
    assert len(same_airframe(_days(), _decisions(), records)) == 1
    assert successive_registrations(records.reverse()) == {SECOND: FIRST}
    assert successive_registrations(early) == {}


def test_transfer_controls_require_unique_nonoverlapping_register_records():
    records = _records().with_columns(day=pl.Series([START, START + timedelta(days=5)]))
    prior = records.head(1)
    valid = prior.with_columns(day=pl.lit(START + timedelta(days=4)))
    assert successive_registrations(pl.concat([records, valid])) == {SECOND: FIRST}
    for conflict in (
        prior.with_columns(day=pl.lit(START + timedelta(days=5))),
        prior.with_columns(day=pl.lit(None, dtype=pl.Date)),
        prior.with_columns(serial_number=pl.lit("other")),
        prior.with_columns(
            icao=pl.lit(n_number_to_icao("N103")), registration_number=pl.lit("N103")
        ),
    ):
        assert not successive_registrations(pl.concat([records, conflict]))
    for field in ("serial_number", "openairframes_id", "registration_number"):
        assert not successive_registrations(
            records.with_columns(pl.lit("").alias(field))
        )


def _filed_change():
    return _records().with_columns(
        day=pl.Series([START - timedelta(days=60), START]),
        certificate_issue_date=pl.lit(START - timedelta(days=90)),
    )


def test_filing_evidence_allows_earlier_use_of_the_previous_code_only():
    valid = _filed_change()
    before = valid.head(1).with_columns(serial_number=pl.lit("old"))
    old = before.with_columns(day=pl.lit(START - timedelta(days=180)))
    for records in (valid.reverse(), pl.concat([old, valid])):
        assert filing_changes(records, {SECOND})[SECOND].previous == FIRST
        assert not filing_changes(records, {FIRST})
    for conflict in (
        before,
        before.with_columns(day=pl.lit(START)),
        old.with_columns(icao=pl.lit(SECOND), registration_number=pl.lit("N102")),
        valid.head(1).with_columns(day=pl.lit(START)),
        valid.head(1).with_columns(day=pl.lit(None, dtype=pl.Date)),
        valid.head(1).with_columns(icao=pl.lit(n_number_to_icao("N103"))),
        valid.tail(1).with_columns(certificate_issue_date=pl.lit(START)),
    ):
        assert not filing_changes(pl.concat([valid, conflict]), {SECOND})


def test_matched_plan_can_confirm_the_successor_of_a_strong_history():
    def schedule(code, name, offset, route):
        legs = []
        for k, (a, b) in enumerate(itertools.pairwise(route)):
            t = datetime.combine(START, datetime.min.time()) + timedelta(
                days=offset + k
            )
            legs.append(
                Flight(
                    code,
                    t,
                    t + timedelta(hours=1),
                    a,
                    b,
                    callsign=name,
                    category="A1",
                    ladd=code == FIRST,
                    first_lat=41.0,
                    last_lat=41.0,
                    first_lon=2.0,
                    last_lon=2.0,
                )
            )
        return flights_to_flights_df(legs)

    route = "ABACADAEAFAGA"
    alias = schedule("pia", "XYZ123", 0, route)
    old = schedule(FIRST, "N101", -24, route)
    new = schedule(SECOND, "N102", -12, route[:-1])
    filing = pl.DataFrame(
        {"pia_icao": ["pia"], "registration": ["N102"], "via_route": [True]}
    )

    def solve(*, plans=filing, register=None, current=new):
        d = IdentitySolver(
            alias, registration_observations=plans, aircraft_register=register
        )
        d.add_batch(current)
        d.add_batch(old)
        return d.resolve().row(0, named=True)

    history = solve(plans=None)
    assert history["accepted"] and history["predicted_icao"] == FIRST
    assert solve()["reason"] == "conflicting_sources"
    corrected = solve(register=_filed_change())
    assert (
        corrected["reason"] == "registration" and corrected["predicted_icao"] == SECOND
    )
    for other in (
        schedule(SECOND, "N102", -42, route[:-1]),
        schedule(SECOND, "N102", -12, "AXAYAZ"),
        schedule(SECOND, "N103", -12, route[:-1]),
    ):
        assert (
            solve(register=_filed_change(), current=other)["reason"]
            == "conflicting_sources"
        )


def test_report_preserves_separate_ordinary_addresses_and_gap():
    out = same_airframe(_days().reverse(), _decisions(), _records())
    assert out.rows() == [
        (
            "alias",
            FIRST,
            SECOND,
            START + timedelta(days=1),
            START + timedelta(days=6),
            4,
            7,
        )
    ]


@pytest.mark.parametrize(
    "field",
    [
        "aircraft_manufacturer",
        "aircraft_model",
        "serial_number",
        "openairframes_id",
        "registration_number",
    ],
)
def test_reuse_or_inconsistent_registration_prevents_merge(field):
    bad = _records().head(1).with_columns(pl.lit("other").alias(field))
    assert same_airframe(_days(), _decisions(), pl.concat([bad, _records()])).is_empty()


def test_insufficient_or_nonchronological_changes():
    for days in (
        _days().head(0),
        _days().head(3),
        _days().with_columns(predicted_icao=pl.Series([FIRST, SECOND, FIRST, SECOND])),
        _days().with_columns(day=pl.lit(START)),
    ):
        assert same_airframe(days, _decisions(), _records()).is_empty()
    unrelated = _decisions().with_columns(registration_candidates=pl.lit(3))
    assert same_airframe(_days(), unrelated, _records()).is_empty()
    missing = _records().with_columns(serial_number=pl.lit(None))
    assert same_airframe(_days(), _decisions(), missing).is_empty()


def _transfer(variant=""):
    def leg(address, hour, a, b, call=""):
        t = datetime.combine(START, datetime.min.time()) + timedelta(hours=hour)
        return Flight(
            address,
            t,
            t + timedelta(hours=1),
            a,
            b,
            callsign=call,
            category="A3",
            first_lat=40,
            last_lat=40,
            first_lon=3 if a == "B" else 0,
            last_lon=3 if b == "B" else 0,
        )

    def block(code):
        return [
            leg(code, 2, "A", "Q", "XYZ100"),
            leg(code, 6, "W" if variant == "broken" else "Q", "R", "XYZ101"),
            leg(code, 10, "R", "S", "XYZ102"),
            leg(code, 31, "S", "B", "XYZ103"),
        ]

    flights = block("pia1")
    if variant == "duplicate":
        flights += block("pia2")
    flights += [leg("later", 400 + 4 * k, "X", "Y", f"XYZ{200 + k}") for k in range(4)]
    old = [leg(FIRST, -2 - 10 * k, "F", "A") for k in range(5)]
    new = [
        leg(SECOND, (200 if variant == "gap" else 60) + 4 * k, "B", "G")
        for k in range(10)
    ]
    observations = pl.DataFrame({"pia_icao": ["later"], "registration": ["N102"]})
    calls = pl.DataFrame({"pia_icao": ["later"], "callsign": ["N102"]})
    records = _records().with_columns(
        day=pl.Series([START - timedelta(days=100), START + timedelta(days=1)]),
        certificate_issue_date=pl.Series(
            [None, START - timedelta(days=int(variant == "early"))]
        ),
    )
    if variant == "reused":
        records = pl.concat(
            [records, records.head(1).with_columns(serial_number=pl.lit("different"))]
        )
    d = IdentitySolver(
        flights_to_flights_df(flights),
        registration_observations=observations,
        callsign_observations=calls if variant != "filing" else None,
        aircraft_register=records,
    )
    d.add_batch(flights_to_flights_df(new))
    d.add_batch(flights_to_flights_df(old))
    profiles = {
        i: Profile(1, 2, 2, True, True, 480, 43000)
        for i in (FIRST, SECOND, "pia1", "pia2")
    }
    return d, profiles


def test_certificate_date_and_compatible_aircraft_corroborate_a_relocation():
    d, profiles = _transfer()
    assert {FIRST, SECOND} <= d.profile_candidates()
    result = d.resolve(profiles=profiles).filter(pl.col("pia_icao") == "pia1")
    assert result.select(
        "accepted", "reason", "predicted_icao", "supporting_alias"
    ).row(0) == (True, "certificate_change", SECOND, "later")
    for opts in (
        {"profiles": {}},
        {"policy": Policy(use_registered_histories=False)},
        {"forbidden_mapping": {"pia1": SECOND}},
        {"forbidden_mapping": {"later": SECOND}},
    ):
        rows = d.resolve(**({"profiles": profiles} | opts))
        assert not rows.filter(pl.col("pia_icao") == "pia1")["accepted"][0]


@pytest.mark.parametrize(
    "variant", ["broken", "duplicate", "gap", "early", "filing", "reused"]
)
def test_certificate_alone_cannot_identify_a_flight(variant):
    d, profiles = _transfer(variant)
    rows = d.resolve(profiles=profiles).filter(pl.col("pia_icao") != "later")
    assert not rows["accepted"].any()


def _renewal(variant=""):
    def flight(i, hour, a, b):
        t = datetime.combine(START, datetime.min.time()) + timedelta(hours=hour)
        return Flight(
            i,
            t,
            t + timedelta(hours=1),
            a,
            b,
            callsign="N101" if i == FIRST else "XYZ201",
            category="A1",
            first_lat=40,
            last_lat=40,
            first_lon=2 * (ord(a) - ord("A")),
            last_lon=2 * (ord(b) - ord("A")),
        )

    def block(i, t, stops):
        return [
            flight(i, t + 24 * k, a, b)
            for k, (a, b) in enumerate(itertools.pairwise(stops))
        ]

    old = block(FIRST, -300, "CACBCADAB")
    old += [flight(FIRST, 3 * k, a, b) for k, (a, b) in enumerate(zip("BACA", "ACAB"))]
    old.append(flight(FIRST, 15, "C" if variant == "route" else "B", "A"))
    flights = block("first", 48, "ABABACADABABA")
    flights += block("next", 482 if variant == "gap" else 350, "ABABACADABABA")
    if variant == "competing":
        flights += block("third", 360, "ABABACADABABA")
    records = _records().head(1)
    issue = START + timedelta(days=int(variant == "date"))
    before = START - timedelta(days=180)
    records = pl.concat([records, records]).with_columns(
        day=pl.Series([before, issue + timedelta(days=20 if variant == "late" else 1)]),
        certificate_issue_date=pl.Series([before, issue]),
    )
    if variant == "reuse":
        records = pl.concat(
            [records, records.head(1).with_columns(icao=pl.lit(SECOND))]
        )
    if variant == "same":
        records = records.with_columns(certificate_issue_date=pl.lit(before))
    d = IdentitySolver(flights_to_flights_df(flights), aircraft_register=records)
    d.add_batch(flights_to_flights_df(old))
    profiles = {
        i: Profile(1, 2, 1, False, False, 100, 2500)
        for i in ("first", "next", "third", FIRST)
    }
    return d, profiles


def test_new_certificate_supported_by_a_recurring_route_across_two_aliases():
    d, profiles = _renewal()
    assert FIRST in d.profile_candidates()
    policy = Policy(minimum_score=100)
    result = d.resolve(policy, profiles)
    assert result.select("reason", "predicted_icao", "supporting_alias").rows() == [
        ("renewal_series", FIRST, "next"),
        ("renewal_series", FIRST, "first"),
    ]
    for i in ("first", "next"):
        assert not d.resolve(policy, profiles, forbidden_mapping={i: FIRST})[
            "accepted"
        ].any()
    profiles["next"] = Profile(1, 2, 2, False, False, 100, 2500)
    assert not d.resolve(policy, profiles)["accepted"].any()


@pytest.mark.parametrize(
    "variant", ["date", "gap", "late", "reuse", "same", "competing", "route"]
)
def test_renewed_address_requires_an_unambiguous_history(variant):
    d, profiles = _renewal(variant)
    assert not d.resolve(Policy(minimum_score=100), profiles)["accepted"].any()


def _single_renewal(kind, variant=""):
    def flight(code, day, a, b, call="N101", hour=1):
        t = datetime.combine(START, datetime.min.time()) + timedelta(
            days=day, hours=hour
        )
        return Flight(
            code,
            t,
            t + timedelta(hours=1),
            a,
            b,
            callsign=call,
            category="A1",
            first_lat=40,
            last_lat=40,
            first_lon=ord(a) - 65,
            last_lon=ord(b) - 65,
            ladd=code == FIRST and kind == "return",
            pia=code == "alias",
        )

    path = "GAGBGD" * 4 + "GA"
    old = [
        flight(FIRST, n - len(path), a, b)
        for n, (a, b) in enumerate(itertools.pairwise(path))
    ]
    call = "XYZ202"
    if kind == "return":
        old.extend([flight(FIRST, -1, "A", "A", hour=h) for h in (1, 5)])
        names = "AA" + "EACA" * 5 + "A"
        hidden = [
            flight("alias", k, a, b, call)
            for k, (a, b) in enumerate(itertools.pairwise(names))
        ]
        old.extend(
            [
                flight(FIRST, 26, "A", "A", call),
                flight(FIRST, 30, "A", "A", "N101" if variant == "once" else call),
                flight(FIRST, 31, "A", "G"),
            ]
        )
    else:
        old.extend([flight(FIRST, 2, "A", "B"), flight(FIRST, 2, "B", "D", hour=5)])
        if variant == "shuttle":
            old[-1:] = [
                flight(FIRST, 2, "B", "A", hour=5),
                flight(FIRST, 2, "A", "D", hour=8),
            ]
        if variant == "local":
            old.insert(-1, flight(FIRST, 2, "B", "B", hour=3))
        hidden = [
            flight("alias", 15, "D", "E", call),
            flight("alias", 15, "F" if variant == "broken" else "E", "A", call, 5),
        ]
        names = ("AG" if variant == "route" else "AB") + "AGACAEAFAGA"
        hidden.extend(
            flight("alias", 16 + k, a, b, call)
            for k, (a, b) in enumerate(itertools.pairwise(names))
        )
        if variant == "missing":
            old[-2] = replace(old[-2], first_lon=None)
    if variant == "other":
        old[0] = replace(old[0], callsign="N102")
    # This issue remains relevant after a later renewal on the same registration.
    issue = START + timedelta(days=1 if variant == "date" else 0)
    earlier, later = START - timedelta(days=180), START + timedelta(days=90)
    records = pl.concat([_records().head(1)] * 3).with_columns(
        day=pl.Series(
            [earlier, issue + timedelta(days=15 if variant == "late" else 2), later]
        ),
        certificate_issue_date=pl.Series([earlier, issue, later]),
    )
    days = 10 if kind == "return" else 4
    offset = 100 if variant == "pressure" else 5
    readings = [(FIRST, START - timedelta(days=day), 0) for day in range(1, 15)] + [
        ("alias", hidden[0].takeoff_time.date() + timedelta(days=day), offset)
        for day in range(days)
    ]
    if variant == "inside":
        readings.append((FIRST, hidden[2].takeoff_time.date(), 0))
    solver = IdentitySolver(
        flights_to_flights_df(hidden),
        aircraft_register=records,
        altitude_observations=pl.DataFrame(
            readings, orient="row", schema=["icao", "day", "offset_ft"]
        ),
    )
    solver.add_batch(flights_to_flights_df(old))
    if variant == "competing":
        solver.add_batch(flights_to_flights_df([flight(SECOND, -70, "X", "Y", call)]))
    profiles = {i: Profile(1, 2, 2, False, True, 400, 35000) for i in ["alias", FIRST]}
    return solver, profiles


@pytest.mark.parametrize("kind", ["return", "circuit"])
def test_earlier_renewal_can_confirm_a_complete_history(kind):
    solver, profiles = _single_renewal(kind)
    policy = Policy(minimum_score=100)
    assert FIRST in solver.profile_candidates(100)
    row = solver.resolve(policy, profiles).row(0, named=True)
    assert row["accepted"] and row["reason"] == "certificate_renewal"
    assert row["predicted_icao"] == FIRST and row["supporting_alias"] is None
    assert not solver.resolve(policy, profiles, forbidden_mapping={"alias": FIRST})[
        "accepted"
    ].item()
    assert not solver.resolve(
        replace(policy, use_registered_histories=False), profiles
    )["accepted"].item()
    profiles[FIRST] = replace(profiles[FIRST], sda=1)
    assert not solver.resolve(policy, profiles)["accepted"].item()


@pytest.mark.parametrize(
    "kind,variant",
    list(
        itertools.product(
            ["return", "circuit"], ["other", "inside", "late", "pressure", "competing"]
        )
    )
    + [
        ("return", "date"),
        ("return", "once"),
        ("circuit", "broken"),
        ("circuit", "route"),
        ("circuit", "missing"),
        ("circuit", "shuttle"),
        ("circuit", "local"),
    ],
)
def test_single_renewal_rejects_incomplete_or_conflicting_evidence(kind, variant):
    solver, profiles = _single_renewal(kind, variant)
    assert not solver.resolve(Policy(minimum_score=100), profiles)["accepted"].item()


@pytest.mark.parametrize("conflict", ["moving", "brief", "local", "missing", "stale"])
def test_only_a_substantial_flight_can_eliminate_a_competing_user(conflict):
    solver, profiles = _single_renewal("return")
    # The rival used the same ID, then flew under its own registration
    # at a time when the alias was also away from the field.
    stamp = datetime.combine(START, datetime.min.time()) + timedelta(days=1, hours=1)
    rival = Flight(
        SECOND,
        stamp,
        stamp + timedelta(hours=1),
        "M",
        "P",
        callsign="N102",
        first_lat=40,
        first_lon=12,
        last_lat=40,
        last_lon=15,
        category="A1",
    )
    prior = replace(
        rival,
        callsign="XYZ202",
        takeoff_time=stamp - timedelta(days=2),
        landing_time=stamp - timedelta(days=2) + timedelta(hours=1),
    )
    if conflict == "brief":
        rival = replace(rival, landing_time=stamp + timedelta(minutes=10))
    if conflict == "local":
        rival = replace(rival, last_lon=12)
    if conflict == "missing":
        rival = replace(rival, last_lat=None)
    if conflict == "stale":
        rival = replace(rival, landing_time=stamp + timedelta(hours=22))
    solver.add_batch(flights_to_flights_df([prior, rival]))
    row = solver.resolve(Policy(minimum_score=100), profiles).row(0, named=True)
    assert row["accepted"] == (conflict == "moving")
    if row["accepted"]:
        assert row["predicted_icao"] == FIRST
