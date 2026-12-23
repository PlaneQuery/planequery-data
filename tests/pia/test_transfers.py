import gzip
import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import polars as pl

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.airframes import successive_registrations
from pia.handoffs import _path
from pia.history import histories, prepare_history
from pia.solver import IdentitySolver, Policy
from pia.transfers import RegistrationPeriods, linked_transfers

PIA = n_number_to_icao("N100")
FIRST = n_number_to_icao("N101")
SECOND = n_number_to_icao("N102")
DAY = date(2025, 1, 1)
CALL = "FLX77"


def leg(code, day, hour, origin, destination):
    lon = {"H": 0, "B": 3, "C": 5}
    start = datetime.combine(DAY, datetime.min.time()) + timedelta(days=day, hours=hour)
    return Flight(
        code,
        start,
        start + timedelta(hours=1),
        origin,
        destination,
        callsign={PIA: CALL, FIRST: "N101", SECOND: "N102"}[code],
        category="A3",
        first_lat=0,
        first_lon=lon[origin],
        last_lat=0,
        last_lon=lon[destination],
        pia=code == PIA,
    )


def parked(root, code, seconds, lon=0):
    time = datetime(2025, 1, 29, tzinfo=UTC).timestamp()
    path = _path(root, int(time // 86400), code)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = CALL if code == PIA else ""
    rows = [
        [16 * 3600 + t, 0, lon, "ground", 0, 0, 0, 0, {"flight": name}, "adsb_icao"]
        for t in seconds
    ]
    doc = {"icao": code, "timestamp": time, "trace": rows}
    path.write_bytes(gzip.compress(json.dumps(doc).encode()))


def dated_register():
    return pl.DataFrame(
        {
            "icao": [FIRST, SECOND],
            "registration_number": ["N101", "N102"],
            "day": [DAY, DAY + timedelta(days=21)],
            "certificate_issue_date": [DAY, DAY + timedelta(days=21)],
            "aircraft_manufacturer": ["Test"] * 2,
            "aircraft_model": ["Model"] * 2,
            "serial_number": ["007"] * 2,
            "openairframes_id": ["aircraft1"] * 2,
        }
    )


def test_warn_about_a_reused_address_without_treating_every_edit_as_a_change():
    original = dated_register()
    first = original.head(1)
    records = pl.concat(
        [
            original,
            first.with_columns(aircraft_model=pl.lit("Other model")),
            first.with_columns(serial_number=pl.lit("Unknown")),
            first.with_columns(serial_number=pl.lit(" 08b ")),
            first.with_columns(serial_number=pl.lit("08B")),
            first.with_columns(
                registration_number=pl.lit("N102"), serial_number=pl.lit("3")
            ),
        ]
    )
    solver = IdentitySolver(
        flights_to_flights_df([leg(PIA, 5, 9, "H", "C")]), aircraft_register=records
    )
    rows = pl.DataFrame({"predicted_icao": [FIRST, SECOND, FIRST, PIA, None]})
    result = solver.with_registered_serials(rows)
    assert result.select(rows.columns).equals(rows)
    assert result["registered_serials"].to_list() == [2, 1, 2, None, None]
    assert solver.with_registered_serials(rows.clear()).schema == result.schema


def test_dated_address_requires_flight_history_on_both_sides():
    def solve(day, early=(3, 11), late=(25, 28), reverse=False):
        solver = IdentitySolver(
            flights_to_flights_df([leg(PIA, day, 11, "H", "B")]),
            aircraft_register=dated_register(),
        )
        groups = [(FIRST, early), (SECOND, late)]
        for code, dates in reversed(groups) if reverse else groups:
            solver.add_batch(
                flights_to_flights_df([leg(code, k, 9, "B", "H") for k in dates])
            )
        return {e.real for e in solver.evidence[PIA] if solver._unreliable_history(e)}

    assert solve(9) == {SECOND}
    assert solve(27, reverse=True) == {FIRST}
    assert solve(19) == set()
    assert solve(25) == set()
    assert solve(27, early=(3,)) == set()
    assert solve(27, late=(25,)) == set()
    assert solve(27, early=(3, 26)) == set()


def test_strict_history_requires_evidence_for_the_registration_period():
    def reasons(target, days, earlier, later, source):
        solver = IdentitySolver(
            flights_to_flights_df([leg(PIA, d, 11, "B", "H") for d in days]),
            aircraft_register=dated_register(),
        )
        for code, dates in [(SECOND, later), (FIRST, earlier)]:
            if dates:
                solver.add_batch(
                    flights_to_flights_df([leg(code, d, 8, "H", "B") for d in dates])
                )
        return solver.registration_exclusions(
            pl.DataFrame(
                {
                    "pia_icao": [PIA],
                    "predicted_icao": [target],
                    "reason": [source],
                    "supporting_alias": [None],
                }
            )
        )

    uncertain = {PIA: "ambiguous_registration_period"}
    old, new = (-20, -10), (30, 40)
    # The two register snapshots are on days 0 and 21. A flight in
    # the gap could complete a trip under either registration.
    for code in (FIRST, SECOND):
        assert reasons(code, [1, 10], old, new, "history") == uncertain
        assert reasons(code, [1, 10], old, new, "model_history") == uncertain
        assert not reasons(code, [1, 10], old, new, "observed_handoffs")
    # The nearer side also agrees with an observation in the register.
    assert not reasons(SECOND, [15, 23], old, new, "history")
    assert not reasons(FIRST, [-2, 6], old, new, "history")
    # In the gap require a much closer contact. Test both directions.
    assert reasons(SECOND, [12, 19], old, new, "history") == uncertain
    assert not reasons(SECOND, [12, 19], old, (20, 25), "history")
    assert not reasons(FIRST, [2, 5], (-2, 2), new, "history")
    # Without the other history, registrations cannot settle the date.
    assert reasons(SECOND, [15, 23], (), new, "history") == uncertain
    assert reasons(FIRST, [-2, 6], old, (30,), "history") == uncertain
    assert reasons(SECOND, [21, 22], (), new, "history") == uncertain
    assert reasons(FIRST, [-2, -1], old, (), "history") == uncertain
    # An interleaved schedule has direct flight evidence for the period.
    assert not reasons(FIRST, [1, 10], (2, 8), (), "history")
    assert not reasons(SECOND, [1, 10], (), (2, 8), "history")
    # A short stop at either end cannot settle an interval spanning
    # observations of both addresses.
    assert reasons(FIRST, [-2, 22], (-10, -2), (80, 90), "history") == uncertain
    assert reasons(SECOND, [-2, 22], (-100, -80), (23, 40), "history") == uncertain
    # The far end alone can already point to the other registration.
    assert reasons(SECOND, [-2, 19], (-100, -80), (20, 25), "history") == uncertain
    assert reasons(FIRST, [2, 22], (-5, 2), (80, 90), "history") == uncertain
    # A snapshot supplies a day, not an exact time.
    assert not reasons(SECOND, [0, 19], (-100, -80), (20, 25), "history")
    assert not reasons(FIRST, [2, 21], (-5, 2), (80, 90), "history")


def test_middle_address_has_an_earlier_and_a_later_period():
    third = n_number_to_icao("N103")
    extra = (
        dated_register()
        .tail(1)
        .with_columns(
            icao=pl.lit(third),
            registration_number=pl.lit("N103"),
            day=pl.lit(DAY + timedelta(days=42)),
        )
    )
    rows = pl.concat([dated_register(), extra]).reverse()
    assert successive_registrations(rows) == {}
    periods = RegistrationPeriods(rows)
    assert periods.previous == {SECOND: FIRST, third: SECOND}

    def observe(code, dates):
        legs = [replace(leg(FIRST, day, 8, "H", "B"), icao=code) for day in dates]
        periods.observe(prepare_history(flights_to_flights_df(legs)), {code})

    def alias(*days):
        legs = flights_to_flights_df([leg(PIA, d, 11, "B", "H") for d in days])
        return next(iter(histories(prepare_history(legs))))

    observe(SECOND, [20, 23])
    assert periods.uncertain(alias(10, 15), SECOND)
    assert periods.uncertain(alias(28, 31), SECOND)
    assert not periods.uncertain(alias(21, 22), SECOND)
    observe(FIRST, [-10, 0])
    observe(third, [42, 52])
    assert not periods.uncertain(alias(5, 21), SECOND)
    assert not periods.uncertain(alias(21, 28), SECOND)
    assert periods.uncertain(alias(30, 33), SECOND)
    assert periods.contradicts(alias(-3, -1), SECOND)
    assert periods.contradicts(alias(43, 44), SECOND)
    assert not periods.contradicts(alias(30, 33), SECOND)

    # Reject the whole chain if any link fails the register checks.
    for invalid in (
        extra.with_columns(day=pl.lit(DAY + timedelta(days=20))),
        extra.with_columns(day=pl.lit(None, dtype=pl.Date)),
        extra.with_columns(registration_number=pl.lit("N104")),
    ):
        assert not RegistrationPeriods(pl.concat([rows, invalid])).addresses

    def reuse(index):
        other = rows.slice(index, 1).with_columns(
            serial_number=pl.lit("Another"),
            openairframes_id=pl.lit("Other"),
            day=pl.lit(DAY + timedelta(days=100)),
        )
        return RegistrationPeriods(pl.concat([rows, other])).previous

    assert reuse(0) == {SECOND: FIRST}
    assert reuse(1) == {}
    assert reuse(2) == {third: SECOND}


def test_reuse_can_challenge_a_crossing_history_but_never_establish_a_pair():
    rows = dated_register()
    other = rows.head(1).with_columns(
        serial_number=pl.lit("Another"),
        openairframes_id=pl.lit("Other"),
        day=pl.lit(DAY + timedelta(days=40)),
    )

    def observe(extra, old=(-10, -1), new=(19, 45)):
        register = pl.concat([rows, extra]).reverse()
        assert successive_registrations(register) == {}
        periods = RegistrationPeriods(register)
        for code, days in [(FIRST, old), (SECOND, new)]:
            legs = [leg(code, day, 8, "H", "B") for day in days]
            periods.observe(prepare_history(flights_to_flights_df(legs)), {code})
        assert not periods.addresses and not periods.spans
        return periods

    def alias(*days):
        legs = flights_to_flights_df([leg(PIA, d, 11, "B", "H") for d in days])
        return next(iter(histories(prepare_history(legs))))

    periods = observe(other)
    crossing = alias(6, 23)
    for code in (FIRST, SECOND):
        assert periods.uncertain(crossing, code)
        assert not periods.contradicts(crossing, code)
        assert not periods.uncertain(alias(6, 21), code)
        assert not periods.uncertain(alias(21, 28), code)
        assert not observe(other, (-10, 30), (5, 45)).uncertain(crossing, code)
        # Descriptive edits and incomplete records don't prove reuse.
        for value in ("007", "UNKNOWN", None):
            edit = other.with_columns(serial_number=pl.lit(value, dtype=pl.String))
            assert not observe(edit).uncertain(crossing, code)
    later = other.with_columns(icao=pl.lit(SECOND), registration_number=pl.lit("N102"))
    assert observe(later).uncertain(crossing, FIRST)
    invalid = rows.head(1).with_columns(
        day=pl.lit(None, dtype=pl.Date), registration_number=pl.lit("N104")
    )
    assert not observe(pl.concat([other, invalid])).uncertain(crossing, SECOND)


def test_an_excellent_history_match_can_still_be_on_the_wrong_registration():
    def flights(code, start):
        routes = [("H", "B"), ("B", "H"), ("H", "C"), ("C", "H")]
        return flights_to_flights_df(
            [
                replace(leg(code, day, 2 + n * 3, a, b), ladd=True, callsign="")
                for day in range(start, start + 7)
                for n, (a, b) in enumerate(routes)
            ]
        )

    solver = IdentitySolver(flights(PIA, 13), aircraft_register=dated_register())
    solver.add_batch(flights(SECOND, 20))
    policy = Policy(conservative=True, reject_registration_conflicts=True)
    regular = solver.resolve(Policy(conservative=True))
    assert regular.select("accepted", "reason").row(0) == (True, "history")
    assert solver.resolve(policy).select("accepted", "reason").row(0) == (
        False,
        "ambiguous_registration_period",
    )
    assert solver.resolve_identities().is_empty()
    # Now there is evidence of activity on the earlier address, well
    # before the proposed change. The later address is much closer.
    solver.add_batch(flights(FIRST, -100))
    assert solver.resolve_identities()["predicted_icao"].to_list() == [SECOND]


def split_histories(before=1, after=3, *, disconnect=False, **options):
    """Two aliases, each with a strong history on a different address."""
    other = n_number_to_icao("N103")

    def trips(code, start):
        routes = [("H", "B"), ("B", "H"), ("H", "C"), ("C", "H")]
        flights = [
            replace(
                leg(PIA if code == other else code, day, 2 + n * 3, a, b),
                icao=code,
                ladd=True,
                callsign="FLE112" if code in (PIA, FIRST) else "XLC311",
            )
            for day in range(start, start + 11)
            for n, (a, b) in enumerate(routes)
        ]
        if code == PIA and disconnect:
            flights[-1] = replace(flights[-1], landing_airport_ident="B", last_lon=3)
        return flights_to_flights_df(flights)

    aliases = pl.concat([trips(PIA, 0), trips(other, 11)])
    solver = IdentitySolver(aliases, aircraft_register=dated_register(), **options)
    solver.add_batch(trips(SECOND, 21 + after))
    solver.add_batch(trips(FIRST, -10 - before))
    return solver, other


def test_closer_aliases_require_an_ordered_gap_and_two_ordinary_dates():
    other = n_number_to_icao("N103")
    assigned = {PIA: FIRST, other: SECOND}

    def check(first_end, second_start, *, gap=11, one_date=False, flip=False):
        # The first alias is in flight from 00:00 to 01:00 on day 10.
        periods = RegistrationPeriods(dated_register())
        ordinary = [
            leg(FIRST, 10, first_end - 1, "B", "H"),
            leg(SECOND, 10, second_start, "H", "C"),
            leg(SECOND, 12, second_start, "C", "H"),
        ]
        if not one_date:
            ordinary.append(leg(FIRST, 8, first_end - 1, "H", "B"))
        periods.observe(
            prepare_history(flights_to_flights_df(ordinary)), {FIRST, SECOND}
        )
        legs = [
            leg(PIA, 10, 0, "H", "B"),
            replace(leg(PIA, 10, 1 + gap, "B", "H"), icao=other),
        ]
        alias = {
            h.icao: h for h in histories(prepare_history(flights_to_flights_df(legs)))
        }
        return set(
            periods.closer_aliases(
                {PIA: SECOND, other: FIRST} if flip else assigned, alias
            )
        )

    # With an 11-hour gap, 23 hours to the ordinary flight gives an
    # exact tie after the one-hour allowance. Only a larger gap counts.
    assert not check(-23, 36)
    assert check(-24, 36) == {(PIA, other)}
    assert check(-23, 37) == {(other, PIA)}
    assert not check(-24, 37, one_date=True)
    assert not check(-24, 37, flip=True)
    assert not check(-24, 37, gap=-1)
    assert not check(80, 12)  # The ordinary histories overlap.
    assert not check(1, 37)
    assert not check(-24, 12)
    assert check(-200 * 24, 100 * 24, gap=90 * 24) == {(PIA, other)}
    assert not check(-200 * 24, 100 * 24, gap=90 * 24 + 1)


def test_registration_check_uses_the_adjacent_alias_in_both_directions():
    reject = Policy(conservative=True, reject_registration_conflicts=True)
    for before, after in ((1, 3), (3, 1), (3, 3), (1, 1)):
        solver, other = split_histories(before, after)
        selected = solver.resolve_identities(reject_registration_conflicts=False)
        assert dict(selected.select("pia_icao", "predicted_icao").rows()) == {
            PIA: FIRST,
            other: SECOND,
        }
        # 14 hours between the aliases. The gap to an ordinary flight is
        # either 14 or 62 hours. The larger one is ambiguous despite two
        # independently convincing matches. Never switch to the other address.
        expected = {i for i, gap in [(PIA, before), (other, after)] if gap == 3}
        strict = solver.resolve(reject)
        lost = strict.filter(~pl.col("accepted"))
        assert set(lost["pia_icao"]) == expected
        assert set(lost["reason"]) <= {"ambiguous_registration_period"}
        assert solver.resolve_identities().equals(
            selected.filter(~pl.col("pia_icao").is_in(sorted(expected)))
        )


def test_adjacent_alias_requires_independent_evidence_and_withdraws_dependents():
    solver, other = split_histories()
    decisions = solver.resolve(Policy(conservative=True))
    selected = solver.resolve_identities(reject_registration_conflicts=False)
    expected = {other: "ambiguous_registration_period"}
    assert (
        solver.registration_exclusions(selected.reverse(), diagnostics=decisions)
        == expected
    )
    # The auxiliary lookup cannot support a timeline if it overlaps flights.
    overlap = selected.with_columns(timeline_compatible=pl.col("pia_icao") != PIA)
    assert not solver.registration_exclusions(overlap, diagnostics=decisions)
    for one, two in ((PIA, other), (other, PIA)):
        circular = decisions.with_columns(
            supporting_alias=pl.when(pl.col("pia_icao") == one).then(pl.lit(two))
        )
        assert not solver.registration_exclusions(selected, diagnostics=circular)

    dependents = pl.DataFrame(
        {
            "pia_icao": ["third", "fourth"],
            "predicted_icao": [SECOND, SECOND],
            "reason": ["history_anchor", "history_anchor"],
            "supporting_alias": [other, "third"],
        }
    )
    complete = pl.concat([decisions.select(dependents.columns), dependents])
    assert solver.registration_exclusions(complete) == {
        **expected,
        "third": "withheld_support",
        "fourth": "withheld_support",
    }

    broken, _ = split_histories(disconnect=True)
    assert not broken.registration_exclusions(selected, diagnostics=decisions)


def test_only_an_independent_history_can_challenge_the_selected_period():
    solver, other = split_histories()
    decisions = solver.resolve(Policy(conservative=True))
    selected = decisions.filter("accepted")

    def challenge(witness="history", subject="history"):
        rows = selected.with_columns(
            reason=pl.when(pl.col("pia_icao") == PIA)
            .then(pl.lit(witness))
            .otherwise(pl.lit(subject))
        )
        return solver.registration_exclusions(rows)

    expected = {other: "ambiguous_registration_period"}
    assert challenge(subject="model_history") == expected
    assert challenge(subject="service_change") == expected
    assert not challenge(subject="observed_handoffs")
    assert not challenge(witness="model_history")
    assert not challenge(witness="registration")

    # No confirmation from another alias, profile, or joint ranking
    # can replace a direct comparison to the witness's address.
    contact = next(e for e in solver.evidence[PIA] if e.real == FIRST)
    for faulty in (
        replace(contact, matches=0),
        replace(contact, stale_timing=True),
        replace(contact, unconfirmed_stop=True),
        replace(contact, implausible_switch=True),
        replace(contact, shared_callsigns=0, shared_routes=1),
    ):
        solver.evidence[PIA] = [faulty]
        assert not challenge()
    solver.evidence[PIA] = []
    assert not challenge()


def test_registration_conflict_removes_the_witness_before_the_timing_check():
    solver, other = split_histories(
        registration_observations=pl.DataFrame(
            {"pia_icao": [PIA], "registration": ["N102"]}
        )
    )
    rows = pl.DataFrame(
        {
            "pia_icao": [PIA, other],
            "predicted_icao": [FIRST, SECOND],
            "reason": ["registration", "history"],
            "supporting_alias": [None, None],
        }
    )
    assert solver.registration_exclusions(rows) == {PIA: "contrary_registration"}


def test_a_route_registration_alone_cannot_challenge_a_neighbour():
    for route in (False, True):
        solver, other = split_histories(
            registration_observations=pl.DataFrame(
                {"pia_icao": [PIA], "registration": ["N101"], "via_route": [route]}
            )
        )
        selected = pl.DataFrame(
            {
                "pia_icao": [PIA, other],
                "predicted_icao": [FIRST, SECOND],
                "reason": ["registration", "history"],
                "supporting_alias": [None, None],
            }
        )
        assert solver.registration_exclusions(selected) == (
            {} if route else {other: "ambiguous_registration_period"}
        )


def test_registration_claim_needs_a_contact_if_another_period_is_visible():
    def solve(first, second):
        aliases = [
            replace(leg(PIA, day, 12, "H", "B"), callsign="N102") for day in (22, 23)
        ]
        solver = IdentitySolver(
            flights_to_flights_df(aliases), aircraft_register=dated_register()
        )
        for group in (first, second):
            if group:
                solver.add_batch(flights_to_flights_df(group))
        return (
            solver.resolve(
                Policy(conservative=True, reject_registration_conflicts=True)
            )
            .select("accepted", "reason")
            .row(0)
        )

    old = [leg(FIRST, day, 10, "C", "C") for day in (3, 4)]
    disjoint = [leg(SECOND, 27, 9, "C", "H")]
    connected = [leg(SECOND, 27, 9, "B", "H")]
    rejected = (False, "ambiguous_registration_period")
    assert solve(old, []) == rejected
    assert solve([], []) == rejected
    assert solve(old, disjoint) == rejected
    assert solve(old, connected) == (True, "registration")
    assert solve(old, [leg(SECOND, 75, 9, "B", "H")]) == rejected
    assert solve([], disjoint) == (True, "registration")


def test_an_unordered_airframe_can_still_make_a_missing_address_ambiguous():
    aliases = flights_to_flights_df(
        [replace(leg(PIA, day, 12, "H", "B"), callsign="N102") for day in (22, 23)]
    )
    register = dated_register()
    extra = register[:1].with_columns(
        icao=pl.lit(n_number_to_icao("N103")), registration_number=pl.lit("N103")
    )
    rows = pl.concat([register, extra])
    assert not RegistrationPeriods(rows).addresses
    solver = IdentitySolver(aliases, aircraft_register=rows)
    assert solver.resolve(Policy(conservative=True))["accepted"].item()
    assert solver.resolve_identities().is_empty()
    # A missing or inconsistent number on the only other row cannot
    # establish a second registered address.
    for name in [None, "N104"]:
        other = extra.with_columns(registration_number=pl.lit(name, dtype=pl.String))
        solver = IdentitySolver(
            aliases, aircraft_register=pl.concat([register[1:], other])
        )
        assert solver.resolve_identities().height == 1


def test_ambiguous_register_cannot_establish_periods():
    register = dated_register()
    extra = register[:1].with_columns(serial_number=pl.lit("another"))
    assert not RegistrationPeriods(pl.concat([register, extra])).addresses
    assert not RegistrationPeriods(register.clear()).addresses
    assert not RegistrationPeriods(register.drop("day")).addresses
    assert not RegistrationPeriods(pl.DataFrame()).addresses


def test_change_requires_independent_trips_and_observed_switch(tmp_path):
    alias = flights_to_flights_df(
        [
            leg(PIA, 8, 11, "H", "B"),
            leg(PIA, 28, 13, "H", "C"),
            leg(PIA, 28, 15, "C", "H"),
        ]
    )
    ordinary = [leg(FIRST, 8, 8, "C", "H"), leg(FIRST, 9, 8, "B", "H")]
    for code, days in [(FIRST, range(10, 21)), (SECOND, range(22, 36))]:
        for day in days:
            if day != 28:
                dest = "B" if day % 2 else "C"
                ordinary += [
                    leg(code, day, 9, "H", dest),
                    leg(code, day, 13, dest, "H"),
                ]
    flights = flights_to_flights_df(ordinary)
    solver = IdentitySolver(alias)
    solver.add_batch(flights)
    decisions = pl.DataFrame(
        {
            "pia_icao": [PIA],
            "predicted_icao": [None],
            "reason": ["weak_evidence"],
            "accepted": [False],
            "registration_candidates": [0],
        }
    )
    register = dated_register()

    def links(rows=register, source=flights, results=decisions):
        return linked_transfers(
            solver.index, solver.evidence, results, rows, source.lazy(), tmp_path
        )

    parked(tmp_path, PIA, [0, 8])
    assert links().is_empty()
    parked(tmp_path, SECOND, [100, 110], lon=0.003)
    assert links().is_empty()
    parked(tmp_path, SECOND, [100, 110])
    assert links().rows() == [
        (PIA, FIRST, SECOND, DAY + timedelta(days=8), DAY + timedelta(days=28), 2, 3)
    ]
    assert links(
        register.with_columns(serial_number=pl.Series(["007", "009"]))
    ).is_empty()
    # Even an incomplete register entry can reveal a recycled address.
    for row in [register.head(1), register.tail(1)]:
        reuse = row.with_columns(
            day=pl.lit(DAY + timedelta(days=49)),
            certificate_issue_date=pl.lit(DAY + timedelta(days=26)),
            serial_number=pl.lit(None, dtype=pl.String),
        )
        assert links(pl.concat([register, reuse])).is_empty()
    assert links(source=flights.with_columns(callsign=pl.lit("N101"))).is_empty()
    assert links(
        results=decisions.with_columns(registration_candidates=pl.lit(1))
    ).is_empty()
    solver.index.ordinary_by_callsign[CALL].add(n_number_to_icao("N103"))
    assert links().is_empty()


def test_recycled_address_needs_support_on_the_proposed_side_of_a_change():
    rows = dated_register()

    def use(row, day):
        return row.with_columns(
            serial_number=pl.lit("Other"),
            openairframes_id=pl.lit("Another"),
            day=pl.lit(DAY + timedelta(days=day)),
        )

    def check(register, target, days, span):
        periods = RegistrationPeriods(register.reverse())
        if days:
            obs = [leg(target, d, 10, "H", "C") for d in days]
            periods.observe(prepare_history(flights_to_flights_df(obs)), {target})
        cases = [leg(PIA, d, 11, "B", "H") for d in span]
        alias = next(iter(histories(prepare_history(flights_to_flights_df(cases)))))
        return periods.uncertain(alias, target)

    old = pl.concat([rows, use(rows.head(1), 40)])
    new = pl.concat([rows, use(rows.tail(1), -20)])
    # The alias lies in the observation gap or extends into the
    # opposite registration. Only one side has ordinary flights.
    for case in [(1, 14), (-2, 14)]:
        assert check(old, SECOND, [15, 28], case)
        assert not check(old, SECOND, [14, 28], case)
        assert not check(old, SECOND, [-10, 28], case)
        assert not check(old, SECOND, [], case)
    for case in [(6, 18), (22, 25)]:
        assert check(new, FIRST, [-3, 5], case)
        assert not check(new, FIRST, [-3, case[0]], case)
        assert not check(new, FIRST, [-3, 30], case)
        assert not check(new, FIRST, [], case)
    # Ties on the endpoint of the proposed registration are inconclusive.
    assert not check(old, SECOND, [22, 28], (1, 21))
    assert not check(new, FIRST, [-3, -1], (0, 18))
    # Reuse on the proposed address itself can put another
    # airframe between the change and the alias.
    assert not check(old, FIRST, [1, 43], (50, 55))
    assert not check(new, SECOND, [-17, 45], (-32, -27))
    assert check(old, FIRST, [-10, 1], (2, 25))  # original crossing test
    # An unrelated edit, conflicting date or unconfirmed number on
    # the proposed target must not establish the additional condition.
    bad = use(rows.tail(1), 21)
    for edit in (
        bad,
        bad.with_columns(day=pl.lit(None, dtype=pl.Date)),
        bad.with_columns(serial_number=pl.lit("UNKNOWN")),
        bad.with_columns(registration_number=pl.lit("N105")),
    ):
        assert not check(pl.concat([old, edit]), SECOND, [15, 28], (1, 14))
