import gzip
import json
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from pia.amendments import Amendment, same_flight
from pia.filed_routes import Routes, Update
from pia.plan_tracks import (
    Position,
    Query,
    equipment_queries,
    matches_track,
    queries,
    self_calls,
)
from scripts.pia.track_plans import _arrival, _matches, _positions, verify

START = datetime(2026, 2, 1, 12, tzinfo=UTC).replace(tzinfo=None)
EPOCH = int(START.replace(tzinfo=UTC).timestamp())
CODE = n_number_to_icao("N123")


def _flights(alias, route, *, offset=0):
    for n, (o, d) in enumerate(pairwise(route)):
        t = START + timedelta(days=5 * (n + offset))
        yield {
            "icao": "af1000" if alias else CODE,
            "callsign": "FLY17" if alias else "N123",
            "category": "A1",
            "takeoff_time": t,
            "landing_time": t + timedelta(hours=1),
            "takeoff_airport_ident": o,
            "landing_airport_ident": d,
            "first_lat": 40.0 if o == "H" else 43.0,
            "last_lat": 40.0 if d == "H" else 43.0,
            "first_lon": -72.0,
            "last_lon": -72.0,
        }


def test_disjoint_histories_only_nominate_a_registration():
    route = "H" + "AHBHCHDHEHFH" * 2
    aliases = Routes(pl.DataFrame(_flights(True, route)), set())
    normal = pl.LazyFrame(list(_flights(False, route, offset=-24)))
    candidates = queries(aliases, normal, [], set())
    assert len(candidates) == 1
    assert candidates[0].registration == "N123"
    assert not candidates[0].departures
    assert not queries(aliases, normal, [], {"af1000"})
    overlapping = pl.LazyFrame(list(_flights(False, route, offset=-23)))
    assert not queries(aliases, overlapping, [], set())


def test_an_amended_route_needs_both_precise_times_on_one_filing():
    route = "H" + "AHBH" * 6
    aliases = Routes(pl.DataFrame(_flights(True, route)), set())
    normal = pl.LazyFrame(list(_flights(False, route, offset=-24)))
    report = Update("g1", "FLY17", "N123", "", "Z", "A", START.isoformat(), "")
    amended = report._replace(
        origin="H", departure="", arrival=(START + timedelta(hours=1)).isoformat()
    )

    def nominate(other):
        return queries(
            aliases,
            normal,
            [(START.date(), r) for r in (report, other)],
            set(),
        )

    assert nominate(amended)[0].departures == {("g1", START)}
    assert not nominate(amended._replace(gufi="g2"))
    assert not nominate(amended._replace(registration="N321"))
    assert not nominate(
        amended._replace(arrival=(START + timedelta(minutes=70)).isoformat())
    )


@pytest.mark.parametrize(
    "variant",
    ["valid", "already", "conflict", "roster", "origin", "separate", "gap", "no_self"],
)
def test_self_identified_alias_and_previous_equipment_code_need_a_real_change(variant):
    code = n_number_to_icao("N345")
    observed = [
        dict(row, icao=code, callsign="N345") for row in _flights(True, "HAHBHAH")
    ]
    previous = list(_flights(False, "HAHBHAH", offset=-7 if variant == "gap" else -6))
    if variant == "roster":
        previous[0]["callsign"] = "N999"
    if variant == "no_self":
        for row in previous:
            row["callsign"] = "FLY11"
    filing = Update("g", "N345", "N345", CODE, "H", "A", START.isoformat(), "")
    rows = [(START.date(), filing)]
    if variant == "conflict":
        rows.append((START.date(), filing._replace(gufi="g2", address="aaaaaa")))
    if variant == "origin":
        rows = [(START.date(), filing._replace(origin="B"))]
    if variant == "separate":
        rows = [
            (START.date(), filing._replace(registration="")),
            (START.date(), filing._replace(address="")),
        ]
    f = pl.DataFrame(observed)
    assert self_calls(f)[START.date() - timedelta(days=1)] == {b"N345"}
    queries = equipment_queries(
        Routes(f, set()),
        pl.LazyFrame(previous),
        rows,
        {code} if variant == "already" else set(),
    )
    if variant == "valid":
        assert queries == [
            Query(
                code,
                "N345",
                "N123",
                frozenset({("g", START)}),
                observed[-1]["landing_time"].date(),
                filed_as="N345",
            )
        ]
    else:
        assert not queries


@pytest.mark.parametrize(
    "variant",
    [
        "match",
        "late",
        "reused",
        "wrong_code",
        "separate",
        "single",
        "ordinary",
        "without",
    ],
)
def test_unseen_equipment_requires_a_unique_registry_record_and_repeat_trip(variant):
    code = n_number_to_icao("N345")
    observed = [dict(row, icao=code) for row in _flights(True, "HAHBH" * 5)]
    if variant != "single":
        observed.insert(
            1,
            dict(
                observed[0],
                takeoff_time=START + timedelta(hours=2),
                landing_time=START + timedelta(hours=3),
                takeoff_airport_ident="A",
                landing_airport_ident="H",
            ),
        )
    filing = Update("g", "FLY17", "N345", CODE, "H", "A", START.isoformat(), "")
    rows = [(START.date(), filing)]
    if variant == "separate":
        rows = [
            (START.date(), filing._replace(registration="")),
            (START.date(), filing._replace(address="")),
        ]
    entry = {
        "icao": CODE,
        "registration_number": "N124" if variant == "wrong_code" else "N123",
        "openairframes_id": "123",
        "serial_number": "001",
        "aircraft_manufacturer": "Example",
        "aircraft_model": "Transport",
        "day": START.date() + timedelta(days=1 if variant == "late" else -90),
    }
    register = [entry]
    if variant == "reused":
        register.append(dict(entry, serial_number="002"))
    normal = pl.LazyFrame(list(_flights(False, "HAHBH")))
    if variant != "ordinary":
        normal = normal.limit(0)
    candidates = equipment_queries(
        Routes(pl.DataFrame(observed), set()),
        normal,
        rows,
        set(),
        register=pl.DataFrame(register) if variant != "without" else None,
    )
    if variant == "match":
        assert len(candidates) == 1
        assert candidates[0].registration == "N123"
        assert candidates[0].filed_as == "N345"
        assert candidates[0].require_second_flight
    else:
        assert not candidates


def _point(n):
    return Position(1000 * (EPOCH + n * 10), 40 + n * 0.01, -70, 5000 + n * 10)


def _register():
    return pl.DataFrame(
        [
            {
                "icao": CODE,
                "registration_number": "N123",
                "openairframes_id": "001",
                "serial_number": "004",
                "aircraft_manufacturer": "Example",
                "aircraft_model": "Example",
                "day": START.date() - timedelta(days=400),
            }
        ]
    )


@pytest.mark.parametrize(
    "variant",
    [
        "valid",
        "overlap",
        "same_suffix",
        "ambiguous",
        "late",
        "inconsistent",
        "category",
        "unpaired",
        "remote",
        "wrong_day",
        "stale",
        "excluded",
    ],
)
def test_registration_before_a_service_number_with_a_filed_code(variant):
    flights = list(_flights(True, "HA"))
    previous = list(_flights(False, "HAHBH", offset=-80 if variant == "stale" else -10))
    register = _register()
    if variant == "late":
        register = register.with_columns(day=pl.lit(START.date() + timedelta(days=1)))
    if variant == "same_suffix":
        flights[0]["callsign"] = "FLY123"
    if variant == "overlap":
        previous.append(dict(flights[0], icao=CODE, callsign="N123"))
    if variant == "ambiguous":
        flights.append(dict(flights[0], icao="af1001"))
    if variant == "category":
        flights[0]["category"] = "A3"
    if variant == "inconsistent":
        previous[0]["callsign"] = "FLY17"
    if variant == "remote":
        previous[-1]["last_lat"] = 39.0
    call = flights[0]["callsign"]
    update = Update("g", call, call, CODE, "H", "A", START.isoformat(), "")
    day = START.date() + timedelta(days=int(variant == "wrong_day"))
    rows = [(day, update)]
    if variant == "unpaired":
        rows = [
            (day, update._replace(address="")),
            (day, update._replace(registration="")),
        ]
    q = equipment_queries(
        Routes(pl.DataFrame(flights), {CODE} if variant == "excluded" else set()),
        pl.LazyFrame(previous),
        rows,
        set(),
        register=register,
    )
    if variant == "valid":
        assert len(q) == 1
        assert isinstance(q[0], Amendment)
        assert q[0].registration == "N123" and q[0].filed_as == call
        assert not q[0].confirmed_arrival
    else:
        assert not q


@pytest.mark.parametrize(
    "conflict", ["none", "stale", "not_flying", "no_handoff", "unregistered"]
)
def test_earlier_name_without_a_filed_code_needs_a_close_switch(conflict):
    route = "HAHBHCHDHEHFH"
    flights = list(_flights(True, route))
    previous = list(_flights(False, route, offset=-12))
    if conflict == "no_handoff":
        previous[-1]["last_lat"] = 39.0
    reg = "" if conflict == "none" else "N777"
    if conflict not in {"none", "unregistered"}:
        other = next(
            _flights(False, "HA", offset=-100 if conflict == "not_flying" else 0)
        )
        previous.append(dict(other, callsign=reg, icao=n_number_to_icao(reg)))
    update = Update("g", "FLY17", reg, "", "H", "A", START.isoformat(), "")
    q = equipment_queries(
        Routes(pl.DataFrame(flights), set()),
        pl.LazyFrame(previous),
        [(START.date(), update)],
        set(),
        register=_register(),
    )
    assert [r.registration for r in q] == (
        ["N123"] if conflict in {"none", "stale"} else []
    )


@pytest.mark.parametrize(
    "variant",
    ["correct", "origin", "other_date", "departure", "silent", "other_alias", "late"],
)
def test_secondary_support_needs_a_separate_precise_flight_naming_the_alias(variant):
    route = "H" + "AHBHCHDHEHFH" * 2
    alias = n_number_to_icao("N345")
    flights = [dict(f, icao=alias) for f in _flights(True, route)]
    if variant == "other_alias":
        flights.append(dict(flights[-1], icao="af1001"))
    previous = list(_flights(False, route, offset=-24))
    other = flights[2]
    day = other["takeoff_time"].date()
    t = other["takeoff_time"] + timedelta(minutes=7 if variant == "departure" else 0)
    own = Update(
        "second",
        "FLY17",
        "N345",
        "",
        "Z" if variant == "origin" else "H",
        "B",
        t.isoformat(),
        "",
    )
    end = flights[0]["landing_time"] + timedelta(minutes=2 if variant == "late" else 0)
    first = Update(
        "first", "FLY17", "", "", "H", "A", START.isoformat(), end.isoformat()
    )
    rows = [(START.date(), first)]
    if variant != "silent":
        rows.append((START.date() if variant == "other_date" else day, own))
    q = equipment_queries(
        Routes(pl.DataFrame(flights), set()),
        pl.LazyFrame(previous),
        rows,
        set(),
        register=_register(),
    )
    assert len(q) == 1
    assert q[0].confirmed_arrival == (variant == "correct")


def _amendment():
    return Amendment(
        "af1000",
        "FLY17",
        "N123",
        START.date(),
        "g",
        START,
        START + timedelta(seconds=800),
        START,
        "",
        "",
        False,
    )


def test_name_change_requires_one_flight_and_consistent_amendments():
    q = _amendment()._replace(address=CODE, filed_as="FLY17")
    first = Update("g", "N123", "FLY17", CODE, "H", "A", "", "")
    later = first._replace(callsign="FLY17", departure=START.isoformat())
    reports = {(START, first), (START + timedelta(minutes=1), later)}
    assert same_flight(q, reports)
    for bad in (
        first._replace(gufi="other"),
        first._replace(address=""),
        first._replace(registration=""),
        first._replace(destination="C"),
        first._replace(callsign="OTHER"),
    ):
        assert not same_flight(q, {(START, bad), (START, later)})
    assert not same_flight(q, {(START, later), (START + timedelta(minutes=1), first)})
    assert not same_flight(q, reports | {(START, first._replace(callsign="FLY18"))})


def _revised_query(*, other_flight=False, certificate=True, new_time=START):
    route = "HAHBHCHDHEHFH"
    flights = list(_flights(True, route))
    earlier = START - timedelta(hours=4)
    previous = dict(
        flights[0],
        takeoff_airport_ident="A",
        landing_airport_ident="H",
        takeoff_time=earlier,
        landing_time=earlier + timedelta(hours=1),
    )
    if other_flight:
        previous["icao"] = "af1001"
    flights.append(previous)
    prior = pl.LazyFrame(list(_flights(False, route, offset=-12)))
    register = _register().with_columns(day=pl.lit(START.date() + timedelta(days=1)))
    if certificate:
        register = register.with_columns(
            certificate_issue_date=pl.lit(START.date() - timedelta(days=90))
        )
    stale = Update("g", "FLY17", "", "", "H", "A", earlier.isoformat(), "")
    later = stale._replace(departure=new_time.isoformat())
    return equipment_queries(
        Routes(pl.DataFrame(flights), set()),
        prior,
        [(START.date(), stale), (START.date(), later)],
        set(),
        register=register,
    )


def test_revised_time_needs_two_observed_legs_and_an_earlier_certificate():
    (q,) = _revised_query()
    assert q.revised and q.departure == START and not q.confirmed_arrival
    assert q.revised.previous == START - timedelta(hours=4)
    assert not _revised_query(other_flight=True)
    assert not _revised_query(certificate=False)
    assert not _revised_query(new_time=START + timedelta(minutes=5))


def test_superseded_time_needs_original_names_on_the_same_route_and_log():
    (q,) = _revised_query()
    first = Update("g", "N123", "", "", "H", "A", "", "")
    later = first._replace(callsign="FLY17", departure=START.isoformat())
    stale = later._replace(departure=q.revised.previous.isoformat())
    reports = {
        (START - timedelta(hours=1), first),
        (START - timedelta(minutes=30), first),
        (START, stale),
        (START, later),
        (START + timedelta(minutes=10), later),
    }
    assert same_flight(q, reports)
    for record in reports:
        assert not same_flight(q, reports - {record})
    for conflict in (
        first._replace(callsign="N124"),
        later._replace(registration="N124"),
        later._replace(address=CODE),
        later._replace(origin="X"),
        later._replace(departure=(START + timedelta(minutes=1)).isoformat()),
    ):
        assert not same_flight(q, reports | {(START, conflict)})
    assert not same_flight(q, reports | {(START - timedelta(minutes=5), stale)})


def test_endpoint_needs_two_actual_departures_and_a_consistent_approach():
    q = _amendment()._replace(confirmed_arrival=True)
    first = Update("g", "N123", "", "", "H", "A", START.isoformat(), "")
    service = first._replace(callsign="FLY17", arrival=q.end.isoformat())
    rows = {(START, first), (START, service)}
    points = [_point(n) for n in range(0, 80, 5)]
    f = pl.DataFrame(
        [
            {
                "icao": q.alias,
                "landing_time": q.end,
                "last_lat": _point(80).lat,
                "last_lon": -70.0,
                "last_baro_altitude_ft": 5800,
            }
        ]
    )
    # The last sample must be close as well as on the right heading.
    points.append(_point(79))
    assert _arrival(f, q, rows, points)
    assert not _arrival(f, q._replace(confirmed_arrival=False), rows, points)
    assert not _arrival(
        f, q, {(START, first._replace(departure="")), (START, service)}, points
    )
    assert not _arrival(f, q, rows, points[:-2])
    assert not _arrival(
        f, q, rows, points[:-1] + [_point(79)._replace(lat=_point(77).lat)]
    )
    assert not _arrival(f.drop("last_baro_altitude_ft"), q, rows, points)
    assert not _arrival(f.with_columns(last_baro_altitude_ft=12000), q, rows, points)


def test_track_needs_sustained_proximity_and_independent_timestamps():
    observed = [_point(n) for n in range(100)]
    reports = observed[5::10]
    assert matches_track(observed, reports)
    assert not matches_track(observed, reports[:5] * 10)
    assert not matches_track(observed, [p._replace(lat=p.lat + 1) for p in reports])
    assert not matches_track(observed, [p._replace(altitude=60000) for p in reports])
    assert not matches_track(observed[::8], reports)
    assert not matches_track(observed, observed[:20])
    # Conflicting coordinates at one instant are discarded. They can't
    # corroborate a flight or spoil the independent evidence elsewhere.
    bad = [p._replace(lat=42) for p in observed]
    assert matches_track(observed + bad[:2], reports)
    assert not matches_track(observed + bad, reports)


@pytest.mark.parametrize(
    "variant", ["match", "overlap", "other", "missing", "conflict"]
)
def test_second_flight_requires_a_separate_confirmed_surveillance_track(variant):
    query = Query(
        "af1000",
        "FLY17",
        "N123",
        frozenset({("first", START)}),
        START.date(),
        filed_as="N345",
        require_second_flight=True,
    )
    reports = [("first", "", _point(i)) for i in range(5, 100, 10)]
    if variant != "missing":
        offset = 0 if variant == "overlap" else 200
        reports.extend(
            ("second", "N999" if variant == "conflict" else "", _point(i + offset))
            for i in range(5, 100, 10)
        )
    if variant == "other":
        query = query._replace(departures=frozenset({("absent", START)}))

    class Pool:
        def map(self, _func, _items):
            return [reports]

    actual = _matches(Pool(), [], [_point(i) for i in range(300)], query)
    assert actual == ({"first"} if variant == "match" else set())


def _message(n, day, gufi, call="N123"):
    p = _point(n)
    t = datetime.fromtimestamp(p.time / 1000, UTC) + timedelta(days=day)
    return (
        f'<flight id="f"><gufi>{gufi}</gufi>'
        f'<flightIdentification aircraftIdentification="{call}"/>'
        f'<enRoute><position positionTime="{t.isoformat()}" reportSource="SURVEILLANCE">'
        f'<altitude uom="FEET">{p.altitude}</altitude>'
        f"<position><location><pos>{p.lat} {p.lon}</pos></location></position>"
        f"<targetPosition><pos>50 0</pos></targetPosition>"
        f"</position></enRoute></flight>"
    ).encode()


def test_read_only_the_observed_position_of_this_flight():
    message = _message(5, 0, "a") + _message(7, 0, "b", "N1234")
    assert list(_positions(message, "N123")) == [("a", "", _point(5))]
    assert not list(_positions(message.replace(b"FEET", b"METERS"), "N123"))
    assert not list(_positions(message.replace(b"SURVEILLANCE", b"ESTIMATED"), "N123"))


@pytest.mark.parametrize("variant", ["track", "other", "index", "missing", "damaged"])
def test_amended_track_checks_the_exact_gufi_and_audits_competing_names(
    tmp_path, variant
):
    q = _amendment()
    file = tmp_path / "messages-20260201-121000-1.log.gz"
    meta = (
        b'<departure departurePoint="H"><runwayPositionAndTime><runwayTime>'
        b'<actual time="2026-02-01T12:00:00Z"/></runwayTime></runwayPositionAndTime>'
        b'</departure><arrival arrivalPoint="A"/>'
    )
    messages = _message(1, 0, "not-g" if variant == "other" else "g").replace(
        b"<enRoute>", meta + b"<enRoute>"
    )
    messages += b"".join(_message(n, 0, "g", "FLY17") for n in range(5, 80, 5))
    file.write_bytes(gzip.compress(messages))
    files = [file]
    if variant == "damaged":
        bad = tmp_path / "messages-20260201-120500-1.log.gz"
        bad.write_bytes(b"unreadable")
        files.append(bad)
    if variant != "missing":
        folder = tmp_path / "year=2026/month=02/day=01/traces/00"
        folder.mkdir(parents=True)
        trace = [
            [i * 10, *_point(i)[1:], 180, 90, 0, 0, {"flight": "FLY17"}, "adsb_icao"]
            for i in range(81)
        ]
        data = {"icao": q.alias, "timestamp": EPOCH, "trace": trace}
        (folder / "trace_full_af1000.json").write_bytes(
            gzip.compress(json.dumps(data).encode())
        )
    f = pl.DataFrame(
        [{"icao": q.alias, "takeoff_time": q.start, "landing_time": q.end}]
    )
    day = q.start.date()
    index = {day: {"N123" if variant != "index" else "N124"}}
    result = verify(
        f, [q, q._replace(registration="N124")], {day: files}, tmp_path, 1, index
    )
    assert result == ([(day, q.alias, "N123", 1)] if variant == "track" else [])


@pytest.mark.parametrize("distinct", [True, False])
def test_a_different_flight_id_requires_two_days_and_two_flights(tmp_path, distinct):
    query = Query("af1000", "FLY17", "N123", frozenset(), date(2026, 3, 1))
    rows, logs = [], {}
    for day in range(2):
        d = START.date() + timedelta(days=day)
        gufi = str(day if distinct else 0)
        raw = b"".join(_message(i, day, gufi) for i in range(5, 100, 10))
        path = tmp_path / f"messages-{d:%Y%m%d}-121000-1.log.gz"
        path.write_bytes(gzip.compress(raw))
        logs[d] = [path]
        rows.append(
            {
                "icao": query.alias,
                "takeoff_time": datetime.combine(d, START.time()),
                "landing_time": datetime.combine(d, START.time()) + timedelta(hours=1),
            }
        )
        file = (
            tmp_path / f"year=2026/month=02/day={d:%d}/traces/00/trace_full_af1000.json"
        )
        file.parent.mkdir(parents=True)
        trace = [
            [i * 10, *_point(i)[1:], 180, 90, 0, 0, {"flight": "FLY17"}, "adsb_icao"]
            for i in range(100)
        ]
        data = {"icao": query.alias, "timestamp": EPOCH + day * 86400, "trace": trace}
        file.write_bytes(gzip.compress(json.dumps(data).encode()))
    v = verify(pl.DataFrame(rows), [query], logs, tmp_path, 1)
    expected = [(date(2026, 3, 1), "af1000", "N123", 2)] if distinct else []
    assert v == expected


def test_transposition_requires_an_intervening_history_and_absent_literal_address():
    route = "H" + "AHBHCHDHEHFHGHFHIHJH" * 2
    alias = list(_flights(True, route))
    prior = list(_flights(True, route, offset=-40))
    earlier = list(_flights(False, route, offset=-80))
    for f in earlier:
        f.update(icao=n_number_to_icao("N1234X"), callsign="N1234X")
    for f in prior:
        f.update(icao="af2000", callsign="FLY12")
    # First reported point is very close to the earlier aircraft's last
    # arrival but was assigned to a different field.
    prior[0]["takeoff_airport_ident"] = "Z"

    def proposed(aliases, ordinary):
        results = queries(
            Routes(pl.DataFrame(aliases), set()), pl.LazyFrame(ordinary), [], set()
        )
        return {q.reported for q in results if q.alias == "af1000"}

    assert not proposed(alias, earlier)
    assert proposed(alias + prior, earlier) == {"N2134X", "N1324X", "N1243X"}
    other = dict(earlier[0], icao=n_number_to_icao("N1243X"), callsign="N1243X")
    assert "N1243X" not in proposed(alias + prior, earlier + [other])


@pytest.mark.parametrize(
    "variant", ["same", "unindexed", "repeat", "short", "conflict", "competing"]
)
def test_transposed_track_must_be_long_unique_and_isolated(tmp_path, variant):
    d = START.date()
    query = Query("af1000", "FLY17", "N1234X", frozenset(), d, "N1243X")
    observed = {d: {"N1243X"}}
    if variant == "repeat":
        observed[d + timedelta(days=1)] = {"N1243X"}
    if variant == "unindexed":
        observed = {}
    n = 90 if variant == "short" else 150
    raw = b"".join(_message(i, 0, "a", query.reported) for i in range(0, n, 5))
    if variant == "conflict":
        raw += _message(5, 0, "b", query.reported)
    path = tmp_path / f"messages-{d:%Y%m%d}-121000-1.log.gz"
    path.write_bytes(gzip.compress(raw))
    records = pl.DataFrame(
        [
            {
                "icao": query.alias,
                "takeoff_time": START,
                "landing_time": START + timedelta(hours=1),
            }
        ]
    )
    directory = tmp_path / "year=2026/month=02/day=01/traces/00"
    directory.mkdir(parents=True)
    trace = [
        [i * 10, *_point(i)[1:], 180, 90, 0, 0, {"flight": "FLY17"}, "adsb_icao"]
        for i in range(151)
    ]
    data = {"icao": query.alias, "timestamp": EPOCH, "trace": trace}
    (directory / "trace_full_af1000.json").write_bytes(
        gzip.compress(json.dumps(data).encode())
    )
    requests = [query]
    if variant == "competing":
        requests.append(query._replace(registration="N2143X"))
    found = verify(records, requests, {d: [path]}, tmp_path, 1, observed)
    assert found == ([(d, "af1000", "N1234X", 1)] if variant == "same" else [])
