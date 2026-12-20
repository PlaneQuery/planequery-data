import gzip
from datetime import date, datetime, timedelta

import polars as pl
import pytest

from pia.filed_routes import Routes, Update, updates
from pia.solver import IdentitySolver
from scripts.pia.scan_plans import scan, write_observations

FIRST = date(2026, 1, 1)
SECOND = FIRST + timedelta(days=1)


def flight(day, **changes):
    start = datetime.combine(day, datetime.min.time()) + timedelta(hours=13)
    return {
        "icao": "a22222",
        "callsign": "ABC42",
        "takeoff_airport_ident": "KAAA",
        "landing_airport_ident": "KBBB",
        "takeoff_time": start,
        "landing_time": start + timedelta(hours=2),
        **changes,
    }


def report(day):
    return Update(
        str(day),
        "ABC42",
        "N1",
        "",
        "KAAA",
        "KBBB",
        f"{day}T13:00:00Z",
        f"{day}T15:00:00Z",
    )


def xml(day):
    return f"""<flight xsi:type="nas">
     <aircraftDescription registration="N1"/>
     <flightIdentification aircraftIdentification="ABC42"/>
     <gufi>{day}</gufi>
     <departure departurePoint="KAAA"><runwayPositionAndTime>
       <runwayTime><actual time="{day}T13:00:00Z"/></runwayTime>
     </runwayPositionAndTime></departure>
     <arrival arrivalPoint="KBBB"><runwayPositionAndTime>
       <runwayTime><actual time="{day}T15:00:00Z"/></runwayTime>
     </runwayPositionAndTime></arrival>
    </flight>""".encode()


def test_identification_must_belong_to_same_xml_flight():
    first, second = xml(FIRST), xml(SECOND).replace(b"ABC42", b"AAA66")
    assert updates(first + second, {b"ABC42"}) == {report(FIRST)}
    assert not updates(first[:-10] + second, {b"ABC42"})
    assert not updates(first.replace(b"gufi", b"unrelated"), {b"ABC42"})
    assert not updates(first.replace(b"ABC42", b"ABC420"), {b"ABC42"})
    assert not updates(first.replace(b"actual", b"estimated"), {b"ABC42"}).pop().arrival


def test_filed_address_links_require_separate_flights_and_keep_conflicts():
    days = [FIRST + timedelta(days=i) for i in range(3)]
    routes = Routes(pl.DataFrame([flight(d) for d in days]), set())
    rows = [(d, report(d)._replace(address="a33333")) for d in days]
    assert routes.address_links(rows[:2] * 3).is_empty()
    assert not routes.registrations(rows)
    link = routes.address_links(rows + rows).row(0, named=True)
    assert link == {
        "day": days[-1],
        "pia_icao": "a22222",
        "filed_icao": "a33333",
        "registered_icao": "a00001",
        "departures": 3,
        "dates": 3,
        "precise": 3,
    }
    day, row = rows[0]
    assert routes.address_links(
        rows + [(day, row._replace(address="a44444"))]
    ).is_empty()
    for changes in ({"registration": "N2"}, {"arrival": ""}, {"destination": "KCCC"}):
        assert routes.address_links(
            [(day, row._replace(**changes)), *rows[1:]]
        ).is_empty()
    late = [(d, r._replace(arrival=f"{d}T15:03:00Z")) for d, r in rows]
    assert routes.address_links(late).is_empty()


def test_filed_address_can_be_an_old_alias_or_its_own_registration():
    days = [FIRST + timedelta(days=i) for i in range(3)]
    routes = Routes(pl.DataFrame([flight(d) for d in days]), {"a00001"})
    for reg in ("", "N1"):
        rows = [
            (d, report(d)._replace(address="a00001", registration=reg)) for d in days
        ]
        assert routes.address_links(rows)["registered_icao"].to_list() == [None]
    for address in ("a22222", "invalid"):
        rows = [(d, report(d)._replace(address=address)) for d in days]
        assert routes.address_links(rows).is_empty()
    # Only an actual prior PIA identifier may fill a missing address.
    missing = [(d, report(d)) for d in days]
    assert routes.address_links(missing)["filed_icao"].to_list() == ["a00001"]
    ordinary = Routes(routes.flights, set())
    assert ordinary.address_links(missing).is_empty()
    assert routes.address_links(
        [(d, row._replace(address="a33333")) for d, row in missing]
    )["registered_icao"].to_list() == ["a00001"]


def test_supplementary_identifier_index_does_not_supply_observations():
    reported = set()
    other = xml(SECOND).replace(b"ABC42", b"N123")
    assert updates(xml(FIRST) + other, {b"ABC42"}, reported) == {report(FIRST)}
    assert reported == {"N123"}


def test_merge_partial_updates_only_for_one_flight_and_require_two_days():
    routes = Routes(pl.DataFrame([flight(FIRST), flight(SECOND)]), set())
    a, b = report(FIRST), report(SECOND)
    assert routes.registrations([(FIRST, a), (SECOND, a)]) == []
    assert (
        routes.registrations(
            [
                (FIRST, a),
                (SECOND, b._replace(arrival="")),
                (SECOND, b._replace(gufi="other", registration="")),
            ]
        )
        == []
    )
    rows = [
        (FIRST, a),
        (SECOND, b._replace(arrival="")),
        (SECOND, b._replace(registration="")),
        (SECOND + timedelta(days=1), b._replace(arrival=f"{SECOND}T15:00:00.000Z")),
    ]
    assert routes.registrations(rows) == [
        (SECOND + timedelta(days=1), "a22222", "N1", 2)
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"origin": "KCCC"},
        {"destination": "KCCC"},
        {"callsign": "ABC43"},
        {"departure": f"{SECOND}T13:15:01Z"},
        {"arrival": f"{SECOND}T14:44:59Z"},
        {"departure": "n/a"},
        {"arrival": ""},
        {"registration": "N2"},
        {"address": "a22222"},
        {"address": "a00002"},
        {"registration": "invalid"},
    ],
)
def test_both_actual_endpoints_and_address_must_be_consistent(change):
    routes = Routes(pl.DataFrame([flight(FIRST), flight(SECOND)]), set())
    rows = [(FIRST, report(FIRST)), (SECOND, report(SECOND)._replace(**change))]
    assert routes.registrations(rows) == []


def test_exclude_other_aliases_ambiguous_flights_and_conflicting_updates():
    flights = [flight(FIRST), flight(SECOND)]
    rows = [(d, report(d)._replace(address="a00001")) for d in [FIRST, SECOND]]
    routes = Routes(pl.DataFrame(flights), set())
    assert len(routes.registrations(rows)) == 1
    assert not Routes(pl.DataFrame(flights), {"a00001"}).registrations(rows)
    ambiguous = Routes(pl.DataFrame(flights + [flight(SECOND, icao="a22223")]), set())
    assert not ambiguous.registrations(rows)
    assert not routes.registrations(
        rows + [(FIRST, report(FIRST)._replace(registration="N2"))]
    )
    assert not routes.registrations(
        rows + [(FIRST, report(FIRST)._replace(gufi="other", registration="N2"))]
    )


def _stable_flights():
    return [flight(FIRST + timedelta(days=10 * n)) for n in range(10)]


def _persistent(aliases, rows, *, ordinary=None, matched=None):
    if ordinary is None:
        ordinary = [flight(FIRST, icao="a55555", callsign="other")]
    return Routes(pl.DataFrame(aliases), set()).persistent_registrations(
        rows, pl.LazyFrame(ordinary), matched or set()
    )


def test_stable_call_can_confirm_partial_filing_only_on_another_flight():
    aliases = _stable_flights()
    last = FIRST + timedelta(days=90)
    one = (FIRST, report(FIRST))
    second = (last, report(last)._replace(arrival=""))
    revised = (last, second[1]._replace(destination="KCCC"))
    rows = [one, second, revised]
    assert _persistent(aliases, rows * 2) == [(last, "a22222", "N1", 2)]
    assert not _persistent(aliases, [one, revised])
    assert not _persistent(aliases, [one, (FIRST, one[1]._replace(gufi="repeat"))])
    assert not _persistent(aliases[:-1], rows)
    assert not _persistent(aliases, rows, matched={"a22222"})
    # A later competing claim, even without actual times, vetoes this rule.
    contrary = report(SECOND)._replace(registration="N2", arrival="", departure="")
    assert not _persistent(aliases, [*rows, (SECOND, contrary)])
    assert not _persistent(
        aliases, [*rows, (SECOND, contrary._replace(address="a00001"))]
    )
    assert not _persistent(
        aliases, [*rows, (last, second[1]._replace(callsign="NEW45"))]
    )


def test_amended_destination_needs_a_separately_filed_stop():
    aliases = _stable_flights() + [
        flight(SECOND, takeoff_airport_ident="KBBB", landing_airport_ident="KDDD")
    ]
    arrival = report(FIRST)._replace(address="a00001", departure="", arrival="")
    departure = report(SECOND)._replace(
        address="a00001", origin="KBBB", destination="KCCC", arrival=""
    )

    def attempt(one=arrival, two=departure):
        return _persistent(aliases, [(FIRST, one), (SECOND, two)])

    assert attempt() == [(FIRST + timedelta(days=90), "a22222", "N1", 2)]
    assert not attempt(one=arrival._replace(address=""))
    assert not attempt(one=arrival._replace(destination="KFFF"))
    assert not attempt(one=arrival._replace(arrival=f"{FIRST}T12:00:00Z"))
    assert not attempt(two=departure._replace(gufi=arrival.gufi))
    assert not attempt(two=departure._replace(departure=f"{SECOND}T13:01:01Z"))
    assert not attempt(two=departure._replace(registration="N2"))
    assert not attempt(two=departure._replace(address="a00002"))


@pytest.mark.parametrize(
    "case", ["shared", "changed", "ordinary", "active", "ambiguous"]
)
def test_persistent_filing_requires_an_exclusive_call_and_absent_history(case):
    aliases = _stable_flights()
    last = FIRST + timedelta(days=90)
    rows = [(FIRST, report(FIRST)), (last, report(last)._replace(arrival=""))]
    ordinary = None
    if case == "shared":
        aliases.append(flight(SECOND, icao="a33333"))
    elif case == "changed":
        aliases.append(flight(SECOND, callsign="NEW45"))
    elif case == "ordinary":
        ordinary = [flight(SECOND, icao="a33333", callsign=" abc42 ")]
    elif case == "active":
        ordinary = [flight(SECOND, icao="a00001", callsign="N1")]
    else:
        # Even the better of two plausible departures cannot win.
        aliases.append(
            flight(
                last, takeoff_time=aliases[-1]["takeoff_time"] + timedelta(minutes=10)
            )
        )
    assert not _persistent(aliases, rows, ordinary=ordinary)


def test_connected_partial_flights_must_agree_on_both_airport_pairs():
    aliases = _stable_flights()
    after = aliases[0]["landing_time"] + timedelta(hours=1)
    aliases.append(
        flight(
            FIRST,
            takeoff_airport_ident="KBBB",
            landing_airport_ident="KCCC",
            takeoff_time=after,
            landing_time=after + timedelta(hours=1),
        )
    )
    one = report(FIRST)._replace(arrival="")
    onward = one._replace(
        gufi="next", origin="KBBB", destination="KCCC", departure=f"{FIRST}T16:05:00Z"
    )

    def run(other):
        return _persistent(aliases, [(FIRST, one), (FIRST, other)])

    assert run(onward) == [(FIRST + timedelta(days=90), "a22222", "N1", 2)]
    assert not run(onward._replace(origin="KXXX"))
    assert not run(onward._replace(gufi=one.gufi))
    assert not run(onward._replace(departure=f"{FIRST}T16:07:00Z"))
    assert not run(onward._replace(address="a99999"))


def _alternating_histories(span=28):
    last = FIRST + timedelta(days=span)
    alias = [
        flight(FIRST),
        flight(last, takeoff_airport_ident="KBBB", landing_airport_ident="KCCC"),
    ]
    ordinary = [
        flight(
            FIRST - timedelta(days=1),
            icao="a00001",
            takeoff_airport_ident="KBBB",
            landing_airport_ident="KAAA",
            callsign="",
        ),
        flight(
            last + timedelta(days=1),
            icao="a00001",
            takeoff_airport_ident="KCCC",
            callsign="",
        ),
    ]
    return alias, ordinary


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"arrival": "", "departure": f"{FIRST}T13:02:00Z"},
        {"departure": "", "arrival": f"{FIRST}T14:58:00Z"},
    ],
)
def test_sparse_match_requires_independent_histories_and_uses_latest_date(fields):
    alias, ordinary = _alternating_histories()
    routes = Routes(pl.DataFrame(alias), set())
    plans = [(FIRST, report(FIRST)._replace(**fields))]
    targets = pl.DataFrame(ordinary).lazy()
    assert not routes.registrations(plans)
    assert routes.corroborated_registrations(plans, targets, set()) == [
        (ordinary[-1]["landing_time"].date(), "a22222", "N1", 1)
    ]
    assert not routes.corroborated_registrations(plans, targets, {"a22222"})
    assert not routes.corroborated_registrations(plans, targets.limit(0), set())
    conflict = report(FIRST)._replace(gufi="other", registration="N2")
    assert not routes.corroborated_registrations(
        [*plans, (FIRST, conflict)], targets, set()
    )


@pytest.mark.parametrize(
    "change",
    [
        {"arrival": "", "departure": f"{FIRST}T13:02:01Z"},
        {"departure": "", "arrival": f"{FIRST}T14:57:59Z"},
        {"arrival": "", "departure": ""},
        {"arrival": "corrupt"},
        {"origin": "KZZZ"},
        {"address": "a00002"},
    ],
)
def test_partial_runway_observations_cannot_override_conflicts(change):
    alias, ordinary = _alternating_histories()
    routes = Routes(pl.DataFrame(alias), set())
    plans = [(FIRST, report(FIRST)._replace(**change))]
    assert not routes.corroborated_registrations(
        plans, pl.DataFrame(ordinary).lazy(), set()
    )


def test_one_boundary_needs_precise_address_and_sustained_route_agreement():
    # A sustained schedule changes address once. The new address is
    # broadcasting a flight number, with one precise departure on file.
    def sector(k, code):
        start = FIRST + timedelta(days=3 * k)
        return flight(
            start,
            icao=code,
            callsign="ABC42" if k >= 0 else "",
            takeoff_airport_ident=("KAAA", "KBBB", "KCCC")[k % 3],
            landing_airport_ident=("KAAA", "KBBB", "KCCC")[(k + 1) % 3],
        )

    alias = pl.DataFrame([sector(k, "a22222") for k in range(12)])
    ordinary = pl.DataFrame([sector(k, "a00001") for k in range(-12, 0)]).lazy()
    routes = Routes(alias, set())
    plan = report(FIRST)._replace(address="a00001", arrival="")

    def run(*plans):
        return routes.corroborated_registrations(
            [(FIRST, row) for row in plans], ordinary, set()
        )

    assert run(plan) == [(FIRST + timedelta(days=33), "a22222", "N1", 1)]
    assert not run(plan._replace(address=""))
    assert not run(plan._replace(address="a00002"))
    assert not run(plan._replace(departure=f"{FIRST}T13:02:01Z"))
    # Two GUFIs reporting the same takeoff do not corroborate each other.
    duplicate = report(FIRST)._replace(gufi="second")
    assert not run(report(FIRST), duplicate)
    assert not run(plan, duplicate._replace(registration="N2"))


@pytest.mark.parametrize(
    "failure",
    ["brief", "one_switch", "overlap", "wrong_airport", "one_route", "ambiguous"],
)
def test_sparse_route_match_rejects_unconfirmed_histories(failure):
    alias, ordinary = _alternating_histories(3 if failure == "brief" else 28)
    if failure == "one_switch":
        ordinary.pop()
    if failure == "overlap":
        ordinary.append(flight(FIRST, icao="a00001"))
    if failure == "wrong_airport":
        ordinary[-1]["takeoff_airport_ident"] = "KZZZ"
    if failure == "one_route":
        ordinary[-1]["landing_airport_ident"] = "KDDD"
    if failure == "ambiguous":
        # The other departure misses the two-minute window but falls within
        # the 15-minute uniqueness check.
        alias.append(
            flight(
                FIRST,
                icao="a22223",
                takeoff_time=alias[0]["takeoff_time"] + timedelta(minutes=5),
            )
        )
    routes = Routes(pl.DataFrame(alias), set())
    plans = [(FIRST, report(FIRST)._replace(arrival=""))]
    assert not routes.corroborated_registrations(
        plans, pl.DataFrame(ordinary).lazy(), set()
    )


def test_single_day_scan_separates_corroboration_and_bounds_both_histories(tmp_path):
    alias, ordinary = _alternating_histories()
    prepared = tmp_path / "prepared"
    parts = prepared / "parts"
    parts.mkdir(parents=True)
    (prepared / "manifest.json").write_text('{"partitions": ["part=0.parquet"]}')
    pl.DataFrame(ordinary).write_parquet(parts / "part=0.parquet")
    pl.DataFrame(alias).write_parquet(prepared / "pia.parquet")
    folder = tmp_path / "year=2026/month=01/day=01"
    folder.mkdir(parents=True)
    (folder / "messages-1.log.gz").write_bytes(gzip.compress(xml(FIRST)))
    for cutoff, expected in [(alias[-1]["landing_time"].date(), 0), (None, 1)]:
        out = tmp_path / str(cutoff)
        scan(tmp_path, out, set(), 1, as_of=cutoff, prepared=prepared)
        assert pl.read_parquet(out / "registrations.parquet").is_empty()
        assert pl.read_parquet(out / "route_registrations.parquet").is_empty()
        extra = pl.read_parquet(out / "corroborated_registrations.parquet")
        combined = pl.read_parquet(out / "combined_registrations.parquet")
        assert len(combined) == len(extra) == expected
        assert combined["via_route"].all()
        assert combined.drop("via_route").equals(extra)


def test_same_day_direct_and_indirect_reports_have_stable_provenance(tmp_path):
    key = (FIRST, "a22222", "N1")
    write_observations(
        tmp_path,
        tmp_path,
        {FIRST: [tmp_path / "local.log.gz"]},
        [(*key, 100)],
        [],
        [(*key, 3)],
        readable_days=1,
    )
    combined = pl.read_parquet(tmp_path / "combined_registrations.parquet")
    assert combined.select("observations", "via_route").rows() == [
        (100, False),
        (3, True),
    ]


def test_optional_route_scan_round_trip_with_direct_and_split_records(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    frame = pl.DataFrame([flight(FIRST), flight(SECOND)])
    frame.write_parquet(prepared / "pia.parquet")
    for day in [FIRST, SECOND]:
        folder = tmp_path / f"year=2026/month=01/day={day.day:02d}"
        folder.mkdir(parents=True)
        direct = b'<aircraftDescription registration="N1A" aircraftAddress="a22223"/>'
        contents = direct + b" " * ((4 << 20) - len(direct) - 125) + xml(day)
        (folder / "messages-1.log.gz").write_bytes(gzip.compress(contents))
    out = tmp_path / "signals"
    aliases = {"a22222", "a22223"}
    for _ in range(2):
        scan(tmp_path, out, aliases, 1, prepared=prepared, resume=True)
        assert pl.read_parquet(out / "route_registrations.parquet").rows() == [
            (SECOND, "a22222", "N1", 2)
        ]
        direct = pl.read_parquet(out / "registrations.parquet")
        assert direct.height == 2
        combined = pl.read_parquet(out / "combined_registrations.parquet")
        solver = IdentitySolver(frame, registration_observations=combined)
        assert solver.resolve().select(
            "predicted_icao", "registration_source"
        ).rows() == [("a00001", "matched_plan"), ("a00002", "flight_plan")]
    # Changing one of the observed callsigns invalidates the affected checkpoints.
    frame.with_columns(pl.lit("ABC99").alias("callsign")).write_parquet(
        prepared / "pia.parquet"
    )
    scan(tmp_path, out, aliases, 1, prepared=prepared, resume=True)
    assert pl.read_parquet(out / "route_registrations.parquet").is_empty()


def test_bounded_plan_scan_rebuilds_agreement_from_past_updates(tmp_path, capsys):
    # A later conflicting registration invalidates the full-window match,
    # but cannot disprove what could have been inferred on the second day.
    dates = [FIRST, SECOND, SECOND + timedelta(days=1)]
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    pl.DataFrame([flight(day) for day in dates]).write_parquet(prepared / "pia.parquet")
    for day in dates:
        folder = tmp_path / f"year=2026/month=01/day={day.day:02d}"
        folder.mkdir(parents=True)
        payload = xml(day)
        if day == dates[-1]:
            payload = payload.replace(b'registration="N1"', b'registration="N2"')
        if day == FIRST:
            payload += (
                b'<aircraftDescription registration="N1" aircraftAddress="a22222"/>'
            )
        (folder / "messages-1.log.gz").write_bytes(gzip.compress(payload))
    out = tmp_path / "full"
    aliases = set()
    scan(tmp_path, out, aliases, 1, resume=True, prepared=prepared)
    # An alias in the prepared histories is eligible even outside the catalogue.
    assert not aliases
    assert pl.read_parquet(out / "registrations.parquet").rows() == [
        (FIRST, "a22222", "N1", 1)
    ]
    assert pl.read_parquet(out / "route_registrations.parquet").is_empty()
    capsys.readouterr()
    early = tmp_path / "earlier"
    scan(
        tmp_path,
        early,
        aliases,
        1,
        resume=True,
        prepared=prepared,
        as_of=SECOND,
        checkpoint_dir=out / "plan-days",
    )
    assert capsys.readouterr().out.count("reused") == 2
    assert pl.read_parquet(early / "route_registrations.parquet").rows() == [
        (SECOND, "a22222", "N1", 2)
    ]
    with pytest.raises(ValueError, match="cutoff"):
        scan(tmp_path, early, aliases, 1, as_of=FIRST - timedelta(days=1))


def test_zero_byte_log_is_not_a_readable_day_or_reusable_checkpoint(tmp_path, capsys):
    import json

    raw = tmp_path / "raw"
    out = tmp_path / "output"
    empty = raw / "year=2026/month=01/day=01/messages-1.log.gz"
    good = raw / "year=2026/month=01/day=02/messages-1.log.gz"
    empty.parent.mkdir(parents=True)
    empty.touch()
    with pytest.raises(ValueError, match="No readable"):
        scan(raw, out, {"a22222"}, 1, resume=True)
    good.parent.mkdir(parents=True)
    good.write_bytes(
        gzip.compress(
            b'<aircraftDescription aircraftAddress="A22222" registration="N1"/>'
        )
    )
    scan(raw, out, {"a22222"}, 1, resume=True)
    counts = json.loads((out / "plans.json").read_text())
    assert counts["files"] == 2
    assert len(counts["days"]) == 2
    assert counts["readable_files"] == counts["readable_days"] == 1
    assert len(counts["unreadable"]) == 1
    assert "empty file" in counts["unreadable"][0]
    capsys.readouterr()
    scan(raw, out, {"a22222"}, 1, resume=True)
    msg = capsys.readouterr().out
    assert "2026-01-01 reused" not in msg
    assert "2026-01-02 reused" in msg
