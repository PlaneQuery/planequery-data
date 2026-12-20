import gzip
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.local import CATALOGUE
from pia.solver import IdentitySolver, Policy
from pia.study import study_files
from scripts.pia.scan_plans import _checkpoint
from scripts.pia.scan_types import (
    _SCHEMA,
    _candidates,
    _filed_types,
    _indexed_flights,
    _original_types,
    _scan_file,
    _updates,
)

DAY = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None)
CALL = "JTX43"
PIA = n_number_to_icao("N1")
REAL = n_number_to_icao("N2")
MODEL = "TST1"


def trip(day, stop, name=CALL, code=PIA):
    start = DAY + timedelta(days=day)

    def part(time, outbound):
        return Flight(
            code,
            time,
            time + timedelta(hours=1),
            "BASE" if outbound else stop,
            stop if outbound else "BASE",
            callsign=name,
            category="A2",
            pia=code == PIA,
            ladd=code != PIA,
            first_lat=0,
            first_lon=0 if outbound else 5,
            last_lat=0,
            last_lon=5 if outbound else 0,
        )

    return [part(start, True), part(start + timedelta(hours=2), False)]


def histories():
    a = [f for k in range(30) for f in trip(10 + 7 * k, f"AW{k}")]
    b = trip(0, "FIELD", "N2", REAL)
    return a, b


def register():
    return pl.DataFrame(
        {
            "icao": [REAL],
            "registration_number": ["N2"],
            "day": [DAY.date()],
            "certificate_issue_date": [DAY.date()],
            "aircraft_manufacturer": ["Test"],
            "aircraft_model": ["Test Model"],
            "serial_number": ["007"],
            "openairframes_id": ["example"],
        }
    )


def reports():
    a, b = histories()
    rows = [(f.icao, f.takeoff_time, f.callsign, MODEL, "flight") for f in b]
    rows += [
        (PIA, a[k].takeoff_time, CALL, MODEL, kind)
        for k, kind in [(0, "both"), (8, "partial"), (18, "precise")]
    ]
    return pl.DataFrame(rows, schema=_SCHEMA, orient="row")


def solve(observations, *, other=None, records=None):
    a, b = histories()
    solver = IdentitySolver(
        flights_to_flights_df(a),
        aircraft_types=observations,
        aircraft_register=records if records is not None else register(),
    )
    solver.add_batch(flights_to_flights_df(b))
    if other:
        solver.add_batch(flights_to_flights_df(other))
    return solver


def test_only_confirm_existing_unique_choice():
    unresolved = solve(None).resolve()
    assert unresolved.select("reason", "predicted_icao").rows() == [
        ("weak_evidence", REAL)
    ]
    solver = solve(reports())
    for policy in [
        Policy(),
        Policy(conservative=True, reject_registration_conflicts=True),
    ]:
        chosen = solver.resolve(policy)
        assert chosen.select("accepted", "reason", "predicted_icao").rows() == [
            (True, "filed_type_change", REAL)
        ]
        assert not solver.resolve(policy, forbidden_mapping={PIA: REAL})[
            "accepted"
        ].item()
    assert not solver.resolve(Policy(use_registered_histories=False))["accepted"].item()


def test_reject_inconsistent_or_insufficient_type_reports():
    data = reports()
    for rows in [
        data.slice(1),
        pl.concat([data.head(4), data.head(4)]),
        data.with_columns(source=pl.col("source").replace({"precise": "both"})),
        data.with_columns(source=pl.col("source").replace({"both": "partial"})),
        data.with_columns(aircraft_type=pl.lit("ZZZZ")),
        data.with_columns(aircraft_type=pl.lit("AIRCRAFT")),
        pl.concat([data, data.tail(1).with_columns(aircraft_type=pl.lit("TST2"))]),
        pl.concat([data, data.tail(1).with_columns(callsign=pl.lit("TEST1"))]),
        data.with_columns(takeoff_time=pl.col("takeoff_time") + timedelta(seconds=1)),
    ]:
        assert not solve(rows).resolve()["accepted"].item()
    records = pl.concat(
        [register(), register().with_columns(serial_number=pl.lit("008"))]
    )
    assert not solve(data, records=records).resolve()["accepted"].item()
    # A missing report for a competitor does not resolve the ambiguity.
    rival = trip(-2, "OTHER", "N3", n_number_to_icao("N3"))
    assert not solve(data, other=rival).resolve()["accepted"].item()


def test_type_support_requires_register_and_no_alias_competing_for_trip():
    a, b = histories()
    with pytest.raises(ValueError, match="aircraft register"):
        IdentitySolver(flights_to_flights_df(a), aircraft_types=reports())
    # A second service has the same transition to a short trip. Only
    # the first has a reported type, which cannot rule out the second.
    second = [replace(f, icao=n_number_to_icao("N3"), callsign="TKL93") for f in a]
    solver = IdentitySolver(
        flights_to_flights_df([*a, *second]),
        aircraft_types=reports(),
        aircraft_register=register(),
    )
    solver.add_batch(flights_to_flights_df(b))
    assert not solver.resolve()["accepted"].any()


def xml(f, model=MODEL):
    return f"""<flight>
      <gufi>id</gufi>
      <flightIdentification aircraftIdentification="{f.callsign}"/>
      <aircraftDescription><type><icaoModelIdentifier>{model}</icaoModelIdentifier>
      </type></aircraftDescription>
      <departure departurePoint="BASE"><runwayPositionAndTime><runwayTime>
        <actual time="{f.takeoff_time.isoformat()}Z"/>
      </runwayTime></runwayPositionAndTime></departure>
      <arrival arrivalPoint="AW0"><runwayPositionAndTime><runwayTime>
        <actual time="{f.landing_time.isoformat()}Z"/>
      </runwayTime></runwayPositionAndTime></arrival>
    </flight>""".encode()


def test_type_scan_matches_original_flights_and_route(tmp_path):
    a, b = histories()
    aliases = flights_to_flights_df(a)
    ordinary = flights_to_flights_df(b)
    selected, trips = _candidates(aliases, [ordinary])
    assert selected == {PIA} and set(trips) == {REAL}
    path = tmp_path / "year=2025/month=01/day=01/data.parquet"
    path.parent.mkdir(parents=True)
    ordinary.with_columns(aircraft_type=pl.lit(MODEL)).write_parquet(path)
    assert list(_original_types([path], trips)) == [
        (f.icao, f.takeoff_time, "N2", MODEL, "flight") for f in b
    ]
    block = xml(replace(a[0], callsign="ZZX45"), "TEST") + xml(a[0])
    calls = {CALL.encode()}
    output = list(_updates(block, calls))
    assert len(output) == 1 and output[0][1] == MODEL
    day = a[0].takeoff_time.date()
    rows = [(day, *entry) for entry in output]
    assert list(_filed_types(aliases, selected, rows)) == [
        (PIA, a[0].takeoff_time, CALL, MODEL, "precise")
    ]
    log = tmp_path / "messages.log.gz"
    log.write_bytes(gzip.compress(block))
    assert _scan_file((log, calls)) == set(output)
    log.write_bytes(b"")
    assert _scan_file((log, calls)) is None
    log.write_bytes(gzip.compress(block)[:-1])
    assert _scan_file((log, calls)) is None
    row, model = output[0]
    for changed in [
        row._replace(registration="N2"),
        row._replace(address=REAL),
        row._replace(origin="DIFF"),
        row._replace(arrival="", departure=DAY.isoformat()),
    ]:
        assert not list(_filed_types(aliases, selected, [(day, changed, model)]))
    mixed = [*rows, (day, row, "TST2")]
    assert {r[3] for r in _filed_types(aliases, selected, mixed)} == {MODEL, "TST2"}


def test_full_window_type_reports_cannot_leak_into_an_earlier_study(tmp_path):
    assert study_files(tmp_path).aircraft_types is None
    path = tmp_path / "tracked-signals/aircraft_types.parquet"
    path.parent.mkdir()
    reports().write_parquet(path)
    assert study_files(tmp_path).aircraft_types == path
    assert study_files(tmp_path, as_of=DAY.date()).aircraft_types is None
    assert study_files(tmp_path, since=DAY.date()).aircraft_types is None


def test_index_cannot_drop_amendments_or_hide_contradictions(tmp_path):
    a, _ = histories()
    aliases = flights_to_flights_df(a)
    f = a[0]
    day = f.takeoff_time.date()
    later = day + timedelta(days=1)
    calls = {CALL.encode()}
    row, model = next(_updates(xml(f), calls))
    changed = row._replace(registration="N2")
    excluded = {PIA} | set(pl.read_csv(CATALOGUE)["icao"])
    days = {day: calls, later: calls}
    pending = {}
    for when, message in [(day, row), (later, changed)]:
        log = tmp_path / f"{when}.log.gz"
        log.write_bytes(gzip.compress(xml(f)))
        pending[when] = [log]
        path = _checkpoint(tmp_path, when, [log], excluded, calls, index_calls=True)
        path.write_text(json.dumps([[], [message], []]))
    required = _indexed_flights(aliases, {PIA}, pending, days, tmp_path)
    assert required == {row.gufi: {(day, row), (later, changed)}}
    first = [(day, row, model)]
    assert list(_filed_types(aliases, {PIA}, first))
    assert not list(_filed_types(aliases, {PIA}, first, required=required))
    assert not list(_filed_types(aliases, {PIA}, first, required={}))
    both = [*first, (later, changed, model)]
    assert not list(_filed_types(aliases, {PIA}, both, required=required))
    # Any changed log or incomplete day forces a full scan.
    log.write_bytes(b"")
    assert _indexed_flights(aliases, {PIA}, pending, days, tmp_path) is None
