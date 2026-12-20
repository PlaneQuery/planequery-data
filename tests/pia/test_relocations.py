import gzip
import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.handoffs import _path
from pia.history import History
from pia.relocations import _arrival, _new_base, _return_trip
from pia.solver import IdentitySolver, Policy

DAY = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None)
PIA = n_number_to_icao("N1")
REAL = n_number_to_icao("N2")
LONGITUDE = {"old": 0, "west": 4, "hub": 6, "new": 12, "stop": 13, "east": 16}


def leg(hour, start, end, tail=""):
    duration = abs(LONGITUDE[start] - LONGITUDE[end]) / 4
    return Flight(
        n_number_to_icao(tail) if tail else PIA,
        DAY + timedelta(hours=hour),
        DAY + timedelta(hours=hour + duration),
        start,
        end,
        callsign=tail or "JTX87",
        category="A2",
        pia=not tail,
        ladd=bool(tail),
        first_lat=0,
        first_lon=LONGITUDE[start],
        last_lat=0,
        last_lon=LONGITUDE[end],
    )


def flights(tail="N2"):
    a, b = [], []
    for n in range(12):
        t = n * 10 * 24
        a += [leg(t, "old", "west"), leg(t + 3, "west", "old")]
        u = t + 150 * 24
        other = "stop" if n % 3 == 0 else "east"
        b += [leg(u, other, "new", tail), leg(u + 3, "new", other, tail)]
    a += [leg(120 * 24, "old", "new"), leg(120 * 24 + 5, "new", "stop")]
    return a, b


def register(issue=155, delay=2):
    def day(offset):
        return DAY.date() + timedelta(days=offset)

    return pl.DataFrame(
        {
            "icao": [REAL] * 2,
            "registration_number": ["N2"] * 2,
            "day": [day(-10), day(issue + delay)],
            "certificate_issue_date": [day(-180), day(issue)],
            "aircraft_manufacturer": ["Test"] * 2,
            "aircraft_model": ["Model"] * 2,
            "serial_number": ["7"] * 2,
            "openairframes_id": ["one"] * 2,
        }
    )


def traces(root, parts, *, mismatch=None, relay=None):
    paths = {}
    for k, f in enumerate(parts):
        start = f.takeoff_time.replace(tzinfo=UTC).timestamp()
        end = f.landing_time.replace(tzinfo=UTC).timestamp()
        path = _path(root, int(start // 86400), f.icao)
        packet = paths.setdefault(path, {"icao": f.icao, "timestamp": 0, "trace": []})
        for n in range(31):
            t = start + (end - start) * n / 30
            lon = f.first_lon + (f.last_lon - f.first_lon) * n / 30
            meta = {"nic_baro": 1, "sda": 2, "nac_v": 2, "flight": f.callsign}
            if mismatch and k == 2:
                meta.update(mismatch)
            row = [t, 0, lon, 9000, 240, 90, None, 0, meta, "adsb_icao"]
            if relay and k == 1:
                relay(n, row)
            packet["trace"].append(row)
    for path, contents in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps(contents).encode()))


def solve(root, *, records=None, save=True, mismatch=None, competitor=False):
    a, b = flights()
    if save:
        traces(root, a[-2:] + b[:2], mismatch=mismatch)
    solver = IdentitySolver(
        flights_to_flights_df(a),
        aircraft_register=register() if records is None else records,
        handoff_traces=root,
    )
    solver.add_batch(flights_to_flights_df(b))
    if competitor:
        solver.add_batch(flights_to_flights_df(flights("N3")[1]))
    return solver


def test_confirm_a_move_only_with_a_unique_target_and_local_evidence(tmp_path):
    missing = solve(tmp_path, save=False)
    assert missing.resolve().select("reason", "predicted_icao").rows() == [
        ("weak_evidence", REAL)
    ]
    solver = solve(tmp_path)
    for policy in [
        Policy(),
        Policy(conservative=True, reject_registration_conflicts=True),
    ]:
        assert solver.resolve(policy).select(
            "reason", "predicted_icao", "accepted"
        ).rows() == [("relocation", REAL, True)]
        assert not solver.resolve(policy, forbidden_mapping={PIA: REAL})[
            "accepted"
        ].item()
    for policy in [Policy(profile_weight=0), Policy(use_registered_histories=False)]:
        assert not solver.resolve(policy)["accepted"].item()
    assert not solve(tmp_path, competitor=True).resolve()["accepted"].item()


def test_one_rival_flight_can_make_the_transition_ambiguous(tmp_path):
    solver = solve(tmp_path)
    other = flights("N3")[1]
    solver.add_batch(flights_to_flights_df(other[:1]))
    assert not solver.resolve()["accepted"].item()


@pytest.mark.parametrize("bad", [{"flight": "ABC90"}, {"nac_v": 1}, {"nic_baro": None}])
def test_check_the_actual_traces_and_flight_ids(tmp_path, bad):
    assert not solve(tmp_path, mismatch=bad).resolve()["accepted"].item()


def test_separate_emissions_outside_the_extracted_histories(tmp_path):
    solver = solve(tmp_path)
    # There is no ordinary flight for this day in the supplied table.
    traces(tmp_path, [leg(120 * 24, "east", "new", "N2")])
    assert not solver.resolve()["accepted"].item()


@pytest.mark.parametrize(
    "change", ["before", "after", "late", "reuse", "renumber", "no_prior"]
)
def test_certificate_must_support_the_same_aircraft(tmp_path, change):
    r = register()
    if change == "before":
        r = register(110)
    elif change == "after":
        r = register(190)
    elif change == "late":
        r = register(delay=30)
    elif change == "reuse":
        r = r.with_columns(pl.Series("serial_number", ["2", "7"]))
    elif change == "renumber":
        r = pl.concat(
            [
                r,
                r.head(1).with_columns(
                    icao=pl.lit(n_number_to_icao("N3")),
                    registration_number=pl.lit("N3"),
                ),
            ]
        )
    elif change == "no_prior":
        r = r.tail(1)
    assert not solve(tmp_path, records=r).resolve()["accepted"].item()


def test_distinct_bases_and_true_reverse_leg(tmp_path):
    solver = solve(tmp_path)
    a = solver.index.aliases[PIA]
    b, _ = solver._moves.options[PIA][0]
    assert _arrival(a) and _return_trip(a, b) and _new_base(a, b)
    old = a.flights[0].origin
    visited = a.flights[-1].origin
    assert not _arrival(
        History([a.flights[0]._replace(destination=visited), *a.flights[1:]])
    )
    assert not _return_trip(
        a, History([b.flights[0]._replace(destination=old), *b.flights[1:]])
    )
    assert not _new_base(
        a, History([*b.flights[:-1], b.flights[-1]._replace(destination=old)])
    )


def service_move(root, *, change=None, relay=None):
    a, b = [], []
    for n, other in enumerate(["new", "stop", "east", "west"] * 5):
        t = n * 6 * 24
        a += [leg(t, "old", other), leg(t + 6, other, "old")]
        u = t + 160 * 24
        b += [leg(u, "hub", other, "N2"), leg(u + 6, other, "hub", "N2")]
    a.append(leg(120 * 24, "old", "hub"))
    for n, f in enumerate(a):
        f.callsign = f"JTX{100 + n}"
    b[0].callsign = "JTX912"
    if change == "service":
        b[0].callsign = "ZZZ912"
    if change == "registration":
        b[10].callsign = "N3"
    if change == "public":
        b[0].ladd = False
    heights = pl.DataFrame(
        [
            {
                "icao": f.icao,
                "day": f.takeoff_time.date(),
                "offset_ft": (55 if change == "pressure" else -45) if f.pia else -50,
            }
            for f in a[::2] + b[::2]
        ]
    )
    last = a[-2:-1] if change == "trace" else a[-2:]
    traces(root, last + b[:2], relay=relay)
    solver = IdentitySolver(
        flights_to_flights_df(a),
        aircraft_register=register(issue=199 if change == "date" else 180),
        altitude_observations=None if change == "absent" else heights,
        handoff_traces=root,
    )
    solver.add_batch(flights_to_flights_df(b))
    if change == "competitor":
        rival = leg(190 * 24, "hub", "west", "N3")
        rival.callsign = "JTX913"
        solver.add_batch(flights_to_flights_df([rival]))
    return solver


def test_change_from_a_rotating_service_to_own_registration(tmp_path):
    solver = service_move(tmp_path)
    policy = Policy(conservative=True, reject_registration_conflicts=True)
    assert solver.resolve(policy).select(
        "reason", "predicted_icao", "accepted"
    ).rows() == [("service_transfer", REAL, True)]
    assert not solver.resolve(policy, forbidden_mapping={PIA: REAL})["accepted"].item()
    assert not solver.resolve(Policy(profile_weight=0))["accepted"].item()


@pytest.mark.parametrize(
    "change",
    [
        "date",
        "trace",
        "registration",
        "public",
        "pressure",
        "absent",
        "service",
        "competitor",
    ],
)
def test_incomplete_service_transfer_is_insufficient(tmp_path, change):
    solver = service_move(tmp_path, change=change)
    assert not solver.resolve(Policy(conservative=True))["accepted"].item()


@pytest.mark.parametrize(
    "change",
    [
        None,
        "wrong_id",
        "jump",
        "late",
        "interleaved",
        "short_direct",
        "too_many",
        "no_direct_id",
    ],
)
def test_final_approach_can_end_with_one_short_relay(tmp_path, change):
    def relay(n, row):
        # The position samples on this leg are three minutes apart.
        if n == 29:
            row[0] += 90
            row[2] += 0.1
        if (
            n == 30
            or (change == "too_many" and n >= 26)
            or (change == "interleaved" and n == 28)
        ):
            row[9] = "tisb_icao"
            row[8]["nac_v"] = 1
            if change == "wrong_id":
                row[8]["flight"] = "JTX812"
            if change == "jump":
                row[2] += 5
        elif change == "no_direct_id":
            del row[8]["flight"]
        if n == 29 and change == "late":
            row[0] -= 90
        if 0 < n <= 11 and change == "short_direct":
            row[0] -= 86400

    solver = service_move(tmp_path, relay=relay)
    assert solver.resolve(Policy(conservative=True))["accepted"].item() is (
        change is None
    )
