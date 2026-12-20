import gzip
import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.equipment import Profile
from pia.handoffs import handoff_days, inspect_handoffs, observed_handoffs
from pia.history import History, Leg, histories, prepare_history
from pia.scoring import Decision
from pia.solver import IdentitySolver, Policy
from pia.track_conflicts import TrackConflicts

PIA = "a01002"
REAL = "a01004"


def flight_path(root, code, start, name, *, change=None):
    day = 1 + start // 86_400
    path = (
        root
        / f"year=1970/month=01/day={day:02d}/traces/{code[-2:]}/trace_full_{code}.json"
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    for i in range(31):
        second = start + 5 * i
        meta = {"nic_baro": 1, "sda": 2, "nac_v": 2, "flight": name}
        lon = second * 120 * (1852 / 3600) / 111200
        row = [second, 0, lon, 4000, 120, 90, None, 0, meta, "adsb_icao"]
        if change:
            change(row)
        rows.append(row)
    doc = {"icao": code, "timestamp": 0, "trace": rows}
    path.write_bytes(gzip.compress(json.dumps(doc).encode()))
    return path


def _legs(code, start, end):
    return flights_to_flights_df(
        [
            Flight(
                code,
                datetime.fromtimestamp(start, UTC).replace(tzinfo=None),
                datetime.fromtimestamp(end, UTC).replace(tzinfo=None),
                "A",
                "B",
                category="A2",
                pia=code == PIA,
            )
        ]
    )


@pytest.mark.parametrize(
    "trace",
    [
        "separate",
        "nearby",
        "relay",
        "one_error",
        "brief",
        "different_day",
        "corrupt",
        "wrong_address",
        "missing",
        "late",
    ],
)
def test_ground_reports_after_landing_can_disprove_a_disjoint_match(tmp_path, trace):
    real = n_number_to_icao("N2")
    # The extracted flight ends at 1000. Its surface track continues past
    # the next departure, far from the ordinary aircraft's direct reports.
    flight_path(tmp_path, PIA, 1000, "OPS12")

    def change(row):
        if trace == "relay":
            row[9] = "adsr_icao"
        if trace == "nearby" or trace == "one_error" and row[0] != 1051:
            return
        if trace == "brief" and row[0] >= 1046:
            return
        row[1] += 0.2

    start = 1300 if trace == "late" else 1016
    path = flight_path(tmp_path, real, start, "N2", change=change)
    if trace == "missing":
        path.unlink()
    elif trace == "corrupt":
        path.write_bytes(b"incomplete")
    elif trace in {"wrong_address", "different_day"}:
        doc = json.loads(gzip.decompress(path.read_bytes()))
        if trace == "wrong_address":
            doc["icao"] = PIA
        else:
            doc["timestamp"] = 86400
        path.write_bytes(gzip.compress(json.dumps(doc).encode()))
    solver = IdentitySolver(
        _legs(PIA, 100, 1000),
        registration_observations=pl.DataFrame(
            {"pia_icao": [PIA], "registration": ["N2"]}
        ),
        handoff_traces=tmp_path,
    )
    assert solver.resolve()["accepted"].item()
    solver.add_batch(_legs(real, start, 3500))
    results = solver.resolve()
    assert results["reason"].item() == (
        "conflicting_tracks" if trace == "separate" else "registration"
    )
    assert results["accepted"].item() == (trace != "separate")
    assert results.equals(solver.resolve())


def test_simultaneous_alias_tracks_withdraw_dependent_matches(tmp_path):
    def displaced(row):
        row[1] += 0.2

    flight_path(tmp_path, PIA, 1000, "OPS1")
    flight_path(tmp_path, REAL, 1016, "OPS2", change=displaced)
    frames = [_legs(PIA, 100, 1000), _legs(REAL, 1016, 3500)]
    aliases = {h.icao: h for h in histories(prepare_history(pl.concat(frames)))}
    checks = TrackConflicts(tmp_path, aliases)
    choices = {
        PIA: Decision("a11000", "known"),
        REAL: Decision("a11000", "history"),
        "next": Decision("a11000", "callsign_series", supporting_alias=REAL),
        "later": Decision("a11000", "continuation", supporting_alias="next"),
        "other": Decision("a11000", "registration"),
    }
    checks.screen(choices)
    assert choices[PIA].accepted
    assert choices["other"].accepted
    assert choices[REAL].reason == "conflicting_tracks"
    assert choices["next"].reason == choices["later"].reason == "conflicting_support"
    assert not any(choices[i].accepted for i in [REAL, "next", "later"])


@pytest.mark.parametrize(
    "problem",
    [
        "",
        "earlier_route",
        "only_later_route",
        "intervening",
        "same_day_return",
        "only_one_registration",
        "shared_number",
        "no_self_report",
        "relay",
        "different_taxi_start",
        "different_taxi_end",
        "common_point",
        "altitude",
        "missing",
    ],
)
def test_return_trip_requires_two_registered_aliases_and_surface_checks(
    tmp_path, problem
):
    origin, prior, ordinary = "a10001", "a10002", n_number_to_icao("N2")
    day = 86_400
    locations = {"H": 0, "A": 7, "B": 8, "C": 9, "D": 10}

    def leg(i, t, a, b, name):
        start = datetime.fromtimestamp(t, UTC).replace(tzinfo=None)
        return Flight(
            i,
            start,
            start + timedelta(hours=1),
            a,
            b,
            callsign=name,
            category="A2",
            pia=i != ordinary,
            ladd=i == ordinary,
            first_lat=0,
            last_lat=0,
            first_lon=locations[a],
            last_lon=locations[b],
        )

    def trips(i, start, stops, name):
        return [
            leg(i, (start + k) * day + 3600 + offset, a, b, name)
            for k, dest in enumerate(stops)
            for a, b, offset in (("H", dest, 0), (dest, "H", 7200))
        ]

    earlier = trips(origin, 2, "DCB" if problem == "earlier_route" else "ACB", "XYZ42")
    previous = trips(prior, 8, "CDB", "XYZ57")
    alias = [
        leg(PIA, 12 * day + 3600, "H", "A", "XYZ74"),
        leg(PIA, 14 * day + 3600, "A", "H", "XYZ74"),
    ]
    stops = "DBC" if problem == "only_later_route" else "ABC"
    real = trips(ordinary, -30, stops * 10, "N2")
    real.extend(
        [
            leg(ordinary, 16 * day + 3600, "H", "C", "N2"),
            leg(
                ordinary,
                16 * day + 10800 if problem == "same_day_return" else 18 * day + 3600,
                "C",
                "H",
                "N2",
            ),
        ]
    )
    if problem == "shared_number":
        real.append(leg(ordinary, 21 * day, "H", "C", "XYZ74"))
    if problem == "only_later_route":
        real.extend(trips(ordinary, 21, "A", "N2"))
    if problem == "intervening":
        real.extend(trips(ordinary, 11, "B", "N2"))
    for d, i, name, dep in [
        (10, prior, "XYZ57", True),
        (12, PIA, "XYZ74", True),
        (14, PIA, "XYZ74", False),
        (16, ordinary, "N2", True),
        (18, ordinary, "N2", False),
    ]:
        if d == 14 and problem == "missing":
            continue

        def change(row, d=d, dep=dep):
            row[2:5] = [0 if dep or problem == "common_point" else 0.0005, "ground", 4]
            if (
                d == 16
                and problem == "different_taxi_start"
                or d == 18
                and problem == "different_taxi_end"
            ):
                row[2] += 0.001
            if d == 18 and problem == "no_self_report":
                row[8]["flight"] = ""
            if d == 10 and problem == "relay":
                row[9] = "adsr_icao"

        flight_path(tmp_path, i, d * day + (3500 if dep else 7150), name, change=change)

    observations = pl.DataFrame(
        {"pia_icao": [origin, prior], "registration": ["N2", "N2"]}
    )
    altitudes = pl.DataFrame(
        {
            "icao": [prior, PIA, PIA, ordinary],
            "day": [10, 12, 14, 16],
            "offset_ft": [-12, -10, 60 if problem == "altitude" else 0, 1],
        }
    )
    solver = IdentitySolver(
        flights_to_flights_df(earlier + previous + alias),
        registration_observations=observations.tail(1)
        if problem == "only_one_registration"
        else observations,
        altitude_observations=altitudes,
        handoff_traces=tmp_path,
    )
    solver.add_batch(flights_to_flights_df(real))
    profiles = dict.fromkeys(
        [origin, prior, PIA, ordinary], Profile(1, 2, 2, True, True, 500, 41000)
    )
    policy = Policy(minimum_score=1000)
    case = pl.col("pia_icao") == PIA
    result = solver.resolve(policy, profiles).filter(case)
    if not problem:
        assert result.select("reason", "predicted_icao", "supporting_alias").row(0) == (
            "taxi_return",
            ordinary,
            prior,
        )
        result = solver.resolve(
            policy, profiles, forbidden_mapping={PIA: ordinary}
        ).filter(case)
    assert not result["accepted"].item()


def disjoint(root, gap=5, change=None):
    def leg(code, t, origin, destination):
        start = datetime(1970, 1, 1, tzinfo=UTC).replace(tzinfo=None) + timedelta(
            seconds=t
        )
        return Flight(
            code,
            start,
            start + timedelta(seconds=150),
            origin,
            destination,
            category="A1",
            pia=code == PIA,
        )

    start = 250 + gap
    flights = [
        leg(PIA, start, "B", "C"),
        leg(PIA, 86500, "C", "D"),
    ]
    flight_path(root, PIA, start, "", change=change)
    solver = IdentitySolver(flights_to_flights_df(flights), handoff_traces=root)

    def add(name):
        code = n_number_to_icao(name)
        flight_path(root, code, 100, name)
        solver.add_batch(
            flights_to_flights_df(
                [
                    leg(code, 100, "A", "B"),
                    leg(code, 87500, "D", "A"),
                    leg(code, 88000, "A", "B"),
                    leg(code, 89000, "B", "C"),
                    leg(code, 90000, "C", "D"),
                ]
            )
        )
        return code

    return solver, add


@pytest.mark.parametrize("gap", [5, 84])
def test_inflight_change_needs_a_unique_disjoint_ordinary_track(tmp_path, gap):
    solver, add = disjoint(tmp_path, gap)
    code = add("N2")
    policy = Policy(minimum_score=1000)
    result = solver.resolve(policy)
    assert result["reason"].item() == "airborne_change"
    assert result["predicted_icao"].item() == code
    blocked = {PIA: code}
    assert not solver.resolve(policy, forbidden_mapping=blocked)["accepted"].item()
    # Once a second viable track arrives the first one loses its uniqueness.
    add("N3")
    assert not solver.resolve(policy)["accepted"].item()
    assert not solver.resolve(policy, forbidden_mapping=blocked)["accepted"].item()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (0, 10),
        (1, 80),
        (2, 1),
        (3, 4100),
        (3, "ground"),
        (4, 125),
        (5, None),
        (5, 88),
        (8, {"nic_baro": 1, "sda": 1, "nac_v": 2}),
        (9, "adsr_icao"),
    ],
)
def test_inflight_change_rejects_inconsistent_reports(tmp_path, key, value):
    solver, add = disjoint(tmp_path, 80, lambda row: row.__setitem__(key, value))
    add("N2")
    assert not solver.resolve(Policy(minimum_score=1000))["accepted"].item()


def test_ground_endpoints_skip_ordinary_airborne_search(tmp_path, monkeypatch):
    from pia import handoffs

    solver, add = disjoint(tmp_path, change=lambda row: row.__setitem__(3, "ground"))
    add("N2")
    read = handoffs._boundary
    opened = []

    def check(root, day, code, **kwargs):
        opened.append(code)
        return read(root, day, code, **kwargs)

    monkeypatch.setattr(handoffs, "_boundary", check)
    assert not solver.resolve(Policy(minimum_score=1000))["accepted"].item()
    assert set(opened) == {PIA}


@pytest.mark.parametrize(
    "variant", ["confirmed", "other", "reuse", "relay", "equipment", "jump", "sparse"]
)
def test_fixed_call_must_change_to_own_registration_on_the_ordinary_trace(
    tmp_path, variant
):
    ordinary = n_number_to_icao("N2")
    call = "XYZ201"

    def leg(code, t, origin, destination, name):
        start = datetime.fromtimestamp(t, UTC).replace(tzinfo=None)
        return Flight(
            code,
            start,
            start + timedelta(seconds=150),
            origin,
            destination,
            callsign=name,
            category="A1",
            first_lat=0,
            first_lon=0,
            last_lat=0,
            last_lon=0,
        )

    alias = [
        leg(PIA, 86_500 + k * 86_400, a, b, call)
        for k, (a, b) in enumerate(zip("ABAC", "BACA"))
    ]
    flights = [leg(ordinary, 100, "A", "A", call)]
    flights += [
        leg(ordinary, 400_000 + k * 3600, a, b, "N2")
        for k, (a, b) in enumerate(zip("ABACABACABA", "BACABACABAC"))
    ]

    def change(row):
        if row[0] >= (245 if variant == "sparse" else 175):
            row[8]["flight"] = "N3" if variant == "other" else "N2"
        if row[0] == 175:
            if variant == "relay":
                row[9] = "adsr_icao"
            if variant == "jump":
                row[2] += 1

    def depart(row):
        if variant == "equipment":
            row[8]["sda"] = 1

    flight_path(tmp_path, ordinary, 100, call, change=change)
    flight_path(tmp_path, PIA, 86_500, call, change=depart)
    solver = IdentitySolver(flights_to_flights_df(alias), handoff_traces=tmp_path)
    solver.add_batch(flights_to_flights_df(flights))
    policy = Policy(minimum_score=1000)
    if variant == "reuse":
        assert solver.resolve(policy)["accepted"].item()
        # One conflicting broadcast in a later batch removes exclusivity.
        solver.add_batch(flights_to_flights_df([leg(REAL, 5000, "C", "A", call)]))
    result = solver.resolve(policy)
    if variant == "confirmed":
        assert result.select("reason", "predicted_icao").row(0) == (
            "callsign_change",
            ordinary,
        )
        result = solver.resolve(policy, forbidden_mapping={PIA: ordinary})
    assert not result["accepted"].item()


@pytest.mark.parametrize(
    "problem",
    ["", "missing", "other_call", "settings", "different_spot", "moving", "relay"],
)
def test_service_change_requires_repeated_parking_on_both_addresses(tmp_path, problem):
    ordinary = n_number_to_icao("N2")
    call = "ABC500"

    def leg(code, seconds, origin, dest, name):
        t = datetime.fromtimestamp(seconds, UTC).replace(tzinfo=None)
        return Flight(
            code,
            t,
            t + timedelta(seconds=150),
            origin,
            dest,
            category="A1",
            callsign=name,
            ladd=code == ordinary,
            first_lon=0,
            last_lon=0,
            first_lat=0,
            last_lat=0,
        )

    prior = [leg(ordinary, k * 1800, "C", "C", "N2") for k in range(24)]
    later = []
    for code, schedule, days, away in (
        (ordinary, prior, [1, 3, 5, 7, 10], "X"),
        (PIA, later, [13, 15, 17, 19, 25], "Y"),
    ):
        for day in days:
            start = day * 86_400 + 2000
            schedule.append(leg(code, start - 1800, "H", away, call))
            schedule.append(leg(code, start, away, "H", call))
            if day not in (days[0], days[-1]) or (day == 25 and problem == "missing"):
                continue

            def stop(row, start=start, day=day):
                row[2] = (row[0] - start - 150) * 0.0005
                if row[0] == start + 150:
                    row[2:5] = [0.0, "ground", 0]
                    if day == 25 and problem == "different_spot":
                        row[2] += 0.001
                    if day == 25 and problem == "moving":
                        row[4] = 8
                if day == 1:
                    if problem == "settings":
                        row[8]["sda"] = 1
                    if problem == "other_call":
                        row[8]["flight"] = "XYZ654"
                    if problem == "relay":
                        row[9] = "adsr_icao"

            flight_path(tmp_path, code, start, call, change=stop)
    solver = IdentitySolver(flights_to_flights_df(later), handoff_traces=tmp_path)
    solver.add_batch(flights_to_flights_df(prior))
    weak = solver.resolve(Policy(minimum_score=1000))
    assert not weak["accepted"].item()
    policy = Policy(minimum_score=weak["score"].item() + 1)
    result = solver.resolve(policy)
    if not problem:
        assert result.select("reason", "predicted_icao").row(0) == (
            "repeated_parking",
            ordinary,
        )
        result = solver.resolve(policy, forbidden_mapping={PIA: ordinary})
    assert not result["accepted"].item()

    # A second aircraft uses the number elsewhere. Retaining any credit
    # for it must now depend on the independent parking observations.
    other = leg(n_number_to_icao("N9"), 86_400, "Z", "Z", call)
    solver.add_batch(flights_to_flights_df([other]))
    assert len(solver.index.ordinary_by_callsign[call]) == 2
    candidate, _ = solver._parking[PIA][0]
    scored = solver._scoring_evidence(candidate, policy)
    assert bool(scored.shared_callsigns) == (not problem)
    assert not scored.recent_callsign
    if not problem:
        assert ordinary in solver.profile_candidates()
        assert not solver.resolve(policy, forbidden_mapping={PIA: ordinary})[
            "accepted"
        ].item()


@pytest.mark.parametrize(
    "variant",
    [
        "stop",
        "distant",
        "moving",
        "one_day",
        "first_gap",
        "settings",
        "unnamed",
        "radar",
        "forbidden",
    ],
)
def test_parked_change_requires_both_days_and_all_four_tracks(tmp_path, variant):
    real = n_number_to_icao("N2")

    def leg(code, stamp, origin, destination):
        start = datetime.fromtimestamp(stamp, UTC).replace(tzinfo=None)
        return Flight(
            code,
            start,
            start + timedelta(seconds=150),
            origin,
            destination,
            category="A2",
            pia=code == PIA,
            ladd=code == real,
            first_lon=0,
            first_lat=0,
            last_lon=0,
            last_lat=0,
        )

    alias = [leg(PIA, 1000, "B", "C"), leg(PIA, 87_000, "C", "D")]
    ordinary = [
        leg(real, 100, "A", "B"),
        leg(real, 89_000, "D", "A"),
        *(leg(real, 100_000 + 600 * i, "A", "B") for i in range(18)),
    ]
    solver = IdentitySolver(flights_to_flights_df(alias), handoff_traces=tmp_path)
    solver.add_batch(flights_to_flights_df(ordinary))

    def approach(row):
        row[2] = 0
        if variant == "first_gap" and row[0] < 1000:
            row[1] = 10
        if variant == "settings" and row[0] < 1000:
            row[8]["sda"] = 1

    def parked(row):
        row[1:5] = [0, 0, "ground", 0]

    def departure(row):
        parked(row)
        row[1] = 0.0002 if variant == "distant" else 0.00005
        if variant == "moving":
            row[4] = 3
        if variant == "radar" and row[0] == 89_000:
            row[9] = "tisb_icao"

    if variant != "one_day":
        flight_path(tmp_path, real, 100, "N2", change=approach)
    flight_path(tmp_path, PIA, 1000, "", change=approach)
    flight_path(tmp_path, PIA, 87_000, "", change=parked)
    flight_path(
        tmp_path, real, 89_000, "" if variant == "unnamed" else "N2", change=departure
    )
    result = solver.resolve(
        Policy(minimum_score=1000),
        forbidden_mapping={PIA: real} if variant == "forbidden" else None,
    )
    if variant == "stop":
        assert result["reason"].item() == "parked_change"
        assert result["predicted_icao"].item() == real
    else:
        assert not result["accepted"].item()


def make_leg(code, offset):
    return Leg(
        code,
        1000 * offset,
        1000 * (offset + 44),
        "TEST",
        "CASE",
        None,
        None,
        None,
        None,
        "FLX42",
        "A3",
        False,
    )


def write_track(root, leg, *, address=None, update=None, stale=False):
    code = leg.icao
    path = root / f"year=1970/month=01/day=01/traces/{code[-2:]}/trace_full_{code}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    points = []
    for i in range(12):
        second = leg.start // 1000 + i * 4
        row = [
            second,
            0,
            second * 450 * 1.852 / 3600 / 111.2,
            40000,
            450,
            90,
            None,
            None,
            None,
            "adsb_icao",
        ]
        if not i:
            row[8] = {"flight": leg.callsign}
            if stale:
                points.append([second - 60, *row[1:]])
                row[8] = None
        if update:
            update(row)
        points.append(row)
    doc = {"trace": points, "timestamp": 0, "icao": address or code}
    path.write_bytes(gzip.compress(json.dumps(doc).encode()))
    return path


def test_all_overlaps_must_be_covered(tmp_path):
    a, b = make_leg(PIA, 180), make_leg(REAL, 182)
    write_track(tmp_path, a)
    left, right = History([a]), History([b])
    assert inspect_handoffs(left, right, tmp_path) == (0, 0)
    write_track(tmp_path, b, address=PIA)
    assert inspect_handoffs(left, right, tmp_path) == (0, 0)
    write_track(tmp_path, b, stale=True)
    assert inspect_handoffs(left, right, tmp_path) == (0, 0)
    path = write_track(tmp_path, b)
    assert inspect_handoffs(left, right, tmp_path) == (1, 23)
    extra = History([a, make_leg(PIA, 300)])
    missing = History([b, make_leg(REAL, 302)])
    assert inspect_handoffs(extra, missing, tmp_path) == (0, 0)
    path.write_bytes(b"not gzip")
    assert inspect_handoffs(left, right, tmp_path) == (0, 0)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (1, 1.2),
        (3, 40500),
        (3, "ground"),
        (4, 444),
        (5, 86),
        (8, {"flight": "OTHER"}),
        (9, "adsr_icao"),
    ],
)
def test_different_trajectory_or_source(tmp_path, key, value):
    a, b = make_leg(PIA, 5), make_leg(REAL, 7)
    write_track(tmp_path, a)
    write_track(tmp_path, b, update=lambda row: row.__setitem__(key, value))
    assert inspect_handoffs(History([a]), History([b]), tmp_path)[1] == 0


def test_only_reports_unambiguous_unclaimed_registered_targets(tmp_path):
    a, b = make_leg(PIA, 50), make_leg(REAL, 52)
    write_track(tmp_path, a)
    write_track(tmp_path, b)
    result = pl.DataFrame(
        {
            "pia_icao": [PIA, "a10011"],
            "predicted_icao": [None, REAL],
            "accepted": [False, False],
            "reason": ["registration_overlap", "ambiguous"],
        }
    )

    def report(rows, targets):
        return observed_handoffs(
            rows, {PIA: History([a])}, {REAL: History([b])}, targets, tmp_path
        )

    assert report(result, {PIA: {REAL}}).rows() == [(PIA, REAL, 1, 23)]
    assert not result["accepted"].any()
    assert report(result, {PIA: {REAL, "a0ffff"}}).is_empty()
    assert report(result, {}).is_empty()
    occupied = result.with_columns(accepted=pl.col("predicted_icao").is_not_null())
    assert report(occupied, {PIA: {REAL}}).is_empty()


def test_dated_evidence_cannot_satisfy_an_unobserved_overlap(tmp_path):
    a, b = make_leg(PIA, 180), make_leg(REAL, 182)
    write_track(tmp_path, a)
    write_track(tmp_path, b)
    left = History([a, make_leg(PIA, 300)])
    right = History([b, make_leg(REAL, 305)])
    rows = pl.DataFrame(
        {
            "pia_icao": [PIA, "other"],
            "predicted_icao": [None, REAL],
            "accepted": [False, False],
            "reason": ["registration_overlap", "ambiguous"],
        }
    )
    args = (
        {PIA: left, "other": History([make_leg("other", 420)])},
        {REAL: right},
        {PIA: {REAL}},
        tmp_path,
    )
    assert observed_handoffs(rows, *args).is_empty()
    assert handoff_days(rows, *args).select(
        "pia_icao", "registered_icao", "observed_changes", "delayed_identifications"
    ).rows() == [(PIA, REAL, 23, 0)]
    occupied = rows.with_columns(accepted=pl.col("predicted_icao").is_not_null())
    assert handoff_days(occupied, *args).is_empty()


@pytest.mark.parametrize(
    "call, delay, observed_return, expected",
    [
        ("N2", 10, True, True),
        ("N2", 10, False, False),
        ("N2", 100, True, False),
        ("FLX42", 10, True, False),
        ("N3", 10, True, False),
    ],
)
def test_delayed_id_needs_the_actual_registration_and_a_return(
    tmp_path, call, delay, observed_return, expected
):
    target = n_number_to_icao("N2")
    a = make_leg(PIA, 2)._replace(callsign=call, end=152000)
    b = make_leg(target, 22)._replace(callsign=call, end=130000)

    def write(leg, times, identify):
        path = write_track(tmp_path, leg)
        data = json.loads(gzip.decompress(path.read_bytes()))
        points = []
        for second in times:
            point = data["trace"][1].copy()
            point[0] = second
            point[2] = second * 450 * 1.852 / 3600 / 111.2
            if second >= identify:
                point[8] = {"flight": call}
            points.append(point)
        data["trace"] = points
        path.write_bytes(gzip.compress(json.dumps(data).encode()))

    write(a, [*range(2, 22, 2), *range(132 if observed_return else 142, 153, 2)], 2)
    write(b, range(22, 131, 2), 22 + delay)
    rows = pl.DataFrame(
        {
            "pia_icao": [PIA],
            "predicted_icao": [None],
            "accepted": [False],
            "reason": ["registration_overlap"],
        }
    )
    days = handoff_days(
        rows,
        {PIA: History([a])},
        {target: History([b])},
        {PIA: {target}},
        tmp_path,
    )
    assert bool(len(days)) is expected
    if expected:
        assert days.select("observed_changes", "delayed_identifications").rows() == [
            (1, 1)
        ]
