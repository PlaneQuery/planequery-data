import gzip
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.handoffs import _Point
from pia.overlaps import _gap, identity_matches
from pia.solver import IdentitySolver
from scripts.pia.evaluate_local import identity_report

PIA = n_number_to_icao("N1")
REAL = n_number_to_icao("N2")
DAY = 86400
START = datetime(1970, 1, 1, tzinfo=UTC).replace(tzinfo=None)


def test_identity_only_matches_keep_radio_evidence_out_of_timelines():
    rows = pl.DataFrame(
        {
            "pia_icao": ["a", "b", "c", "d", "e", "f", "g"],
            "predicted_icao": ["u", "v", None, None, "w", None, None],
            "reason": [
                "history",
                "registration",
                "no_candidate",
                "registration_overlap",
                "weak_evidence",
                "weak_evidence",
                "weak_evidence",
            ],
            "accepted": [True, True, False, False, False, False, False],
            "conservative": [True, False, False, False, False, False, False],
            "in_catalogue": [True, True, True, False, True, True, True],
        }
    ).with_columns(scope_start=pl.lit(None, pl.Date), scope_end=pl.lit(None, pl.Date))
    links = pl.DataFrame(
        {
            "pia_icao": ["c", "d", "e", "f", "g"],
            "registered_icao": ["w", "x", "y", "z", "t"],
            "reason": [
                "observed_handoffs",
                "dual_reports",
                "filed_transition",
                "dual_reports",
                "dual_reports",
            ],
            "overlaps": [1, 1, 2, 1, 2],
            "observed_changes": [3, 0, 0, 0, 0],
            "aligned_reports": [0, 101, 0, 99, 900],
            "aligned_days": [0, 2, 0, 2, 1],
        }
    )
    result = identity_matches(rows, links)
    assert result.select(
        "pia_icao", "predicted_icao", "reason", "timeline_compatible", "in_catalogue"
    ).rows() == [
        ("a", "u", "history", True, True),
        ("c", "w", "observed_handoffs", False, True),
        ("d", "x", "dual_reports", False, False),
    ]
    assert identity_matches(rows, None).equals(result.head(1))
    assert identity_matches(rows, links.head(0)).equals(result.head(1))
    assert "in_catalogue" not in identity_matches(rows.drop("in_catalogue"), links)
    assert rows["accepted"].sum() == 2
    for bad in (
        pl.concat([links, links.head(1)]),
        links.with_columns(registered_icao=pl.lit("a")),
        links.head(1).with_columns(pia_icao=pl.lit("b")),
        links.head(1).with_columns(pia_icao=pl.lit("missing")),
        links.head(1).with_columns(registered_icao=pl.lit(None)),
    ):
        with pytest.raises(ValueError, match="unique overlap"):
            identity_matches(rows, bad)
    with pytest.raises(ValueError, match="unscoped"):
        identity_matches(rows.with_columns(scope_end=pl.lit(START.date())), links)
    with pytest.raises(ValueError, match="unscoped"):
        identity_matches(rows.with_columns(accepted=pl.lit(False)), links)


def leg(code, start, end, origin, destination, name):
    return Flight(
        code,
        START + timedelta(seconds=start),
        START + timedelta(seconds=end),
        origin,
        destination,
        callsign=name,
        category="A1",
        first_lat=0,
        first_lon=0,
        last_lat=0,
        last_lon=2,
        pia=code == PIA,
    )


def save(root, day, code, name, times, source="adsb_icao", change=None):
    path = (
        root
        / f"year=1970/month=01/day={day + 1:02d}/traces/{code[-2:]}/trace_full_{code}.json"
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    points = []
    for t in times:
        meta = {"flight": name, "sda": 2, "nic_baro": 1, "nac_v": 2}
        lon = (t % 300) * 100 * (1852 / 3600) / 111200
        row = [t, 0, lon, 2000, 100, 90, 0, 0, meta, source]
        if change:
            change(row)
        points.append(row)
    trace = {"icao": code, "timestamp": day * DAY, "trace": points}
    path.write_bytes(gzip.compress(json.dumps(trace).encode()))
    return path


@pytest.mark.parametrize("registered", [True, False])
@pytest.mark.parametrize("coherent", [True, False])
def test_alternating_reports_support_an_identity_only(tmp_path, registered, coherent):
    name = "N2" if registered else "OPA42"
    a = [leg(PIA, 100, 1500, "A", "C", name)]
    b = [leg(REAL, 520, 675, "D", "B", "N2")]
    for k in range(1, 14):
        t = k * DAY
        a.append(leg(PIA, t + 4000, t + 7600, str(k), "H", name))
        if coherent:
            # Reverse the route and land at the next departure position.
            # Otherwise every short change implies 222 km in 400 seconds.
            a[-1] = replace(a[-1], first_lon=2, last_lon=0)
        b.append(leg(REAL, t, t + 3600, "H", str(k), "OPA42" if k < 3 else "N2"))
    save(tmp_path, 0, PIA, name, [*range(100, 180, 5), *range(1400, 1501, 5)])
    first = range(520, 676, 5)
    solver = IdentitySolver(flights_to_flights_df(a), handoff_traces=tmp_path)
    solver.add_batch(flights_to_flights_df(b))
    result = solver.resolve()
    assert not result["accepted"].item()
    assert solver.overlap_links(result).is_empty()
    save(tmp_path, 0, REAL, "N2", first)
    assert solver.overlap_links(result).rows() == [
        (PIA, REAL, "interleaved_tracks", 1, 0, 0, 0)
    ]
    assert solver.overlap_links(result, forbidden_mapping={PIA: REAL}).is_empty()
    decisions = solver.conservative_selection(result)
    assert identity_matches(decisions, solver.overlap_links(result)).is_empty()

    def independent(evidence, omit, *, minimum_days):
        assert omit == {0}
        assert evidence.pia_flights == evidence.real_flights == 13
        assert evidence.shared_callsigns == 0
        assert minimum_days == 10
        return 1.5

    signatures = SimpleNamespace(score_without_days=independent)
    solver.history_model = SimpleNamespace(signatures=signatures)
    links = solver.overlap_links(result)
    if coherent:
        assert links["reason"].to_list() == ["corroborated_tracks"]
        assert identity_matches(decisions, links)["timeline_compatible"].to_list() == [
            False
        ]
    else:
        assert identity_matches(decisions, links).is_empty()
    assert solver.overlap_links(result, forbidden_mapping={PIA: REAL}).is_empty()
    signatures.score_without_days = lambda *args, **kwargs: 0
    assert identity_matches(decisions, solver.overlap_links(result)).is_empty()
    solver.history_model = None
    # Even an exact stop cannot override a conflicting registration or
    # equipment, a missing endpoint, or a simultaneous position elsewhere.
    save(tmp_path, 0, REAL, "N3", first)
    assert solver.overlap_links(result).is_empty()
    save(tmp_path, 0, REAL, "N2", first, change=lambda x: x[8].update(sda=0))
    assert solver.overlap_links(result).is_empty()
    save(tmp_path, 0, REAL, "N2", first[1:])
    assert solver.overlap_links(result).is_empty()
    save(tmp_path, 0, REAL, "N2", [*first, 1400])
    assert solver.overlap_links(result).is_empty()
    if not registered:
        save(tmp_path, 0, REAL, "N2", first)
        rival = n_number_to_icao("N3")
        save(tmp_path, 0, rival, "N3", first)
        solver.add_batch(
            flights_to_flights_df(b).with_columns(
                icao=pl.lit(rival), callsign=pl.col("callsign").replace("N2", "N3")
            )
        )
        assert solver.overlap_links(solver.resolve()).is_empty()


def test_airborne_switch_checks_position_and_velocity():
    x = _Point(0, PIA, 0, 0, 5000, 180, 90, "")
    y = _Point(2000, REAL, 0, 185.2 / 111200, 5100, None, None, "")
    assert _gap(x, y) == "air"
    for changes in [
        {"lon": 0.4},
        {"time": 30000},
        {"track": 45, "speed": 180},
        {"altitude": 5300},
    ]:
        assert _gap(x, y._replace(**changes)) is None
    assert _gap(x._replace(track=None), y) is None


def crossover(day, name, scale_time=1):
    def high(code, start, end):
        start *= scale_time
        end *= scale_time
        base = leg(code, day * DAY + start, day * DAY + end, "A", "B", name)
        scale = 450 * 1.852 / 3600 / 111.2
        return replace(base, first_lon=start * scale, last_lon=end * scale)

    return high(PIA, 10, 140), high(REAL, 40, 100)


@pytest.mark.parametrize("service", [True, False])
def test_missing_dates_require_independent_support_and_compatible_legs(
    tmp_path, service
):
    name = "OPA42" if service else "N2"
    a, b = (list(seq) for seq in zip(*(crossover(d, name) for d in range(3))))
    for k in range(13):
        t = (k + 4) * DAY
        b.append(leg(REAL, t, t + 3600, "H", str(k), name))
        a.append(leg(PIA, t + 4000, t + 7600, str(k), "H", name))
    plans = pl.DataFrame({"pia_icao": [PIA], "registration": ["N2"]})

    def report():
        solver = IdentitySolver(
            flights_to_flights_df(a),
            registration_observations=plans,
            handoff_traces=tmp_path,
        )
        solver.add_batch(flights_to_flights_df(b))
        rows = solver.resolve()
        assert rows["reason"].item() == "registration_overlap"
        return solver.overlap_links(rows)

    def altitude(row):
        row[2:5] = [row[2] * 4.5, 40000, 450]

    def write(d):
        save(
            tmp_path,
            d,
            PIA,
            name,
            [*range(10, 40, 2), *range(102, 141, 2)],
            change=altitude,
        )
        return save(tmp_path, d, REAL, name, range(40, 101, 2), change=altitude)

    assert report().is_empty()
    write(0)
    if service:
        assert report().is_empty()
        write(1)
    method = "repeated_handoffs" if service else "registered_handoffs"
    assert report().select("reason", "overlaps", "observed_changes").rows() == [
        (method, 3, 4 if service else 2)
    ]
    before = b[2]
    b[2] = replace(before, first_lon=11)
    assert report().is_empty()
    b[2] = replace(before, callsign="OTHER")
    assert report().is_empty()
    b[2] = before
    write(2).write_bytes(b"broken")
    assert report().is_empty()


def test_filed_transition_requires_repeated_direct_filings_and_exclusive_flight_id(
    tmp_path,
):
    a, b = (list(seq) for seq in zip(*(crossover(d, "OPA42", 10) for d in (24, 26))))
    dates = [30 + k * 7 for k in range(10)]
    for k in range(23):
        t = k * DAY
        call = "N2" if k < 20 else "OPA42"
        b.append(replace(leg(REAL, t, t + 3600, "H", str(k % 10), call), ladd=True))
    for k, d in enumerate(dates):
        a.append(leg(PIA, d * DAY, d * DAY + 3600, "H", str(k), "OPA42"))
    plans = pl.DataFrame(
        {
            "pia_icao": [PIA] * 10,
            "registration": ["N2"] * 10,
            "day": [(START + timedelta(days=d)).date() for d in dates],
        }
    )

    def report(filed, score=None):
        solver = IdentitySolver(
            flights_to_flights_df(a),
            registration_observations=filed,
            handoff_traces=tmp_path,
        )
        solver.add_batch(flights_to_flights_df(b))
        rows = solver.resolve()
        assert rows["reason"].item() == "registration_overlap"
        decisions = solver.conservative_selection(rows)
        if score is not None:

            def independent(evidence, omit, *, minimum_days):
                assert omit == {24, 26}
                assert evidence.pia_flights == 10
                assert evidence.real_flights == 23
                assert evidence.shared_callsigns == 0
                assert minimum_days == 10
                return score

            solver.history_model = SimpleNamespace(
                signatures=SimpleNamespace(score_without_days=independent)
            )
        links = solver.overlap_links(rows)
        lookup = identity_matches(decisions, links)
        if lookup.height:
            assert lookup.select("reason", "timeline_compatible").rows() == [
                ("corroborated_filings", False)
            ]
            assert solver.overlap_links(rows, forbidden_mapping={PIA: REAL}).is_empty()
        return links

    assert report(plans)["reason"].to_list() == ["filed_transition"]
    assert report(plans, 1.9)["reason"].to_list() == ["filed_transition"]
    assert report(plans, 2)["reason"].to_list() == ["corroborated_filings"]
    # Two near-simultaneous departures pass the upper speed check. They
    # cannot be two segments of a single continuing flight.
    original = b[0]
    b[0] = replace(
        original,
        takeoff_time=original.takeoff_time - timedelta(seconds=100),
        first_lon=a[0].first_lon,
    )
    assert report(plans, 3)["reason"].to_list() == ["filed_transition"]
    b[0] = original
    assert report(plans.with_columns(via_route=pl.lit(True))).is_empty()
    assert report(pl.concat([plans.head(9), plans.head(9)])).is_empty()
    b.append(leg(n_number_to_icao("N3"), 0, 3600, "D", "E", "OPA42"))
    assert report(plans, 3).is_empty()


@pytest.mark.parametrize("hide", [True, False])
def test_dual_radio_requires_independent_dates_and_source_types(tmp_path, hide):
    call = "" if hide else "N1"
    a = [
        leg(PIA, 20, 260, "A", "B", call),
        leg(PIA, DAY + 20, DAY + 260, "B", "A", call),
        leg(PIA, 2 * DAY, 2 * DAY + 800, "C", "A", call),
    ]
    b = [
        leg(REAL, 0, 15, "B", "A", "N2"),
        leg(REAL, DAY + 31, DAY + 247, "B", "A", "N2"),
        leg(REAL, 2 * DAY + 1500, 2 * DAY + 2300, "A", "C", "N2"),
    ]
    for d in range(2):
        save(tmp_path, d, PIA, "N1", range(20, 261, 2))
    times = range(31, 248, 2)
    save(tmp_path, 1, REAL, "N2", times, "adsr_icao")
    solver = IdentitySolver(flights_to_flights_df(a), handoff_traces=tmp_path)
    solver.add_batch(flights_to_flights_df(b))
    result = solver.resolve()
    assert not result["accepted"].item()
    assert solver.overlap_links(result).is_empty()
    save(tmp_path, 0, REAL, "N2", times[:10], "adsr_icao")
    if hide:
        assert solver.overlap_links(result).is_empty()
        return
    assert solver.overlap_links(result).rows() == [
        (PIA, REAL, "dual_reports", 1, 0, len(times) + 10, 2)
    ]
    identities = solver.resolve_identities()
    assert identities.select(
        "pia_icao", "predicted_icao", "timeline_compatible"
    ).rows() == [(PIA, REAL, False)]
    assert solver.resolve_identities(forbidden_mapping={PIA: REAL}).is_empty()
    save(tmp_path, 1, REAL, "N2", times, "adsb_icao")
    assert solver.overlap_links(result).is_empty()
    for field, value in ((1, 0.01), (3, 2500), (9, "adsb_icao")):

        def disturb(row, field=field, value=value):
            if row[0] == 45:
                row[field] = value

        save(tmp_path, 1, REAL, "N2", times, "adsr_icao", disturb)
        assert solver.overlap_links(result).is_empty()


def test_coverage_by_scope_excludes_other_addresses_and_detects_double_counting():
    decisions = pl.DataFrame(
        {
            "pia_icao": list("abcde"),
            "accepted": [True, False, False, False, True],
            "in_catalogue": [True] * 4 + [False],
        }
    )
    extra = pl.DataFrame({"pia_icao": ["b", "f"]})
    report = identity_report(decisions, extra, pl.DataFrame({"pia_icao": ["c"]}))
    assert report["single_target_coverage"] == 0.5
    assert report["airframe_coverage"] == 0.75
    assert identity_report(decisions, None, None)["airframe_coverage"] == 0.25
    with pytest.raises(ValueError, match="more than one"):
        identity_report(decisions, extra, extra)
