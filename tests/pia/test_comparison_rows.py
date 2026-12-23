from datetime import UTC, datetime, timedelta
from random import Random

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pia.history import HistoryIndex, compare, histories, prepare_history
from pia.solver import IdentitySolver


def flight(code, hour, *, category="A2", call="ABC195", duration=1, distance=1):
    start = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(hours=hour)
    return {
        "icao": code,
        "takeoff_time": start,
        "landing_time": start + timedelta(hours=duration),
        "takeoff_airport_ident": "A",
        "landing_airport_ident": f"B{distance}",
        "first_lat": 40.0,
        "first_lon": 0.0,
        "last_lat": 40.0,
        "last_lon": float(distance),
        "category": category,
        "callsign": call,
    }


def test_retain_whole_histories_and_count_competing_flights():
    index = HistoryIndex(pl.DataFrame([flight("pia", 0)]))
    rows = prepare_history(
        pl.DataFrame(
            [
                flight("simultaneous", 0.25),
                flight("different", 1, category="A1"),
                flight("adjacent", 1),
                flight("unknown", 2, category="A0"),
                flight("unknown", 4, category=""),
                flight("named", 0, category="A1"),
                flight("mixed", 1, category="A1"),
                flight("mixed", 2),
                flight("mixed", 3),
            ]
        )
    )
    pairs = index.pairs(rows)
    kept = index.comparison_rows(rows, pairs, {}, retain={"named"}, overlap_calls=set())
    assert_frame_equal(
        kept,
        rows.filter(pl.col("icao").is_in(["adjacent", "unknown", "named", "mixed"])),
    )
    assert index.ordinary_by_callsign["ABC195"] == set(rows["icao"])
    assert_frame_equal(
        index.comparison_rows(rows, pairs, {}, retain=set(), overlap_calls={"ABC195"}),
        rows,
    )


def test_only_a_wider_route_candidate_has_the_right_category():
    index = HistoryIndex(
        pl.DataFrame([flight("first", 0), flight("second", 2, category="A1", call="")])
    )
    rows = prepare_history(pl.DataFrame([flight("plane", 1, category="A1")]))
    pairs = index.pairs(rows)
    assert pairs["plane"] == {"first"}
    kept = index.comparison_rows(
        rows, pairs, {"plane": {"second"}}, retain=set(), overlap_calls=set()
    )
    assert_frame_equal(kept, rows)


def test_overlapping_registration_survives_the_fast_screen():
    solver = IdentitySolver(pl.DataFrame([flight("pia", 0, call="N1")]))
    solver.add_batch(pl.DataFrame([flight("a00001", 0, call="N1", category="A3")]))
    assert solver.overlapping_targets["pia"] == {"a00001"}
    assert "pia" in solver.blocked


def test_concurrent_user_of_a_renewed_number_survives_even_a_category_conflict():
    solver = IdentitySolver(pl.DataFrame([flight("pia", 2 * k) for k in range(20)]))
    solver.renewals = {"other": ()}
    solver.add_batch(pl.DataFrame([flight("different", 0, category="A3")]))
    assert solver.simultaneous_users["pia"] == {"different"}
    assert not solver.evidence["pia"]


def test_shared_service_with_overlapping_routes_is_kept(tmp_path):
    a = pl.DataFrame([flight("pia", k * 12, distance=k + 1) for k in range(10)])
    b = a.with_columns(pl.lit("other").alias("icao"))
    solver = IdentitySolver(a, handoff_traces=tmp_path)
    solver.add_batch(b)
    assert solver._overlap_candidates["pia"] == {"other"}
    assert not solver.evidence["pia"]


@pytest.mark.parametrize("category", ["A1", "A3", "", "A0"])
def test_screen_keeps_every_scorable_pair(category):
    rng = Random(3941)
    index = HistoryIndex(
        pl.DataFrame([flight("pia", t, category=category) for t in [0, 27, 48, 96]])
    )
    raw = []
    for number in range(250):
        for hour in sorted(rng.choices(range(150), k=rng.randint(1, 10))):
            row = flight(
                f"plane{number}",
                hour,
                category=rng.choice(["A1", "A2", "A3", "A0", ""]),
                duration=rng.choice([0, 1, 1, 3, 24]),
            )
            raw.append(row)
            if rng.random() < 0.1:
                raw.append(row)
    rows = prepare_history(pl.DataFrame(raw))
    pairs = index.pairs(rows)
    kept = index.comparison_rows(rows, pairs, {}, retain=set(), overlap_calls=set())
    possible = {
        h.icao for h in histories(rows) if compare(index.aliases["pia"], h) is not None
    }
    assert possible and possible <= set(kept["icao"])
    assert len(kept) < len(rows)
