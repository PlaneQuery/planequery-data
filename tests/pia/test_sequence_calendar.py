"""A missing day in the whole feed can interrupt a sequence of changes."""

from datetime import UTC, date, datetime, timedelta
from itertools import pairwise

import polars as pl
import pytest

from pia.history import History, Leg
from pia.sequences import _interrupted, _one_period
from pia.solver import IdentitySolver

START = date(2025, 1, 1)
GAP = date(2025, 1, 22)


def flights(*, delay=5, broken=(5, 6, 7), detached=False):
    # Twelve tours, 24 changes between the ordinary and alias addresses.
    # Four tours have one alias each. The other eight spread three
    # intervening flights across aliases that reappear on later tours.
    rows = []
    for k in range(12):
        a, b, c, d = ["ABCDEFG"[(k + i) % 7] for i in range(4)]
        route = ["H", a, b, "H" if k < 4 else c, d, "H"]
        for j, (origin, destination) in enumerate(pairwise(route)):
            alias = 1 <= j <= 3
            number = k if k < 4 else (k + j) % 6
            if detached and k >= 6:
                number += 10
            # Separate the first arrival from the next flight by two
            # days so that exactly one whole UTC date is inside the gap.
            day = 4 * k + (2 if k == delay and j > 0 else 0)
            start = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=day, hours=2 * j)
            rows.append(
                {
                    "icao": f"b{number}" if alias else "a00001",
                    "category": "A3",
                    "ladd": not alias,
                    "pia": alias,
                    "takeoff_time": start,
                    "landing_time": start + timedelta(hours=1),
                    "takeoff_airport_ident": "X" if j == 1 and k in broken else origin,
                    "landing_airport_ident": destination,
                }
            )
    return pl.DataFrame(rows)


def solver(missing, **settings):
    data = flights(**settings)
    result = IdentitySolver(data.filter("pia"), missing_flight_days=missing)
    result.add_batch(data.filter(~pl.col("pia")))
    return result


def sequences(run):
    return run.resolve().filter(pl.col("reason") == "sequence", "accepted")


def test_only_a_confirmed_gap_can_restore_the_group():
    # Three missed connections in 24 fail the final 90% test.
    assert sequences(solver([])).is_empty()
    restored = sequences(solver([GAP, GAP]))
    assert len(restored) == 5
    assert set(restored["predicted_icao"]) == {"a00001"}
    # No credit for the delay when all the missing data is elsewhere.
    assert sequences(solver([GAP + timedelta(days=2)])).is_empty()


def test_departures_elsewhere_in_the_feed_revoke_the_exception():
    run = solver([GAP])
    assert len(sequences(run)) == 5
    other = (
        flights()
        .head(1)
        .with_columns(
            icao=pl.lit("a00002"),
            category=pl.lit("A1"),
            takeoff_time=pl.col("takeoff_time") + timedelta(days=21),
            landing_time=pl.col("landing_time") + timedelta(days=21),
        )
    )
    run.add_batch(other)
    assert sequences(run).is_empty()


def test_departures_on_either_address_supersede_a_missing_file():
    dates = {START + timedelta(days=d) for d in (20, 21, 22)}
    run = solver(dates)
    assert run._missing_days == {(GAP - date(1970, 1, 1)).days}
    assert len(dates) == 3


def test_gap_does_not_remove_other_misses_or_boost_detached_aliases():
    # The interrupted change actually matched. Both good and bad
    # changes across the date are ignored during the final retest.
    assert sequences(solver([GAP], broken=(6, 7, 8))).is_empty()
    assert sequences(solver([GAP], broken=(5, 6, 7, 8))).is_empty()
    assert sequences(solver([GAP], detached=True)).is_empty()


@pytest.mark.parametrize("bad", ["2025-01-22", datetime(2025, 1, 22, tzinfo=UTC), 0])
def test_gap_input_requires_dates(bad):
    with pytest.raises(TypeError, match="UTC dates"):
        solver([bad])


def leg(code, start, end):
    return Leg(code, start, end, "A", "B", None, None, None, None, "", "A3", False)


def test_only_whole_unobserved_days_count():
    day = 86_400_000
    a = leg("x", 0, day - 1)
    b = leg("y", 2 * day, 3 * day)
    assert _interrupted(a, b, (1,))
    assert not _interrupted(a, b, (0, 2))
    assert not _interrupted(a._replace(end=day), b, (1,))
    assert not _interrupted(a, b._replace(start=2 * day - 1), (1,))
    assert not _interrupted(a, b, ())


def test_alias_periods_must_be_connected_without_ordinary_flights():
    items = {
        "x": History([leg("x", 0, 2), leg("x", 12, 14)]),
        "y": History([leg("y", 4, 6)]),
        "z": History([leg("z", 14, 16)]),
    }
    assert _one_period(items)
    items["z"] = History([leg("z", 15, 16)])
    assert not _one_period(items)
