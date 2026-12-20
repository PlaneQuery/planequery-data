from datetime import UTC, datetime, timedelta

import polars as pl

from aircraft.registration import n_number_to_icao
from scripts.pia.registration_masks import (
    claims,
    population,
    select_blocks,
    transfer_blocks,
)


def history(name, calls, *, category="A1", interval=24):
    start = datetime(2024, 1, 1, tzinfo=UTC)
    times = [start + timedelta(hours=k * interval) for k in range(len(calls))]
    return pl.DataFrame(
        {
            "icao": [n_number_to_icao(name)] * len(times),
            "takeoff_time": times,
            "landing_time": [t + timedelta(hours=1) for t in times],
            "callsign": calls,
            "category": [category] * len(times),
        }
    )


def test_population_uses_all_repeated_users_including_those_with_conflicts():
    flights = pl.concat(
        [
            history("N11", ["n11", " N11 ", "N12345", "N123AB"]),
            history("N12", ["N11", "N11", "N12"]),
            history("N13", ["N14", "N14"]),
            history("N15", ["N15", "N15"], interval=1),
        ]
    )
    measured = population(claims(flights.lazy()))
    assert measured == {
        "with_registration": 4,
        "one_registration_repeated": {"addresses": 2, "different_address": 1},
        "no_other_repeated_user": {"addresses": 1, "different_address": 1},
    }
    assert (
        population(claims(history("N10", ["FFL78"]).lazy()))["with_registration"] == 0
    )


def test_conflict_masks_preserve_whole_days_and_never_require_a_correct_call():
    both = history("N10", ["N11", "N12"] * 6)
    once = history("N13", ["N13"] * 5 + ["N12"] + ["N13"] * 6)
    other = history("N14", ["N11", "N12"] * 6, category="B1")
    groups = pl.concat([both, once, other])
    full, limited = select_blocks(groups, 91)
    assert len(full) == 2
    assert full["length"].to_list() == [8, 8]
    assert full["broadcast_days"].to_list() == [8, 8]
    assert limited["icao"].to_list() == [n_number_to_icao("N10")]
    assert limited["broadcast_days"].item() == 3
    for left, right in zip(
        (full, limited), select_blocks(groups.reverse(), 91), strict=True
    ):
        assert left.equals(right)
    same_day = history("N10", ["N11", "N12"] * 6, interval=1)
    one, none = select_blocks(same_day, 91)
    assert one["broadcast_days"].item() == 1
    assert none.is_empty() and one.schema == none.schema


def test_transfer_control_uses_the_near_end_of_each_history():
    old = history("N11", [""] * 7)
    new = history("N22", [""] * 8).with_columns(
        pl.col("takeoff_time", "landing_time") + timedelta(days=7)
    )
    a, b = old["icao"][0], new["icao"][0]

    def select(earlier, excluded=()):
        flights = pl.concat([new, earlier]).lazy()
        return transfer_blocks(flights, {b: a}, set(excluded))

    before, after = select(old)
    assert before.rows() == [(a, 7, 3, "suffix", 4)]
    assert after.rows() == [(b, 8, 4, "prefix", 0)]
    for left, right in (
        select(old, [a]),
        select(old, [b]),
        select(old.head(5)),
        select(old.with_columns(category=pl.lit("A3"))),
        select(old.with_columns(pl.col("landing_time") + timedelta(days=1))),
    ):
        assert left.is_empty() and right.is_empty()
        assert left.schema == right.schema == before.schema
