"""Public helpers for in-memory inputs and existing local flight caches."""

from collections.abc import Iterable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from flights.flight_type import (
    Flight,
    flights_df_to_flights,
    with_flight_schema_columns,
)
from pia.history import canonical_flights
from pia.local import (
    batches,
    default_flight_root,
    flight_paths,
    missing_flight_days,
    prepare,
)
from pia.solver import IdentitySolver, Policy


def keep_start_window_with_prior_anchor(
    df_flights: pl.DataFrame, start_date: date
) -> pl.DataFrame:
    start_datetime = datetime.combine(start_date, time.min)
    flight_key = ["icao", "takeoff_time"]

    flights_in_window = df_flights.filter(pl.col("landing_time") >= start_datetime)
    prior_anchor_flights = (
        df_flights.filter(
            (pl.col("ladd"))
            & (~pl.col("pia"))
            & (pl.col("landing_time") <= start_datetime)
        )
        .sort(["icao", "takeoff_time"], descending=[False, True])
        .unique(subset=["icao"], keep="first")
    )

    return (
        pl.concat([prior_anchor_flights, flights_in_window])
        .unique(subset=flight_key, keep="first")
        .sort(flight_key)
    )


def _run(
    pia: pl.DataFrame,
    ordinary: Iterable[pl.DataFrame],
    policy: Policy | None,
    *,
    missing_days: set[date] | None = None,
) -> tuple[dict[Flight, str], pl.DataFrame]:
    solver = IdentitySolver(pia, missing_flight_days=missing_days or ())
    for batch in ordinary:
        solver.add_batch(batch)
    decisions = solver.resolve(policy)
    chosen = dict(
        decisions.filter("accepted").select("pia_icao", "predicted_icao").iter_rows()
    )
    selected = pia.filter(pl.col("icao").is_in(sorted(chosen)))
    flights = flights_df_to_flights(with_flight_schema_columns(selected))
    return {f: chosen[f.icao] for f in flights}, decisions


def run_pia_algorithm(
    df_flights: pl.DataFrame, *, policy: Policy | None = None
) -> tuple[dict[Flight, str], pl.DataFrame]:
    """Apply the selected policy to the mapping and the per-address decisions."""
    df_flights = canonical_flights(df_flights)
    mask = pl.col("pia").fill_null(False).any().over("icao")
    aliases = df_flights.filter(mask).with_columns(pl.lit(True).alias("pia"))
    return _run(aliases, [df_flights.filter(~mask)], policy)


def fix_route_mismatches(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.with_row_index("_route_fix_row_nr")
        .sort(["icao", "takeoff_time"])
        .with_columns(
            pl.col("takeoff_airport_id")
            .shift(-1)
            .over("icao")
            .alias("_next_takeoff_airport_id"),
            pl.col("takeoff_airport_ident")
            .shift(-1)
            .over("icao")
            .alias("_next_takeoff_airport_ident"),
        )
        .with_columns(
            pl.when(
                pl.col("_next_takeoff_airport_id").is_not_null()
                & (pl.col("landing_airport_id") != pl.col("_next_takeoff_airport_id"))
            )
            .then(pl.col("_next_takeoff_airport_id"))
            .otherwise(pl.col("landing_airport_id"))
            .alias("landing_airport_id"),
            pl.when(
                pl.col("_next_takeoff_airport_id").is_not_null()
                & (pl.col("landing_airport_id") != pl.col("_next_takeoff_airport_id"))
            )
            .then(pl.col("_next_takeoff_airport_ident"))
            .otherwise(pl.col("landing_airport_ident"))
            .alias("landing_airport_ident"),
        )
        .sort("_route_fix_row_nr")
        .drop(
            [
                "_route_fix_row_nr",
                "_next_takeoff_airport_id",
                "_next_takeoff_airport_ident",
            ]
        )
    )


def main(
    start_date: date,
    end_date: date,
    *,
    flight_root: Path | None = None,
    policy: Policy | None = None,
) -> dict[Flight, str]:
    """Use only local flight caches in [start_date, end_date). Never fill gaps."""
    if start_date >= end_date:
        raise ValueError("start_date must precede end_date")
    files = flight_paths(
        flight_root or default_flight_root(), start_date, end_date - timedelta(days=1)
    )
    with TemporaryDirectory() as work:
        prepared = Path(work) / "prepared"
        prepare(files, prepared, set())
        mappings, _ = _run(
            pl.read_parquet(prepared / "pia.parquet"),
            batches(prepared),
            policy,
            missing_days=missing_flight_days(prepared),
        )
        return mappings


if __name__ == "__main__":
    main(date(2025, 5, 15), date(2025, 5, 21))
