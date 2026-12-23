"""Open prepared local inputs for inference without importing the evaluation tools."""

from collections.abc import Collection
from datetime import date
from functools import partial
from pathlib import Path
from typing import NamedTuple

import polars as pl

from pia.airframes import read_register
from pia.equipment import Profile
from pia.history import canonical_icao
from pia.history_model import HistoryModel
from pia.local import CATALOGUE, batches, flight_window, missing_flight_days
from pia.profile_samples import collect_profiles
from pia.signature_model import SignatureModel
from pia.signatures import measurement_days, read_signatures
from pia.solver import IdentitySolver

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "pia" / "history.txt"


class StudyFiles(NamedTuple):
    prepared: Path
    measurements: Path
    callsigns: Path
    direct: Path
    plans: Path
    filing_links: Path | None
    aircraft_types: Path | None = None


def study_files(
    root: Path, as_of: date | None = None, since: date | None = None
) -> StudyFiles:
    """Use route matches only when recomputed for the complete selected window."""
    signals = root / "tracked-signals"
    direct = signals / "registrations.parquet"
    routed = signals / as_of.isoformat() if as_of else signals
    types = signals / "aircraft_types.parquet"
    return StudyFiles(
        root / "flight" / "prepared",
        root / "measurements",
        signals / "callsigns.parquet",
        direct,
        direct if since else routed / "combined_registrations.parquet",
        None if since else routed / "filing_links.parquet",
        types if not (as_of or since) and types.is_file() else None,
    )


def read_observations(path: Path | None, as_of: date | None, since: date | None = None):
    if path is None:
        return None
    rows = pl.read_parquet(path.resolve())
    if as_of is None and since is None:
        return rows
    if "day" not in rows:
        raise ValueError(
            "Date-bounded evaluation requires a day column on observations"
        )
    day = pl.col("day").cast(pl.Date)
    if as_of:
        rows = rows.filter(day <= as_of)
    if since:
        rows = rows.filter(day >= since)
    return rows


def load_model(
    history_model: Path | None, signatures: Path | None, **selection
) -> HistoryModel | None:
    if not history_model:
        if signatures:
            raise ValueError("Daily signatures require a fitted history model")
        return None
    equipment = None
    if signatures:
        equipment = SignatureModel.load(
            history_model.with_suffix(".signatures.txt"),
            read_signatures(signatures, **selection),
            daily=partial(measurement_days, signatures, **selection),
        )
    return HistoryModel.load(history_model, equipment)


def load_study(
    root: Path,
    *,
    trace_root: Path | None = None,
    profile_cache: Path | None = None,
    aircraft_register: Path | None = None,
    history_model: Path = DEFAULT_MODEL,
    as_of: date | None = None,
    since: date | None = None,
    omit_histories: Collection[str] = (),
) -> tuple[IdentitySolver, dict[str, Profile]]:
    """Load a local study once for repeated calls to IdentitySolver.resolve.

    No labels or previous assignments are read. Supplying trace_root enables
    equipment sampling and physical handoff checks. The optional profile cache
    is written only for successful samples on this unchanged trace tree.
    A cutoff selects the corresponding route scan. A bounded start uses only
    direct filings. Neither selection retrains the model.

    For sensitivity checks, omit_histories removes ordinary flights and their
    sampled profiles before ranking. Independent emissions, registrations,
    daily measurements and the register remain available.
    """
    if since and as_of and since > as_of:
        raise ValueError("The first day cannot be later than the last day")
    if profile_cache and not trace_root:
        raise ValueError("A daily profile cache requires a local trace root")
    if isinstance(omit_histories, str):
        raise TypeError("Expected a collection of ordinary addresses")
    omitted = {canonical_icao(code) for code in omit_histories}

    files = study_files(root, as_of, since)
    read = partial(read_observations, as_of=as_of, since=since)
    registrations = read(files.plans)
    if since and "via_route" in registrations and registrations["via_route"].any():
        raise ValueError(
            "Use direct registrations without route matches for a bounded start"
        )
    solver = IdentitySolver(
        flight_window(pl.read_parquet(files.prepared / "pia.parquet"), as_of, since),
        excluded_icaos=set(pl.read_csv(CATALOGUE)["icao"]),
        missing_flight_days=missing_flight_days(files.prepared),
        callsign_observations=read(files.callsigns),
        registration_observations=registrations,
        aircraft_register=read_register(aircraft_register, as_of)
        if aircraft_register
        else None,
        filing_links=read(files.filing_links),
        aircraft_types=read(files.aircraft_types) if aircraft_register else None,
        altitude_observations=read(files.measurements / "altitudes.parquet"),
        lower_altitude_observations=read(
            files.measurements / "lower_altitudes.parquet"
        ),
        handoff_traces=trace_root,
        history_model=load_model(
            history_model, files.measurements, as_of=as_of, since=since
        ),
    )
    if omitted.intersection(solver.index.aliases):
        raise ValueError("Only ordinary histories can be omitted")
    codes = sorted(omitted)
    for batch in batches(files.prepared):
        if codes:
            batch = batch.filter(~pl.col("icao").is_in(codes))
        solver.add_batch(flight_window(batch, as_of, since))
    equipment = (
        collect_profiles(
            solver,
            files.prepared,
            trace_root,
            as_of,
            profile_cache,
            since=since,
            omit_histories=omitted,
        )
        if trace_root
        else {}
    )
    return solver, equipment
