from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.local import flight_paths, prepare
from pia.solver import IdentitySolver
from scripts.pia.validate_transfers import select, summarize, validate


def test_pair_selection_excludes_both_addresses_and_masks_only_queries():
    rows = pl.DataFrame(
        {
            "icao": ["a", "b", "c", "d", "e", "f"],
            "callsign": ["N1"] * 6,
            "ladd": [True] * 6,
            "pia": [False] * 6,
        }
    )
    pairs = {"b": "a", "d": "c", "f": "e", "other": "unseen"}
    for reverse in (False, True):
        x, y, answers = select(rows, pairs, {"c", "f"}, reverse=reverse)
        assert answers.rows() == ([("a", "b")] if reverse else [("b", "a")])
        assert answers.row(0) == (x["icao"].item(), y["icao"].item())
        assert x["pia"].item() and not x["ladd"].item() and x["callsign"].item() == ""
        assert y["ladd"].item() and y["callsign"].item() == "N1"
    with pytest.raises(ValueError, match="disjoint"):
        select(rows, {"b": "a", "f": "a"}, set())
    with pytest.raises(ValueError, match="No unexcluded"):
        select(rows, pairs, set("ace"))


def test_re_registration_disagreements_and_absence_keep_the_full_denominator():
    labels = pl.DataFrame(
        {"pia_icao": list("xyz"), "real": list("abc"), "ladd": [True, False, False]}
    )
    result = pl.DataFrame(
        {
            "pia_icao": list("xyz"),
            "predicted_icao": ["a", "other", "c"],
            "reason": ["history", "history", "ambiguous"],
            "accepted": [True, True, False],
        }
    )
    missing = result.with_columns(accepted=pl.col("pia_icao") == "y")
    report = summarize(labels, result, missing)
    assert report["all"]["cases"] == 3
    assert report["all"]["precision"] == 0.5
    assert report["all"]["wrong_without_histories"] == 1
    assert report["ladd"]["correct"] == 1
    assert report["non_ladd"]["wrong"] == 1
    assert report["by_method"]["history"]["wrong"] == 1
    with pytest.raises(ValueError, match="survived"):
        summarize(labels, result, result)
    with pytest.raises(ValueError, match="Missing"):
        summarize(labels, result.head(2), missing)


def test_natural_change_withholds_register_and_keeps_simultaneous_flights(
    tmp_path, monkeypatch
):
    codes = [n_number_to_icao(n) for n in ("N1", "N2", "N3")]
    raw = tmp_path / "flights"
    day = raw / "year=2026/month=01/day=01"
    day.mkdir(parents=True)
    start = datetime(2026, 1, 1, tzinfo=UTC).replace(tzinfo=None)
    flights_to_flights_df(
        [
            Flight(code, start, start + timedelta(hours=1), "AAA", "BBB", callsign=call)
            for code, call in zip(codes, ("N1", "N2", "N3"), strict=True)
        ]
    ).write_parquet(day / "data.parquet")
    prepared = tmp_path / "prepared"
    prepare(flight_paths(raw, None, None), prepared, set())
    register = tmp_path / "register.csv"
    pl.DataFrame(
        {
            "transponder_code_hex": codes[:2],
            "registration_number": ["N1", "N2"],
            "status": ["Valid Registration"] * 2,
            "download_date": ["2025-11-11", "2026-01-01"],
            "aircraft_manufacturer": ["Test"] * 2,
            "aircraft_model": ["Plane"] * 2,
            "openairframes_id": ["unique"] * 2,
            "serial_number": ["123"] * 2,
        }
    ).write_csv(register)
    original = IdentitySolver.resolve
    select_conservative = IdentitySolver.conservative_selection
    populations = []
    strict_populations = []

    def observe(self, *args, **kwargs):
        populations.append(self.seen.copy())
        assert not self.known and not self.targets
        assert not self.index.aliases[codes[1]].callsigns
        return original(self, *args, **kwargs)

    monkeypatch.setattr(IdentitySolver, "resolve", observe)

    def observe_selection(self, *args, **kwargs):
        strict_populations.append(self.seen.copy())
        return select_conservative(self, *args, **kwargs)

    monkeypatch.setattr(IdentitySolver, "conservative_selection", observe_selection)
    selected = tmp_path / "addresses.parquet"
    output = tmp_path / "decisions" / "rows.parquet"
    result = validate(
        prepared, register, [], save_selection=selected, save_decisions=output
    )
    assert pl.read_parquet(selected)["icao"].to_list() == sorted(codes[:2])
    rows = pl.read_parquet(output)
    assert rows["counterpart_present"].to_list() == [True, False]
    assert rows["pia_icao"].to_list() == [codes[1]] * 2
    assert rows["real"].to_list() == [codes[0]] * 2
    assert rows["correct"].to_list() == [False, False]
    assert not rows["conservative"].any()
    assert result["all"]["cases"] == 1 and result["all"]["assigned"] == 0
    assert populations == [{codes[2]}, {codes[0], codes[2]}]
    assert strict_populations == populations
    assert result["conservative"]["all"] == result["all"]
