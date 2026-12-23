"""Offline fixtures for the exact inputs consumed by the local benchmark."""

import gzip
import json
import sys
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from flights.flight_type import Flight, flights_to_flights_df
from pia.equipment import Profile, combine_profiles, compatibility, daily_profile
from pia.history import compare, histories, prepare_history
from pia.local import missing_flight_days
from pia.resolver import resolve_pia_mappings
from pia.solver import IdentitySolver, Policy
from scripts.pia import evaluate_local
from scripts.pia.calendar_masks import select_blocks
from scripts.pia.evaluate_local import (
    CATALOGUE,
    activity_report,
    agreement,
    audit_changes,
    audit_intervals,
    batches,
    blind_controls,
    compare_hidden_callsigns,
    evaluate,
    flight_paths,
    lower_bound,
    prepare,
    profile_requests,
    read_profiles,
    reference_report,
    substitution_counts,
    write_profiles,
)
from scripts.pia.local_inventory import supplement
from scripts.pia.masked_benchmark import (
    benchmark,
    mask,
    pool,
    recovery,
    registration_evidence,
    selection_digest,
    split_calendar,
    split_services,
)
from scripts.pia.scan_callsigns import collect_file
from scripts.pia.scan_plans import observations, scan
from scripts.pia.validate_rotations import validate

START = datetime(2026, 1, 1, tzinfo=UTC).replace(tzinfo=None)
DAY = START.date()


def flight(code, h, **options):
    return Flight(
        code,
        START + timedelta(hours=h),
        START + timedelta(hours=h + 1),
        "AAA",
        "BBB",
        **options,
    )


def save(root, day, version, rows):
    path = root / f"version={version}/year=2026/month=01/day={day:02d}/data.parquet"
    path.parent.mkdir(parents=True)
    flights_to_flights_df(rows).write_parquet(path)
    return path


def _study_inputs(tmp_path):
    from pia.signatures import FIELDS
    from pia.study import study_files

    files = study_files(tmp_path)
    code = n_number_to_icao("N2")
    rows = [flight("a22222", 1, pia=True), flight(code, 26, callsign="N2")]
    prepare({DAY: save(tmp_path / "cache", 1, 1, rows)}, files.prepared, set())
    files.callsigns.parent.mkdir()
    pl.DataFrame(
        {"pia_icao": ["a22222"], "callsign": ["N2"], "day": [DAY]}
    ).write_parquet(files.callsigns)
    pl.DataFrame(
        schema={"pia_icao": pl.String, "registration": pl.String, "day": pl.Date}
    ).write_parquet(files.plans)
    pl.DataFrame(
        schema={
            "pia_icao": pl.String,
            "filed_icao": pl.String,
            "registered_icao": pl.String,
            "departures": pl.UInt32,
            "dates": pl.UInt32,
            "precise": pl.UInt32,
            "day": pl.Date,
        }
    ).write_parquet(files.filing_links)
    files.measurements.mkdir()
    for name in ("altitudes", "lower_altitudes"):
        pl.DataFrame(
            schema={"icao": pl.String, "day": pl.Date, "offset_ft": pl.Float64}
        ).write_parquet(files.measurements / f"{name}.parquet")
    (files.measurements / "signatures.json").write_text(
        json.dumps({"days": [str(DAY)]})
    )
    pl.DataFrame(
        {"icao": [code], "days": [1], **{name: [0.0] for name in FIELDS[1:]}}
    ).write_parquet(files.measurements / "signatures.parquet")
    return files, code


def test_load_study_infers_from_local_inputs_without_prior_answers(tmp_path):
    from pia.study import load_study

    _, code = _study_inputs(tmp_path)
    solver, profiles = load_study(tmp_path)
    assert solver.history_model is not None
    assert not profiles and not solver.known
    assert code in solver.seen
    result = solver.resolve(profiles=profiles)
    assert result.filter("accepted")["predicted_icao"].to_list() == [code]
    assert not solver.resolve(Policy(conservative=True))["accepted"].any()

    reduced, profiles = load_study(tmp_path, omit_histories={code.upper()})
    assert code not in reduced.seen and not profiles
    assert reduced.resolve().filter("accepted")["predicted_icao"].to_list() == [code]
    with pytest.raises(ValueError, match="Only ordinary"):
        load_study(tmp_path, omit_histories={"a22222"})
    with pytest.raises(TypeError, match="collection"):
        load_study(tmp_path, omit_histories=code)


def test_resolve_local_exports_only_uncontested_lookups(tmp_path, monkeypatch, capsys):
    from scripts.pia import resolve_local

    files, code = _study_inputs(tmp_path)
    catalogue = tmp_path / "catalogue.csv"
    catalogue.write_text("icao\na22222\na33333\n")
    monkeypatch.setattr(resolve_local, "CATALOGUE", catalogue)
    output = tmp_path / "new" / "uncontested.csv"
    args = ["--study", str(tmp_path), "--output", str(output)]
    resolve_local.main(args)
    assert pl.read_csv(output).is_empty()
    assert "0 / 2 catalogue addresses" in capsys.readouterr().out

    pl.DataFrame(
        {
            "pia_icao": ["a22222"] * 2,
            "callsign": ["N2"] * 2,
            "day": [DAY, DAY + timedelta(days=1)],
        }
    ).write_parquet(files.callsigns)
    resolve_local.main(args)
    result = pl.read_csv(output)
    assert result.row(0) == (
        "a22222",
        code,
        "registration",
        None,
        None,
        True,
        True,
        None,
    )
    assert output.stat().st_mode & 0o077 == 0
    report = capsys.readouterr().out
    assert "1 / 2 catalogue addresses (50.00%)" in report
    assert "1 / 1 with flights (100.00%)" in report
    assert "1 / 1 catalogue lookups compatible with one timeline" in report
    assert "a22222" not in report and code not in report

    with pytest.raises(SystemExit):
        resolve_local.main([*args, "--trace-root", str(tmp_path / "missing")])
    assert pl.read_csv(output).equals(result)


def test_local_export_keeps_scope_and_timeline_flags(tmp_path):
    from scripts.pia.resolve_local import export_lookups

    matches = pl.DataFrame(
        {
            "pia_icao": ["a22222", "a33333"],
            "predicted_icao": ["a11111", "a11111"],
            "reason": ["history", "corroborated_tracks"],
            "scope_start": [None, None],
            "scope_end": [None, None],
            "timeline_compatible": [True, False],
            "registered_serials": [2, 2],
        }
    )
    path = tmp_path / "lookup.csv"
    result = export_lookups(matches, {"a22222"}, path)
    assert result["in_catalogue"].to_list() == [True, False]
    assert result.drop("in_catalogue").equals(matches)
    assert path.read_text() == result.write_csv()


def test_load_study_rejects_ambiguous_windows_and_undated_routes(tmp_path):
    from pia.study import load_study, study_files

    with pytest.raises(ValueError, match="first day"):
        load_study(tmp_path, since=DAY + timedelta(days=1), as_of=DAY)
    with pytest.raises(ValueError, match="trace root"):
        load_study(tmp_path, profile_cache=tmp_path / "samples.parquet")
    files = study_files(tmp_path, since=DAY)
    assert files.plans == files.direct and files.filing_links is None
    files.direct.parent.mkdir()
    pl.DataFrame({"day": [DAY], "via_route": [True]}).write_parquet(files.direct)
    with pytest.raises(ValueError, match="direct registrations"):
        load_study(tmp_path, since=DAY)


def test_flight_audit_conversion_preserves_all_fields_and_nulls():
    from dataclasses import asdict

    from flights.flight_type import FLIGHT_POLARS_SCHEMA

    flights = [
        flight("a11111", 0, ladd=True, first_lat=1.1, last_lon=-2.3, category="A3"),
        flight("a22222", 4, pia=True, callsign="TEST", first_message_time=START),
    ]
    expected = pl.DataFrame([asdict(f) for f in flights], schema=FLIGHT_POLARS_SCHEMA)
    assert flights_to_flights_df(flights).equals(expected)
    assert flights_to_flights_df([]).schema == expected.schema


def test_selects_highest_numeric_version_and_preserves_gaps(tmp_path, monkeypatch):
    # A flag in the last block also applies to flights from the first one.
    monkeypatch.setattr("pia.local.FILES_PER_BATCH", 1)
    raw = tmp_path / "local"
    save(raw, 1, 4, [flight("a11111", 0)])
    first = save(
        raw, 1, 10, [flight("A22222", 0), flight("a33333", 2), flight("a44444", 3)]
    )
    last = save(
        raw,
        3,
        4,
        [
            flight("a22222", 48, pia=True),
            flight("a33333", 52, ladd=True),
            flight("b12345", 55),
        ],
    )
    files = flight_paths(raw, None, None)
    assert list(files.values()) == [first, last]
    assert list(flight_paths(raw, DAY, DAY).values()) == [first]
    with pytest.raises(ValueError, match="No local"):
        flight_paths(raw, date(2026, 1, 2), date(2026, 1, 2))

    prepared = tmp_path / "prepared"
    prepare(files, prepared, {"A44444"})
    data = json.loads((prepared / "manifest.json").read_text())
    assert data["missing_days"] == ["2026-01-02"]
    assert set(data["input_files"]) == {str(first), str(last)}
    pia = pl.read_parquet(prepared / "pia.parquet")
    assert sorted(pia["icao"]) == ["a22222", "a22222", "a44444"]
    assert pia["pia"].all()
    assert pl.concat(list(batches(prepared)))["icao"].to_list() == ["a33333", "a33333"]
    with pytest.raises(FileExistsError):
        prepare(files, prepared, set())
    assert "no_input" in evaluate(prepared, tmp_path / "report")["catalogue_reasons"]
    rows = pl.read_csv(tmp_path / "report/diagnostics.csv").filter("in_catalogue")
    assert rows.height == pl.read_csv(CATALOGUE).height
    assert not rows.filter(pl.col("reason") == "no_input")["accepted"].any()
    assert not rows.filter(~pl.col("accepted"))["conservative"].any()
    assert rows["registered_serials"].is_null().all()
    assert rows["registration_exclusion"].is_null().all()
    assert (tmp_path / "report/conservative.csv").exists()
    chosen = profile_requests(prepared, {"a22222", "a33333"}, {DAY})
    assert sorted(chosen["icao"]) == ["a22222", "a33333"]


def test_conservative_selection_counts_dates_and_direct_contacts():
    flights = flights_to_flights_df(
        [
            flight("once", 1, pia=True, callsign="N10A"),
            flight("repeat", 2, pia=True, callsign="N10B"),
            flight("contact", 3, pia=True, callsign="N10C"),
            flight("unrelated", 4, pia=True, callsign="N10D"),
        ]
    )
    broadcasts = pl.DataFrame(
        {
            "pia_icao": ["once", "repeat", "radio", "radio"],
            "callsign": ["N10A", "N10B", "N10E", "N10E"],
            "day": [DAY, DAY + timedelta(days=1)] * 2,
            "observations": [500, 1, 1, 1],
        }
    )
    solver = IdentitySolver(flights, callsign_observations=broadcasts)
    solver.add_batch(
        flights_to_flights_df(
            [
                replace(
                    flight(n_number_to_icao("N10C"), 5),
                    takeoff_airport_ident="BBB",
                ),
                flight(n_number_to_icao("N10D"), 6),
            ]
        )
    )
    result = solver.resolve()
    assert result["accepted"].all()
    checked = solver.conservative_selection(result)
    assert set(checked.filter("conservative")["pia_icao"]) == {
        "contact",
        "repeat",
        "radio",
    }
    assert set(checked["conservative_exclusion"].drop_nulls()) == {
        "unconfirmed_callsign"
    }
    assert checked.select(result.columns).equals(result)
    strict = solver.resolve(Policy(conservative=True))
    assert strict.schema == result.schema
    assert strict["accepted"].equals(checked["conservative"])
    assert strict.filter(~pl.col("accepted"))["reason"].to_list() == [
        "unconfirmed_callsign",
        "unconfirmed_callsign",
    ]
    assert solver.resolve().equals(result)


def test_a_fast_pass_by_an_airport_does_not_confirm_a_single_broadcast():
    def solve(offset):
        alias = flight("alias", 0, pia=True, callsign="N10A", last_lat=0, last_lon=0)
        real = replace(
            flight(n_number_to_icao("N10A"), 1.02, first_lat=0, first_lon=offset),
            takeoff_airport_ident="BBB",
        )
        solver = IdentitySolver(flights_to_flights_df([alias]))
        solver.add_batch(flights_to_flights_df([real]))
        result = solver.resolve()
        assert result["accepted"].item()
        return solver.conservative_selection(result)["conservative"].item()

    assert solve(0.001)
    assert not solve(0.06)


def test_absent_broadcast_target_needs_no_other_repeated_user():
    target = n_number_to_icao("N10B")
    alias = flights_to_flights_df(
        [flight("pia_1", h, pia=True, callsign="N10B") for h in (10, 40)]
    )

    def decide(times, *, seen=False, reverse=False):
        solver = IdentitySolver(alias)
        groups = [
            [flight("a00022", h, callsign=" n10b ") for h in times],
            [flight(target, 70)] if seen else [],
        ]
        for group in reversed(groups) if reverse else groups:
            if group:
                solver.add_batch(flights_to_flights_df(group))
        result = solver.resolve()
        assert result["predicted_icao"].item() == target
        assert result["accepted"].item()
        strict = solver.resolve(Policy(conservative=True))
        assert strict["predicted_icao"].item() == target
        return strict.select("accepted", "reason").row(0)

    assert decide([12, 42]) == (False, "ambiguous_callsign")
    assert decide([12, 14]) == (True, "registration")
    assert decide([12, 42], seen=True) == (True, "registration")
    assert decide([12, 42], seen=True, reverse=True) == (True, "registration")


def test_conservative_resolver_drops_undated_calls_and_retains_known():
    flights = [
        flight("single", 2, pia=True, callsign="N10A"),
        flight("seed", 4, pia=True),
    ]
    undated = pl.DataFrame({"pia_icao": ["single"], "callsign": ["N10A"]})
    mapping, decisions, stats = resolve_pia_mappings(
        flights,
        {"seed": "a00002"},
        callsign_observations=undated,
        policy=Policy(conservative=True),
    )
    assert mapping == {flights[1]: "a00002"}
    assert stats["pia_icao"].to_list() == ["seed"]
    assert (
        decisions.filter(~pl.col("accepted"))["reason"].item() == "unconfirmed_callsign"
    )
    # No flight frame is required for a repeated dated radio report.
    radio = pl.DataFrame(
        {
            "pia_icao": ["radio", "radio"],
            "callsign": ["N10B", "N10B"],
            "day": [DAY, DAY + timedelta(days=1)],
        }
    )
    solver = IdentitySolver(pl.DataFrame(), callsign_observations=radio)
    assert solver.resolve(Policy(conservative=True))["accepted"].item()
    solver.add_batch(
        flights_to_flights_df([flight("a00022", h, callsign="N10B") for h in (1, 40)])
    )
    assert solver.resolve()["accepted"].item()
    assert (
        solver.resolve(Policy(conservative=True))["reason"].item()
        == "ambiguous_callsign"
    )


def test_another_regular_broadcaster_requires_airport_or_route_evidence():
    target = n_number_to_icao("N10B")
    strict = Policy(conservative=True, reject_registration_conflicts=True)
    pia = flights_to_flights_df(
        [flight("p", h, pia=True, callsign="N10B") for h in (10, 40)]
    )

    def decide(times, *, reverse=False, plan=False):
        filings = (
            pl.DataFrame({"pia_icao": ["p"], "registration": ["N10B"]})
            if plan
            else None
        )
        solver = IdentitySolver(pia, registration_observations=filings)
        groups = [
            [flight("a00022", h, callsign=" n10b ") for h in (2, 32)],
            [
                replace(
                    flight(target, h, callsign="N10B"),
                    takeoff_airport_ident="BBB",
                    landing_airport_ident="AAA",
                )
                for h in times
            ],
        ]
        for group in reversed(groups) if reverse else groups:
            solver.add_batch(flights_to_flights_df(group))
        assert solver.resolve(Policy(conservative=True))["accepted"].item()
        decision = solver.resolve(strict)
        assert decision["predicted_icao"].item() == target
        assert solver.resolve_identities().height == decision["accepted"].sum()
        return decision.select("accepted", "reason").row(0)

    assert decide([50]) == (False, "ambiguous_callsign")
    assert decide([50], reverse=True) == (False, "ambiguous_callsign")
    assert decide([50], plan=True) == (True, "registration")
    assert decide([20]) == (True, "registration")


def test_one_contact_can_confirm_a_shared_call_with_three_routes():
    target = n_number_to_icao("N10B")
    ports = ["AAA", "BBB", "CCC", "AAA"]

    def circuit(code, start, *, pia=False):
        return flights_to_flights_df(
            [
                replace(
                    flight(code, start + 24 * k, pia=pia, callsign="N10B"),
                    takeoff_airport_ident=origin,
                    landing_airport_ident=destination,
                )
                for k, (origin, destination) in enumerate(pairwise(ports))
            ]
        )

    solver = IdentitySolver(circuit("p", 1, pia=True))
    solver.add_batch(circuit("a00022", 12))
    solver.add_batch(circuit(target, 52))
    assert solver.resolve_identities()["predicted_icao"].to_list() == [target]


def test_registration_exclusions_check_all_direct_sources_and_support():
    target = n_number_to_icao("N10A")
    codes = ["a", "b", "c", "d", "e", "f"]
    solver = IdentitySolver(
        flights_to_flights_df(
            [flight(i, 12, pia=True, callsign="N10A") for i in codes]
        ),
        callsign_observations=pl.DataFrame({"pia_icao": ["f"], "callsign": ["N10B"]}),
        registration_observations=pl.DataFrame(
            {
                "pia_icao": ["a", "d", "e"],
                "registration": ["N10B", "N10B", "N10A"],
                "via_route": [False, True, False],
            }
        ),
    )
    selected = pl.DataFrame(
        {"pia_icao": codes, "predicted_icao": [target] * len(codes)}
    )
    decisions = selected.with_columns(
        supporting_alias=pl.Series([None, "a", "b", None, None, None])
    )
    expected = {
        "a": "contrary_registration",
        "b": "withheld_support",
        "c": "withheld_support",
        "f": "contrary_registration",
    }
    assert solver.registration_exclusions(decisions) == expected
    assert solver.registration_exclusions(selected, diagnostics=decisions) == expected
    with pytest.raises(ValueError, match="one predicted target"):
        solver.registration_exclusions(pl.concat([decisions, decisions]))


def test_identity_with_independent_handoffs_does_not_reuse_rejected_timeline():
    target = n_number_to_icao("N10B")
    alias = flights_to_flights_df(
        [flight("p", h, pia=True, callsign="N10B") for h in (10, 40)]
    )
    solver = IdentitySolver(alias)
    solver.add_batch(
        flights_to_flights_df([flight("a00022", h, callsign="N10B") for h in (1, 40)])
    )
    selected = pl.DataFrame(
        {
            "pia_icao": ["p"],
            "predicted_icao": [target],
            "reason": ["observed_handoffs"],
            "timeline_compatible": [False],
        }
    )
    rejected = pl.DataFrame(
        {"pia_icao": ["p"], "supporting_alias": ["lost"], "accepted": [False]}
    )
    assert not solver.registration_exclusions(selected, diagnostics=rejected)
    # A directly contradictory registration still counts.
    contrary = selected.with_columns(predicted_icao=pl.lit(n_number_to_icao("N10A")))
    assert solver.registration_exclusions(contrary, diagnostics=rejected) == {
        "p": "contrary_registration"
    }


def test_conservative_selection_removes_dated_and_dependent_results():
    flights = flights_to_flights_df([flight("alias", 2, pia=True)])
    solver = IdentitySolver(flights)
    result = pl.DataFrame(
        {
            "pia_icao": ["child", "anchor", "descendant", "rejected"],
            "predicted_icao": ["a00001"] * 4,
            "accepted": [True, True, True, False],
            "reason": ["history", "observed_span", "history", "weak_evidence"],
            "scope_start": [None, DAY, None, None],
            "scope_end": [None, DAY, None, None],
            "supporting_alias": ["anchor", None, "child", None],
        }
    )
    checked = solver.conservative_selection(result)
    assert not checked["conservative"].any()
    assert checked["conservative_exclusion"].to_list() == [
        "withheld_support",
        "date_limited",
        "withheld_support",
        None,
    ]
    # A previously rejected or missing witness is no longer usable either.
    for earlier in (
        result.filter(pl.col("pia_icao") != "anchor"),
        result.with_columns(accepted=pl.col("pia_icao").is_in(["child", "descendant"])),
    ):
        assert not solver.conservative_selection(earlier)["conservative"].any()


def test_a_surviving_pair_can_support_different_targets():
    solver = IdentitySolver(pl.DataFrame())
    result = pl.DataFrame(
        {
            "pia_icao": ["one", "two"],
            "predicted_icao": ["a00001", "a00002"],
            "accepted": [True, True],
            "reason": ["paired_transition"] * 2,
            "scope_start": [None, None],
            "scope_end": [None, None],
            "supporting_alias": ["two", "one"],
        }
    )
    assert solver.conservative_selection(result)["conservative"].all()


def test_optional_boundary_altitudes_across_mixed_cache_versions(tmp_path):
    raw = tmp_path / "raw"
    old = save(raw, 1, 2, [flight("a00001", 0, pia=True)])
    pl.read_parquet(old, hive_partitioning=False).drop(
        "first_baro_altitude_ft", "last_baro_altitude_ft"
    ).write_parquet(old)
    save(
        raw,
        2,
        5,
        [
            flight(
                "a00001",
                24,
                pia=True,
                first_baro_altitude_ft=12300,
                last_baro_altitude_ft=0,
            )
        ],
    )
    prepared = tmp_path / "prepared"
    prepare(flight_paths(raw, None, None), prepared, set())
    data = pl.read_parquet(prepared / "pia.parquet").sort("takeoff_time")
    assert data["first_baro_altitude_ft"].to_list() == [None, 12300]
    assert data["last_baro_altitude_ft"].to_list() == [None, 0]


def test_interval_audit_checks_raw_rows_and_missing_targets(tmp_path):
    raw, prepared = tmp_path / "raw", tmp_path / "prepared"
    long = flight("a00001", 0)
    long.landing_time += timedelta(hours=4)
    save(
        raw,
        1,
        10,
        [
            long,
            flight("a00001", 1),
            flight("a11111", 3, pia=True),
            flight("a22222", 5, pia=True),
            flight("a33333", 6, pia=True),
        ],
    )
    prepare(flight_paths(raw, None, None), prepared, set())
    decisions = pl.DataFrame(
        {
            "pia_icao": ["a11111", "a22222", "a33333", "a44444"],
            "predicted_icao": ["a00001", "a00001", "a00002", "a00003"],
            "accepted": [True] * 4,
        }
    )
    audit = audit_intervals(prepared, decisions)
    assert audit == {
        "assignments": 4,
        "targets": 3,
        "targets_with_multiple_aliases": 1,
        "aliases_without_flights": 1,
        "targets_without_flights": 2,
        "original_flight_rows": 5,
        "targets_with_cross_address_overlap": 1,
    }
    audit = audit_intervals(prepared, decisions.slice(1))
    assert audit["targets_with_cross_address_overlap"] == 0


def test_travel_audit_includes_direct_alias_changes_and_missing_positions(tmp_path):
    first = flight("a11111", 2, pia=True, last_lat=0.0, last_lon=0.0)
    second = flight("a22222", 3.1, pia=True, first_lat=0.0, first_lon=45.0)
    second.takeoff_airport_ident = first.landing_airport_ident
    raw, prepared = tmp_path / "raw", tmp_path / "prepared"
    save(raw, 1, 10, [flight("a00001", 0), first, second, flight("a00001", 25)])
    prepare(flight_paths(raw, None, None), prepared, set())
    result = pl.DataFrame(
        {
            "pia_icao": ["a11111", "a22222"],
            "predicted_icao": ["a00001", "a00001"],
            "accepted": [True, True],
        }
    )
    assert audit_changes(prepared, result, DAY) == {
        "changes": 2,
        "between_aliases": 1,
        "same_airport": 1,
        "with_positions": 1,
        "implausible_travel": 1,
    }
    assert audit_changes(prepared, result)["changes"] == 3
    assert (
        audit_changes(prepared, result, since=DAY + timedelta(days=1))["changes"] == 0
    )
    assert audit_changes(prepared, result.head(1))["implausible_travel"] == 0


def test_calendar_uses_all_departures_before_filtering_histories(tmp_path):
    raw = tmp_path / "local"
    save(raw, 1, 2, [flight("a12345", 0), flight("a23456", 24, pia=True)])
    save(raw, 3, 2, [])
    save(raw, 4, 2, [flight("a34567", 72)])
    prepared = tmp_path / "prepared"
    prepare(flight_paths(raw, None, None), prepared, set())
    second, third = date(2026, 1, 2), date(2026, 1, 3)
    assert missing_flight_days(prepared) == {second, third}
    # A midnight flight filed in a neighboring partition supplies the
    # missing day's departure, while the empty day remains a gap.
    run = IdentitySolver(
        pl.read_parquet(prepared / "pia.parquet"),
        missing_flight_days=missing_flight_days(prepared),
    )
    for batch in batches(prepared):
        run.add_batch(batch)
    assert run._missing_days == {(third - date(1970, 1, 1)).days}
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "manifest.json").write_text(json.dumps({"missing_days": [str(second)]}))
    assert missing_flight_days(legacy) == {second}


def test_missing_file_never_triggers_cache_population(tmp_path):
    with pytest.raises(ValueError, match="No local"):
        flight_paths(tmp_path, None, None)
    with pytest.raises(ValueError, match="manifest"):
        list(batches(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_valid_alias_only_partition_can_still_supply_a_registration(tmp_path):
    save(tmp_path, 1, 10, [flight("a22222", 0, pia=True, callsign="N1")])
    prepared, output = tmp_path / "prepared", tmp_path / "report"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    metrics = evaluate(prepared, output)
    assert metrics["ordinary_icaos"] == 0
    assert metrics["interval_audit"]["targets_without_flights"] == 1
    assert metrics["change_audit"]["changes"] == 0
    assert metrics["first_choices_blocked"]["all"] == {
        "before": 1,
        "after": 0,
        "added": 0,
        "removed": 1,
        "reassigned": 0,
    }
    accepted = pl.read_csv(output / "diagnostics.csv", infer_schema_length=None).filter(
        "accepted"
    )
    assert accepted.select("flight_count", "anchor_observed").row(0) == (1, False)
    assert (
        metrics["thresholds"]["13"]["catalogue_predicted"]
        == metrics["catalogue_predicted"]
    )
    quick = evaluate(prepared, tmp_path / "quick", skip_sensitivity=True)
    assert set(metrics) - set(quick) == {
        "change_audit",
        "first_choices_blocked",
        "joint_assignment_changes",
        "thresholds",
        "weak_evidence_sensitivity",
    }
    assert quick.items() <= metrics.items()


def test_metrics_separate_unknown_and_unresolved_cases():
    m = agreement(
        {"p": "r", "unlabelled": "r", "q": "wrong"}, {"p": "r", "q": "s", "t": "u"}
    )
    assert m == {
        "labelled": 3,
        "predicted": 2,
        "correct": 1,
        "disagreements": 1,
        "agreement": 0.5,
        "iid_lower_95": pytest.approx(1 - 0.95**0.5),
        "recovered": 1 / 3,
    }
    assert agreement({}, {"p": "r"})["agreement"] is None


def test_one_sided_lower_bound_needs_enough_observations():
    assert lower_bound(0, 0) is None
    assert lower_bound(0, 10) == 0
    assert lower_bound(116, 116) == pytest.approx(0.05 ** (1 / 116))
    assert lower_bound(298, 298) < 0.99 <= lower_bound(299, 299)
    with pytest.raises(ValueError, match="count"):
        lower_bound(4, 3)


def test_study_default_inputs_respect_masks_and_recompute_route_window(
    monkeypatch, tmp_path
):
    calls = []
    monkeypatch.setattr(
        evaluate_local, "evaluate", lambda *args, **kw: calls.append((args, kw))
    )

    def run(*options):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluate_local",
                "--study",
                str(tmp_path),
                "--output",
                "report",
                "--trace-root",
                "traces",
                *options,
            ],
        )
        evaluate_local.main()
        args, kw = calls.pop()
        assert args[0] == tmp_path / "flight" / "prepared"
        assert kw["history_model"].name == "history.txt"
        assert kw["handoff_traces"] == (
            None if kw["service_callsigns_only"] else args[5]
        )
        assert kw["signatures"] == tmp_path / "measurements"
        return args[2], args[3], kw

    signals = tmp_path / "tracked-signals"
    signals.mkdir()
    types = signals / "aircraft_types.parquet"
    types.touch()
    extra, plans, opts = run()
    assert opts["aircraft_types"] is None
    register = ["--aircraft-register", "register"]
    assert run(*register)[2]["aircraft_types"] == types
    for option in [
        ["--as-of", str(DAY)],
        ["--since", str(DAY)],
        ["--check-plans", "direct"],
        ["--hide-callsigns"],
        ["--service-callsigns-only"],
    ]:
        assert run(*register, *option)[2]["aircraft_types"] is None
        with pytest.raises(SystemExit):
            run(*register, *option, "--aircraft-types", str(types))
    with pytest.raises(SystemExit):
        run("--aircraft-types", str(types))
    assert extra == signals / "callsigns.parquet"
    assert plans == signals / "combined_registrations.parquet"
    assert opts["filing_links"] == signals / "filing_links.parquet"
    assert opts["check_plans"] is None
    _, plans, opts = run("--as-of", str(DAY))
    assert plans.parent == opts["filing_links"].parent == signals / str(DAY)
    _, plans, opts = run("--since", str(DAY), "--as-of", str(DAY))
    assert plans == signals / "registrations.parquet"
    assert opts["filing_links"] is None
    assert opts["since"] == opts["as_of"] == DAY
    with pytest.raises(SystemExit):
        run("--since", str(DAY), "--as-of", str(DAY - timedelta(days=1)))
    with pytest.raises(SystemExit):
        run("--since", str(DAY), "--filing-links", "earlier")
    _, plans, opts = run("--check-plans", "direct")
    assert plans is None and opts["filing_links"] is None
    extra, plans, opts = run("--hide-callsigns")
    assert extra is None and plans is None and opts["filing_links"] is None
    assert opts["check_plans"] == signals / "registrations.parquet"
    assert opts["check_callsigns"] == signals / "callsigns.parquet"
    extra, plans, opts = run("--service-callsigns-only", "--check-absence")
    assert extra is None and plans is None and opts["filing_links"] is None
    assert opts["service_callsigns_only"] and not opts["hide_callsigns"]
    assert opts["check_plans"] == signals / "registrations.parquet"
    assert opts["check_callsigns"] == signals / "callsigns.parquet"
    with pytest.raises(SystemExit):
        run("--service-callsigns-only", "--handoff-traces", "raw")
    with pytest.raises(SystemExit):
        run("--service-callsigns-only", "--hide-callsigns")
    with pytest.raises(SystemExit):
        run("--service-callsigns-only", "--callsigns", "raw")
    with pytest.raises(SystemExit):
        run("--hide-callsigns", "--plans", "observations")
    with pytest.raises(SystemExit):
        run("--check-callsigns", "broadcasts")


def test_service_mask_preserves_flights_and_excludes_malformed_registrations():
    calls = ["N2", " n34xx ", "NAB234", "N12345678", "123", " xyz456 ", "ABC321B", None]
    rows = pl.DataFrame({"callsign": calls, "flight": range(len(calls))})
    filtered = evaluate_local._service_only(rows)
    assert filtered["callsign"].to_list() == [""] * 5 + ["XYZ456", "ABC321B", ""]
    assert filtered["flight"].equals(rows["flight"])


def test_reference_dates_count_same_day_once_and_ignore_inferred_plans():
    target = n_number_to_icao("N10A")
    reference = dict.fromkeys(("a", "b", "c", "d"), target)
    broadcasts = {"a": {target: {DAY}}, "b": {target: {DAY}}}
    plans = pl.DataFrame(
        {
            "pia_icao": ["a", "a", "a", "a", "b", "c", "c", "d"],
            "registration": [
                "N10A",
                "N10A",
                "N10B",
                "N10A",
                "N10A",
                "N10A",
                "N10A",
                "N10A",
            ],
            "day": [DAY + timedelta(n) for n in (0, 0, 1, 2, 1, 1, 2)] + [None],
            "via_route": [False, False, False, True, False, False, False, False],
        }
    )
    selections = {"all": {**reference, "a": "wrong"}, "subset": {"b": target}}
    result = evaluate_local.comparison_by_reference_days(
        reference, broadcasts, plans, selections
    )
    assert result["one_day"]["all"]["disagreements"] == 1
    assert result["multiple_days"]["all"]["correct"] == 2
    assert result["undated"]["all"]["correct"] == 1
    assert result["multiple_days"]["subset"]["predicted"] == 1
    assert result["one_day"]["subset"]["predicted"] == 0
    assert broadcasts == {"a": {target: {DAY}}, "b": {target: {DAY}}}


def test_callsign_comparison_keeps_ambiguity_and_counts_distinct_days():
    real = n_number_to_icao("N2")
    other = n_number_to_icao("N3")
    rows = pl.DataFrame(
        {
            "pia_icao": ["p", "q", "r", "s", "t"],
            "predicted_icao": [real, other, real, real, real],
            "accepted": [True, True, True, False, True],
        }
    )
    flights = flights_to_flights_df(
        [flight(i, 0, callsign="N2") for i in rows["pia_icao"]]
    )
    broadcasts = pl.DataFrame(
        {
            "pia_icao": ["p", "p", "q", "r", "r"],
            "callsign": ["N2", "N2", "N2", "N3", "N2"],
            "day": [DAY, DAY, DAY + timedelta(days=1), DAY, DAY + timedelta(days=1)],
        }
    )
    summary = compare_hidden_callsigns(rows, flights, broadcasts, set("pqrs"), set())
    assert summary["ambiguous"] == 1
    assert summary["all"]["labelled"] == 3
    assert summary["all"]["predicted"] == 2
    assert summary["all"]["correct"] == 1
    assert summary["multiple_days"]["labelled"] == 1
    assert summary["multiple_days"]["disagreements"] == 1
    assert (
        compare_hidden_callsigns(rows, flights, None, {"q"}, {real})["all"]["labelled"]
        == 0
    )
    # Without a date, the second registration still invalidates r, but
    # the repeated callsign cannot qualify q for a second day.
    for undated in (
        broadcasts.drop("day"),
        broadcasts.with_columns(pl.lit(None).alias("day")),
    ):
        check = compare_hidden_callsigns(rows, flights, undated, set("pqrs"), set())
        assert check["ambiguous"] == 1
        assert check["all"] == summary["all"]
        assert check["multiple_days"]["labelled"] == 0


def test_combined_labels_count_each_signal_once_and_keep_single_day_errors():
    labels = pl.DataFrame(
        {
            "pia_icao": ["p", "q", "r"],
            "predicted_icao": [n_number_to_icao("N1")] * 3,
            "reason": ["history"] * 3,
        }
    )
    plans = pl.DataFrame({"pia_icao": ["p", "r"], "registration": ["N1", "N2"]})
    transmitted = {
        i: {n_number_to_icao(number): {DAY}}
        for i, number in (("p", "N1"), ("q", "N2"), ("r", "N1"), ("s", "N1"))
    }
    truth, conflicts = evaluate_local.reference_targets(
        labels, set("pqrs"), plans, set("pqr"), set(), transmissions=transmitted
    )
    assert conflicts == 1
    assert truth == {"p": n_number_to_icao("N1"), "q": n_number_to_icao("N2")}
    summary = reference_report(labels, truth, conflicts)
    assert summary["addresses"]["correct"] == 1
    assert summary["addresses"]["disagreements"] == 1
    same, rejected = evaluate_local._reference_groups(
        labels, set("pqrs"), plans, set("pqr"), set(), transmissions=transmitted
    )
    assert same == truth
    assert rejected == {"r": {n_number_to_icao("N1"), n_number_to_icao("N2")}}


def test_reference_sensitivity_never_rewards_a_disputed_pair():
    predictions = {"p": "a", "q": "b", "r": "c", "s": "d", "t": "e"}
    truth = {"p": "b", "q": "b", "u": "a"}
    rejected = {"r": {"c", "b"}, "s": {"a"}, "v": {"a", "b"}}
    assert evaluate_local.reference_sensitivity(predictions, truth, rejected) == {
        "assigned_with_excluded_reference": 2,
        "matching_one_of_multiple": 1,
        "assigned_with_any_reference": 4,
        "assigned_without_any_reference": 1,
        "agreed_with_usable_reference": 1,
        "agreement_if_excluded_wrong": 0.25,
    }
    empty = evaluate_local.reference_sensitivity({"t": "a"}, truth, rejected)
    assert empty["agreement_if_excluded_wrong"] is None
    with pytest.raises(ValueError, match="excluded"):
        evaluate_local.reference_sensitivity(predictions, truth, {"p": {"b"}})


def test_reference_report_counts_targets_and_keeps_untested_assignments_separate():
    rows = pl.DataFrame(
        {
            "pia_icao": ["p", "q", "r", "s"],
            "predicted_icao": ["a", "b", "c", "a"],
            "reason": ["history", "sequence", "history", "history"],
        }
    )
    summary = reference_report(rows, {"p": "a", "q": "a", "r": "c", "u": "d"}, 2)
    assert summary["addresses"]["predicted"] == 3
    assert summary["addresses"]["correct"] == 2
    assert summary["tested_targets"] == 2
    assert summary["distinct_reference_targets"] == 3
    assert summary["targets_agreeing_on_all_tested_aliases"] == 1
    assert summary["assigned_without_reference"] == 1
    # The wrong prediction for q still has a comparison. The comparison
    # for p cannot also cover s, which points to the same aircraft.
    assert summary["by_predicted_target_coverage"] == {
        "none": {"targets": 0, "assigned": 0, "tested": 0},
        "some": {"targets": 1, "assigned": 2, "tested": 1},
        "all": {"targets": 2, "assigned": 2, "tested": 2},
    }
    partial = reference_report(rows, {"p": "a"}, 0)
    assert partial["by_predicted_target_coverage"]["none"] == {
        "targets": 2,
        "assigned": 2,
        "tested": 0,
    }
    assert summary["by_method"]["history"] == {"assigned": 3, "tested": 2, "agreed": 2}
    assert summary["by_method"]["sequence"]["agreed"] == 0
    assert reference_report(rows.clear(), {}, 0)["targets_iid_lower_95"] is None
    with pytest.raises(ValueError, match="prediction"):
        reference_report(pl.concat([rows, rows]), {}, 0)


def test_reference_visibility_uses_the_true_target_even_for_substitutes():
    rows = pl.DataFrame(
        {
            "pia_icao": ["p", "q", "r"],
            "predicted_icao": ["a", "a", "c"],
            "reason": ["history", "history", "registration"],
            "conservative": [True, False, False],
        }
    )
    truth = {"p": "a", "q": "b", "r": "c", "s": "d"}
    report = reference_report(rows, truth, 0, ordinary={"a"})
    visible = report["by_reference_history"]
    assert visible["present"]["labelled"] == visible["present"]["correct"] == 1
    assert visible["absent"]["labelled"] == 3
    assert visible["absent"]["predicted"] == 2
    assert visible["absent"]["disagreements"] == 1
    assert report["conservative"] == evaluate_local.agreement({"p": "a"}, truth)


def test_coverage_keeps_distinct_populations_and_overlapping_identities():
    rows = pl.DataFrame(
        {
            "pia_icao": ["p", "q", "r", "s", "t", "u"],
            "predicted_icao": ["a", "a", None, None, "b", "c"],
            "in_catalogue": [True, True, True, True, False, False],
            "flight_count": [3, 0, 2, 0, 1, 0],
            "reason": [
                "history",
                "registration",
                "overlap",
                "no_input",
                "history",
                "registration",
            ],
            "accepted": [True, True, False, False, True, True],
            "conservative": [True, False, False, False, True, True],
        }
    )
    identities = pl.DataFrame(
        {"pia_icao": ["p", "r", "t", "u"], "predicted_icao": ["a", "b", "b", "c"]}
    )
    stats = evaluate_local.coverage_by_population(rows, identities)
    cat = stats["catalogue"]
    assert cat["addresses"] == 4 and cat["no_input"] == 1
    assert cat["with_input"] == 3 and cat["fraction_with_input"] == 0.75
    assert cat["accepted"]["distinct_targets"] == 1
    assert cat["accepted"]["coverage"] == 0.5
    assert cat["conservative"]["coverage"] == 0.25
    assert stats["catalogue_with_flights"]["identities"]["coverage"] == 1
    assert stats["catalogue_with_flights"]["accepted"]["matched"] == 1
    assert stats["additional_with_flights"]["addresses"] == 1
    assert stats["all_with_flights"]["identities"]["matched"] == 3
    assert stats["catalogue_plus_flown"]["identities"] == {
        "matched": 3,
        "distinct_targets": 2,
        "unresolved": 2,
        "coverage": 0.6,
        "max_errors_for_99_percent_precision": 0,
    }
    empty = evaluate_local.coverage_by_population(rows.clear(), identities.clear())
    assert empty["catalogue"]["fraction_with_input"] is None
    assert empty["all_with_flights"]["accepted"]["coverage"] is None
    with pytest.raises(ValueError, match="one target"):
        evaluate_local.coverage_by_population(rows, pl.concat([identities] * 2))


def test_unresolved_excludes_overlap_identities_and_uses_the_last_exclusion():
    rows = pl.DataFrame(
        {
            "pia_icao": ["p", "q", "r", "s", "t", "u"],
            "in_catalogue": [True, True, True, True, True, False],
            "flight_count": [3, 0, 2, 4, 1, 12],
            "reason": ["weak", "weak", "overlap", "history", "registration", "weak"],
            "conservative_exclusion": [None, None, None, None, "unconfirmed", None],
            "registration_exclusion": [None, None, None, "disputed", None, None],
        }
    )
    selected = pl.DataFrame({"pia_icao": ["r"]})
    assert evaluate_local.unresolved_by_reason(rows, selected) == {
        "weak": {"addresses": 2, "with_flights": 1, "flight_rows": 3},
        "disputed": {"addresses": 1, "with_flights": 1, "flight_rows": 4},
        "unconfirmed": {"addresses": 1, "with_flights": 1, "flight_rows": 1},
    }
    assert evaluate_local.unresolved_by_reason(rows, rows) == {}


def test_weak_evidence_uses_first_choices_before_looking_at_labels():
    rows = pl.DataFrame(
        {
            "pia_icao": list("pqrtsuvw"),
            "predicted_icao": ["a", "b", "c", "d", "e", "f", None, "g"],
            "in_catalogue": [True, True, True, True, True, False, True, True],
            "flight_count": [1, 0, 1, 1, 1, 1, 1, 1],
            "reason": ["weak_evidence"] * 7 + ["no_candidate"],
            "score": [26, 25, None, 3, 3, 24, 22, 20],
        }
    )
    # "p" was recovered via overlapping observations. "s" wins the tie
    # even though only the second proposal agrees with a reference.
    selected = {"p": "x"}
    labels = {"p": "x", "s": "wrong", "t": "d"}
    first, last = evaluate_local.weak_evidence_sensitivity(rows, selected, labels)
    assert first == {
        "added": 1,
        "catalogue_matches": 2,
        "catalogue_coverage": 2 / 7,
        "additional_comparison": agreement({"s": "e"}, labels),
        "combined_comparison": agreement({"p": "x", "s": "e"}, labels),
        "max_errors_for_99_percent_precision": 0,
    }
    assert last["added"] == 2
    assert last["combined_comparison"]["correct"] == 2
    assert selected == {"p": "x"}
    assert not evaluate_local.weak_evidence_sensitivity(rows.head(3), selected, labels)


def test_substitutes_include_unchanged_errors_and_new_choices():
    before = pl.DataFrame(
        {"pia_icao": ["keep", "change", "withdraw"], "predicted_icao": ["a", "b", "c"]}
    )
    after = pl.DataFrame(
        {"pia_icao": ["keep", "new", "change"], "predicted_icao": ["a", "a", "c"]}
    )
    assert substitution_counts(before, after) == {
        "unchanged": 1,
        "switched": 1,
        "new": 1,
    }


def test_activity_report_weights_rows_separately_and_keeps_zero_flight_aliases():
    frame = pl.DataFrame(
        {
            "flight_count": [0, 1, 2, 9, 10, 29, 30, 99, 100, 1000],
            "accepted": [
                True,
                False,
                False,
                True,
                True,
                False,
                False,
                False,
                True,
                True,
            ],
            "in_catalogue": [True] * 9 + [False],
        }
    )
    report = activity_report(frame)
    assert report["catalogue_flight_rows"] == 280
    assert report["assigned_catalogue_flight_rows"] == 119
    assert report["catalogue_flight_row_coverage"] == 119 / 280
    counts = report["by_flight_count"]
    assert counts["0"] == {"addresses": 1, "assigned": 1}
    assert counts["2-9"] == {"addresses": 2, "assigned": 1}
    assert sum(row["addresses"] for row in counts.values()) == 9
    assert sum(row["assigned"] for row in counts.values()) == 4
    assert activity_report(frame.head(1))["catalogue_flight_row_coverage"] is None


def test_callsign_extraction_filters_ordinary_aircraft_and_counts_repeats(tmp_path):
    path = tmp_path / "year=2026/month=01/day=01/icao_bucket=5/data.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame(
        {"icao": ["a22222"] * 3 + ["a11111"], "callsign": ["N1", "N1", None, "N2"]}
    ).write_parquet(path)
    assert collect_file(path, {"a22222"}).rows(named=True) == [
        {"pia_icao": "a22222", "callsign": "N1", "observations": 2, "day": DAY}
    ]
    pl.DataFrame(
        {
            "icao": ["a22222"] * 3,
            "callsign": ["N1", "N2", "N3"],
            "time": [START - timedelta(seconds=1), START, START + timedelta(days=1)],
        }
    ).write_parquet(path)
    assert collect_file(path, {"a22222"}).rows() == [("a22222", "N2", 1, DAY)]


def test_xml_pairs_must_share_a_tag_and_match_allowlist(tmp_path):
    tag = b'<aircraftDescription registration=" N1 " aircraftAddress="A22222"/>'
    ignored = (
        b'<aircraftDescription aircraftAddress="A22222"/><x registration="N2"/>'
        b'<aircraftDescription aircraftAddress="A11111" registration="N2"/>'
        b'<other aircraftAddress="A22222" registration="N2"/>'
        b'<aircraftDescription aircraftAddress="A22222" registration="N0"/>'
    )
    assert observations(tag + ignored, {"a22222"}) == {("a22222", "N1"): 1}
    folder = tmp_path / "year=2026/month=01/day=01"
    folder.mkdir(parents=True)
    # Split an opening tag across the reader's chunk boundary.
    (folder / "messages-1.log.gz").write_bytes(
        gzip.compress(b" " * ((4 << 20) - 32) + tag + ignored + tag)
    )
    (folder / "messages-2.log.gz").write_bytes(b"not a gzip")
    output = tmp_path / "results"
    scan(tmp_path, output, {"a22222"}, 1)
    assert pl.read_parquet(output / "registrations.parquet").rows() == [
        (DAY, "a22222", "N1", 2)
    ]
    assert len(json.loads((output / "plans.json").read_text())["unreadable"]) == 1


def test_mask_never_leaves_identifiers_on_the_alias():
    flights = [
        flight(
            code,
            2 * k,
            callsign="N1",
            registration="N1",
            ladd=True,
            aircraft_type="TEST",
            aircraft_description="TEST",
            owner="EXAMPLE",
        )
        for code in ["a11111", "a22222", "a33333", "a44444", "a55555"]
        for k in range(25)
    ]
    source = flights_to_flights_df(flights)
    d, answers = mask(source, 5)
    aliases = d.filter("pia")
    assert len(answers) == 5
    assert set(aliases["icao"]) == set(answers["pia_icao"])
    assert not aliases["ladd"].any()
    for column in (
        "registration",
        "callsign",
        "aircraft_type",
        "owner",
        "aircraft_description",
    ):
        assert set(aliases[column]) == {""}
    assert set(d.filter(~pl.col("pia"))["icao"]) == set(answers["real"])
    assert len(d) <= len(source)


def test_service_split_keeps_every_service_leg_and_no_registration():
    names = [
        "N123",
        " abc123 ",
        None,
        "ABC12A",
        "XZZ1",
        "DEF1",
        "ABC",
        "ABCXYZ",
        "NAA2",
    ]
    rows = flights_to_flights_df(
        [
            flight("a11111", 2 * i, callsign=call, ladd=True)
            for i, call in enumerate(names)
        ]
    ).with_columns(registration=pl.lit("N123"))
    masked, labels = split_services(rows, ("ABC", "DEF"))
    assert labels.rows() == [("masked0", "a11111", "two_to_nine_service_flights")]
    assert len(masked) == len(rows)
    aliases = masked.filter("pia")
    assert aliases["callsign"].to_list() == ["ABC123", "ABC12A", "DEF1"]
    assert set(aliases["icao"]) == {"masked0"}
    assert not aliases["ladd"].any()
    assert set(aliases["registration"]) == {""}
    assert masked.filter(~pl.col("pia")).equals(rows[[0, 2, 4, 6, 7, 8]])
    for codes in [(), ("NAA",), ("AB",), ("ABC1",), ("*AB",)]:
        with pytest.raises(ValueError, match="three-letter"):
            split_services(rows, codes)
    for subset in [rows.head(1), rows[[1, 3]], rows.clear()]:
        with pytest.raises(ValueError, match="both addresses"):
            split_services(subset, ("ABC",))


def test_service_benchmark_selects_both_ladd_groups_and_checks_exclusions(tmp_path):
    rows = [
        flight(f"a{i:05d}", 2 * k, category="A2", callsign=call, ladd=i == 2)
        for i, calls in enumerate(
            [["ABC1"], ["OTHER"], ["ABC1", "N123"], ["ABC1"] * 11 + ["XYZ9"]]
        )
        for k, call in enumerate(calls)
    ]
    save(tmp_path, 1, 10, rows)
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    options = {"service_split": ("ABC",), "check_absence": True}
    selection = tmp_path / "services.parquet"
    result = benchmark(prepared, save_selection=selection, **options)
    assert result["ladd"] is None and result["service_split"] == ["ABC"]
    assert result["eligible"] == result["all"]["cases"] == 2
    assert result["one_service_flight"]["cases"] == 1
    assert result["ten_or_more_service_flights"]["cases"] == 1
    strict = benchmark(prepared, conservative=True, missing_percent=(50,), **options)
    assert strict["conservative"]
    assert strict["mixed_absence"]["50"]["missing"]["cases"] == 1
    assert result == benchmark(prepared, selection=selection, **options)
    assert benchmark(prepared, excluded={"a00002"}, **options)["eligible"] == 1
    with pytest.raises(ValueError, match="excluded"):
        benchmark(prepared, selection=selection, excluded={"a00002"}, **options)
    with pytest.raises(ValueError, match="combined"):
        benchmark(prepared, multiple=True, **options)
    report = tmp_path / "service.json"
    report.write_text(json.dumps(result))
    assert pool([(selection, report)], set())["all"] == result["all"]


def test_calendar_allocation_is_disjoint_and_uses_only_days_and_categories():
    def histories(schedules):
        return flights_to_flights_df(
            [
                flight(code, 24 * day, category=category, callsign="N1", ladd=True)
                for code, category, days in schedules
                for day in days
            ]
        )

    observed = histories(
        [
            ("a00001", "A2", [0, 2]),
            ("a00002", "A2", [41, 43]),
            ("a00003", "A3", [98, 100]),
            ("a00004", "B6", [3]),
        ]
    )
    controls = histories(
        [
            (
                f"a1111{k}",
                "A2" if k < 4 else "A3",
                [[0, 2, 49], [4, 41, 43, 60], [3, 98, 100]][k // 2],
            )
            for k in range(6)
        ]
    )
    chosen = select_blocks(controls, observed, 2, 30)
    restricted = select_blocks(
        controls.filter(pl.col("category") == "A2"),
        observed,
        2,
        30,
        categories=("A2",),
    )
    assert restricted.equals(chosen.filter(pl.col("category") == "A2"))
    with pytest.raises(ValueError, match="supported aircraft categories"):
        select_blocks(controls, observed, 2, 30, categories=("A2", "other"))
    with_limits = select_blocks(
        controls, observed, 2, 30, broadcast_days={"a00002": 1, "a00003": 2}
    )
    assert with_limits.drop("broadcast_days").equals(chosen)
    assert with_limits.sort("icao")["broadcast_days"].to_list() == [0, 0, 1, 1, 2, 2]
    assert len(chosen) == chosen["icao"].n_unique() == 6
    assert chosen["start_error_days"].max() == chosen["end_error_days"].max() == 0
    assert chosen["active_error_days"].max() == 0
    assert chosen.equals(
        select_blocks(
            controls.reverse().select("icao", "takeoff_time", "category"),
            observed.reverse().select("icao", "takeoff_time", "category"),
            2,
            30,
        )
    )
    for group in chosen.partition_by("fold"):
        assert sorted(group["position"]) == ["middle", "prefix", "suffix"]
        assert set(group["length"]) == {2}
    masked, answers = split_calendar(controls, chosen)
    assert len(masked) == len(controls)
    hidden = masked.filter("pia")
    assert hidden.height == 12
    assert set(hidden["callsign"]) == {""} and not hidden["ladd"].any()
    assert set(hidden["icao"]) == set(answers["pia_icao"])
    assert set(masked.filter(~pl.col("pia"))["icao"]) == set(controls["icao"])
    # No calendar leaves enough ordinary flights to omit all neighbors.
    assert split_calendar(controls, chosen, skip_neighbors=True)[0].equals(masked)
    with pytest.raises(ValueError, match="distinct"):
        select_blocks(controls, observed, 3, 30)
    with pytest.raises(ValueError, match="Invalid calendar"):
        split_calendar(controls, chosen.with_columns(offset=pl.lit(999)))
    with pytest.raises(ValueError, match="complete block"):
        split_calendar(controls, chosen.with_columns(length=pl.lit(1.5)))


def test_calendar_benchmark_omits_neighbors_and_checks_blocks_before_pooling(tmp_path):
    rows = [flight("a11111", 2 * k, category="A2", callsign="N1") for k in range(8)]
    save(tmp_path, 1, 10, rows)
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    blocks = pl.DataFrame(
        {
            "icao": ["a11111"],
            "total": [8],
            "length": [2],
            "offset": [2],
            "position": ["middle"],
        }
    )
    altered, _ = split_calendar(
        flights_to_flights_df(rows), blocks, skip_neighbors=True
    )
    assert altered.filter(~pl.col("pia"))["takeoff_time"].to_list() == [
        START + timedelta(hours=2 * k) for k in [0, 5, 6, 7]
    ]
    selection, report = tmp_path / "selection.parquet", tmp_path / "result.json"
    blocks.write_parquet(selection)
    options = {"calendar": "skip-neighbors", "selection": selection}
    result = benchmark(prepared, **options)
    assert result["omitted_neighbors"] == 2
    assert (
        benchmark(prepared, calendar="skip-one", selection=selection)[
            "omitted_neighbors"
        ]
        == 1
    )
    assert result["middle"]["cases"] == 1
    assert result["prefix"]["cases"] == result["suffix"]["cases"] == 0
    assert (
        benchmark(prepared, calendar="contiguous", selection=selection)[
            "omitted_neighbors"
        ]
        == 0
    )
    report.write_text(json.dumps(result))
    assert pool([(selection, report)], set())["all"] == result["all"]
    single, _ = split_calendar(flights_to_flights_df(rows), blocks, skip_one=True)
    assert single.filter(~pl.col("pia"))["takeoff_time"].to_list() == [
        START + timedelta(hours=2 * k) for k in [0, 4, 5, 6, 7]
    ]
    with pytest.raises(ValueError, match="one neighbor"):
        split_calendar(
            flights_to_flights_df(rows), blocks, skip_neighbors=True, skip_one=True
        )
    with pytest.raises(ValueError, match="excluded"):
        benchmark(prepared, excluded={"a11111"}, **options)
    with pytest.raises(ValueError, match="already specify"):
        benchmark(prepared, low_activity=True, **options)
    with pytest.raises(ValueError, match="requires calendar blocks"):
        benchmark(prepared, keep_services=True)
    with pytest.raises(ValueError, match="require an aircraft register"):
        benchmark(prepared, use_register=True, **options)
    blocks.with_columns(offset=pl.lit(3)).write_parquet(selection)
    with pytest.raises(ValueError, match="blocks do not match"):
        pool([(selection, report)], set())


def test_calendar_services_do_not_reveal_a_registration():
    legs = flights_to_flights_df(
        [
            flight("a11111", 2 * k, category="A2", callsign=call)
            for k, call in enumerate(("N100", "FLX123", "N101", "FLX456"))
        ]
    )
    blocks = pl.DataFrame(
        {
            "icao": ["a11111"],
            "total": [4],
            "length": [2],
            "offset": [1],
            "position": ["middle"],
        }
    )
    blind, truth = split_calendar(legs, blocks)
    observed, other = split_calendar(legs, blocks, keep_services=True)
    assert truth.equals(other)
    assert blind.filter("pia")["callsign"].to_list() == ["", ""]
    assert observed.filter("pia")["callsign"].to_list() == ["FLX123", ""]
    assert observed.filter(~pl.col("pia")).equals(blind.filter(~pl.col("pia")))


def test_calendar_retains_conflicting_emissions_without_copying_identifiers():
    calls = ["N1", "N2", "N3", "N12345", "ABC123", "N4"]
    legs = flights_to_flights_df(
        [
            flight("a11111", 2 * k, callsign=call, registration="N10")
            for k, call in enumerate(calls)
        ]
    )
    blocks = pl.DataFrame(
        {
            "icao": ["a11111"],
            "total": [6],
            "length": [4],
            "offset": [1],
            "position": ["middle"],
        }
    )
    with pytest.raises(ValueError, match="broadcast_days"):
        split_calendar(legs, blocks, keep_broadcasts=True)
    for invalid in (-1, 1.5, None):
        with pytest.raises(ValueError, match="broadcast_days"):
            split_calendar(
                legs,
                blocks.with_columns(broadcast_days=pl.lit(invalid)),
                keep_broadcasts=True,
            )
    for limit in (0, 1, 3):
        masked, answers = split_calendar(
            legs,
            blocks.with_columns(broadcast_days=pl.lit(limit)),
            keep_broadcasts=True,
        )
        assert masked["callsign"].to_list() == [
            "N1",
            "N2" if limit else "",
            "N3" if limit else "",
            "",
            "",
            "N4",
        ]
        assert set(masked.filter("pia")["registration"]) == {""}
        assert answers["visible_days"].item() == min(limit, 1)
        assert answers["requested_days"].item() == limit


def test_missing_histories_allow_direct_broadcast_answers(tmp_path):
    ids = [n_number_to_icao("N1"), n_number_to_icao("N2")]
    source = [
        flight(code, 24 * k, category="A2", callsign=call)
        for code, call in zip(ids, ["N1", "N3"], strict=True)
        for k in range(5)
    ]
    save(tmp_path, 1, 10, source)
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    selection, report = tmp_path / "selection.parquet", tmp_path / "result.json"
    pl.DataFrame(
        {
            "icao": ids,
            "total": [5, 5],
            "length": [4, 4],
            "offset": [1, 1],
            "position": ["suffix", "suffix"],
            "broadcast_days": [2, 4],
        }
    ).write_parquet(selection)
    with pytest.raises(ValueError, match="requires calendar"):
        benchmark(prepared, keep_broadcasts=True)
    result = benchmark(
        prepared,
        calendar="contiguous",
        selection=selection,
        keep_broadcasts=True,
        check_absence=True,
        missing_percent=(50,),
    )
    stats = result["all"]
    assert stats["requested_days"] == stats["visible_days"] == 6
    assert stats["correct_without_histories"] == 1
    assert stats["wrong_without_histories"] == 1
    assert result["mixed_absence"]["50"]["missing"]["assigned"] == 1
    assert result["by_broadcast_days"]["repeated"] == stats
    report.write_text(json.dumps(result))
    pooled = pool([(selection, report)], set())
    assert pooled["all"] == stats
    assert pooled["by_broadcast_days"]["repeated"]["cases"] == 2
    result["by_broadcast_days"]["one"]["cases"] += 1
    report.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Broadcast groups"):
        pool([(selection, report)], set())


def test_sparse_mask_balances_locations_and_preserves_all_original_legs_once():
    source = flights_to_flights_df(
        [
            flight(f"a{x:05d}", 2 * k, callsign="N1", ladd=True)
            for x in range(9)
            for k in range(20)
        ]
    )
    altered, answers = mask(source, 9, sparse=True)
    for alias, real, mode in answers.iter_rows():
        group = altered.filter(pl.col("icao").is_in([alias, real]))
        assert (
            group["takeoff_time"].to_list()
            == source.filter(pl.col("icao") == real)["takeoff_time"].to_list()
        )
        n = group["pia"].sum()
        low, high = {"one": (1, 1), "two_to_four": (2, 4), "five_to_nine": (5, 9)}[mode]
        assert low <= n <= high
        assert set(group.filter("pia")["callsign"]) == {""}
        assert group["pia"][0] == (alias in {"masked3", "masked4", "masked5"})
        assert group["pia"][-1] == (alias in {"masked0", "masked1", "masked2"})


def test_multiple_addresses_keep_disjoint_parts_of_each_original_history():
    source = flights_to_flights_df(
        [
            flight(f"a{i:05d}", k * 60, ladd=True, callsign="N1", registration="N1")
            for i in range(4)
            for k in range(160)
        ]
    )
    rows, labels = mask(source, 4, multiple=True)
    assert rows.equals(mask(source.reverse(), 4, multiple=True)[0])
    assert set(labels["mode"]) == {"consecutive", "reused", "rapid", "rapid_missing"}
    assert labels["pia_icao"].n_unique() == len(labels)
    hidden = rows.filter("pia")
    assert hidden["ladd"].sum() == 0
    assert set(hidden["callsign"]) == set(hidden["registration"]) == {""}
    assert set(hidden["icao"]) == set(labels["pia_icao"])
    for (real,), group in labels.group_by("real"):
        assert len(group) >= 2
        z = rows.filter(pl.col("icao").is_in([real, *group["pia_icao"]]))
        assert set(z.filter(~pl.col("pia"))["icao"]) == {real}
        assert z["takeoff_time"].n_unique() == len(z)
        mode = group["mode"][0]
        assert (len(z) < 160) == (mode == "rapid_missing")
        if mode == "reused":
            assert z["icao"].rle().len() == 2 * len(group) + 3
    with pytest.raises(ValueError, match="multiple"):
        mask(source, 4, multiple=True, sparse=True)
    with pytest.raises(ValueError, match="20 flights"):
        mask(source.head(10), 1, multiple=True)


def test_label_evidence_requires_a_unique_registration_and_separate_dates():
    one = n_number_to_icao("N1")
    two = n_number_to_icao("N2")
    flights = flights_to_flights_df(
        [
            flight(one, 0, callsign="N1"),
            flight(one, 27, callsign="N1"),
            flight(two, 0, callsign="N1"),
            flight(two, 12, callsign="N1"),
            flight(two, 25, callsign="N1"),
            flight("single", 1, callsign="N1"),
            flight("single", 5, callsign="N1"),
            flight("mixed", 0, callsign="N2"),
            flight("mixed", 25, callsign="N2"),
            flight("mixed", 50, callsign="N1"),
            flight("unnamed", 0, callsign=""),
            flight("unnamed", 24, callsign="FLX12"),
        ]
    )
    report = registration_evidence(flights)
    assert report.equals(registration_evidence(flights.reverse()))
    assert {i: (s, r) for i, s, r in report.rows()} == {
        one: ("repeated_self", one),
        two: ("repeated_other", one),
        "single": ("insufficient", None),
        "mixed": ("mixed", None),
        "unnamed": ("insufficient", None),
    }


def test_repeated_contrary_registrations_do_not_change_benchmark_labels(
    tmp_path, monkeypatch
):
    other = n_number_to_icao("N1")
    codes = [n_number_to_icao(c) for c in ("N2", "N3")]
    source = [
        flight(code, h, callsign="N1", category="A2", ladd=True)
        for code in codes
        for h in (0, 27, 50)
    ]
    save(tmp_path, 1, 10, source)
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    resolve = IdentitySolver.resolve

    def predict(self, *args, **kwargs):
        return resolve(self, *args, **kwargs).with_columns(
            accepted=True, predicted_icao=pl.lit(other), reason=pl.lit("history")
        )

    monkeypatch.setattr(IdentitySolver, "resolve", predict)
    register = tmp_path / "registry.csv"
    pl.DataFrame(
        {
            "registration_number": ["N1", "N2", "N3"],
            "transponder_code_hex": [other, *codes],
            "status": ["Valid Registration"] * 3,
            "download_date": ["2026-01-01"] * 3,
            "aircraft_manufacturer": ["Test"] * 3,
            "aircraft_model": ["Plane"] * 3,
            "serial_number": ["007", "007", "008"],
            "openairframes_id": ["first", "first", "second"],
        }
    ).write_csv(register)
    reports = []
    for i, code in enumerate(codes):
        selection = tmp_path / f"selection{i}.parquet"
        pl.DataFrame({"icao": [code]}).write_parquet(selection)
        result = benchmark(
            prepared,
            low_activity=True,
            selection=selection,
            aircraft_register=register,
            check_absence=True,
        )
        report = tmp_path / f"result{i}.json"
        report.write_text(json.dumps(result))
        reports.append((selection, report))
    combined = pool(reports, set())
    assert combined["all"]["cases"] == combined["all"]["wrong"] == 2
    assert combined["all"]["precision"] == 0
    checked = combined["by_registration_evidence"]["repeated_other"]
    assert checked["wrong"] == checked["agreed_with_other"] == 2
    assert checked["wrong_with_airframe_records"] == 2
    assert checked["wrong_same_airframe"] == 1
    assert combined["all"]["wrong_same_airframe"] == 1
    for condition in ("if_absent", "without_histories"):
        assert combined["all"][f"wrong_{condition}"] == 2
        assert combined["all"][f"with_records_{condition}"] == 2
        assert combined["all"][f"same_airframe_{condition}"] == 1


def test_multiple_benchmark_counts_correlated_errors_by_aircraft(tmp_path, monkeypatch):
    source = [
        flight(f"a{i:05d}", 7 * 24 * h, category="A2", ladd=True)
        for i in range(4)
        for h in range(30)
    ]
    save(tmp_path, 1, 10, source)
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    resolve = IdentitySolver.resolve

    def predict(self, *args, **kwargs):
        rows = resolve(self, *args, **kwargs)
        # Predict all aliases from two aircraft as the same first aircraft.
        chosen = pl.col("pia_icao").str.contains("^masked[01]-")
        ordinary = min(self.seen, default="a00000")
        return rows.with_columns(
            accepted=chosen, predicted_icao=pl.lit(ordinary), reason=pl.lit("history")
        )

    monkeypatch.setattr(IdentitySolver, "resolve", predict)
    selection = tmp_path / "cohort.parquet"
    report = benchmark(
        prepared,
        4,
        multiple=True,
        check_absence=True,
        missing_percent=(50,),
        save_selection=selection,
    )
    assert "iid_lower_95" not in report["all"]
    assert report["all"]["cases"] >= 8
    assert report["all"]["wrong"] == report["all"]["max_wrong_per_aircraft"] >= 2
    targets = report["all"]["aircraft"]
    assert targets["cases"] == 4
    assert targets["assigned"] == targets["wrong_without_histories"] == 2
    assert targets["wrong"] == targets["correct"] == 1
    assert report["by_method"]["history"]["aircraft"]["assigned"] == 2
    assert report["by_registration_evidence"]["insufficient"] == report["all"]
    path = tmp_path / "series.json"
    path.write_text(json.dumps(report))
    assert pool([(selection, path)], set())["all"] == report["all"]
    cohort = tmp_path / "second.parquet"
    ids = [f"b{i:05d}" for i in range(4)]
    pl.DataFrame({"icao": ids}).write_parquet(cohort)
    another = tmp_path / "second.json"
    another.write_text(json.dumps(dict(report, selection_sha256=selection_digest(ids))))
    combined = pool([(selection, path), (cohort, another)], set())
    assert "iid_lower_95" not in combined["all"]
    assert combined["all"]["max_wrong_per_aircraft"] == report["all"]["wrong"]
    assert combined["all"]["aircraft"]["wrong_without_histories"] == 4
    assert combined["all"]["aircraft"]["iid_lower_95"] == lower_bound(2, 4)
    partial = combined["mixed_absence"]["50"]
    assert "iid_lower_95" not in partial["all"]
    assert partial["all"]["aircraft"]["cases"] == 8
    assert partial["present"]["aircraft"]["cases"] == 4
    assert partial["missing"]["aircraft"]["cases"] == 4
    assert partial["missing"]["correct"] == 0
    assert combined["consecutive"]["aircraft"]["assigned"] == 2
    checked = combined["by_registration_evidence"]["insufficient"]
    assert checked["aircraft"] == combined["all"]["aircraft"]
    assert checked["cases"] == combined["all"]["cases"]


def test_low_activity_benchmark_preserves_one_switch_even_with_only_two_flights(
    tmp_path,
):
    counts = [2, 4, 5, 9, 10, 19]
    flights = [
        flight(f"a{i:05d}", 2 * j, category="A2", callsign="TEST1", ladd=True)
        for i, n in enumerate(counts)
        for j in range(n)
    ]
    frame = flights_to_flights_df(flights)
    masked, truth = mask(frame, len(counts), low_activity=True)
    assert truth.group_by("mode").len().sort("mode")["len"].to_list() == [2, 2, 2]
    assert masked.height == len(flights)
    for alias, ordinary in truth.select("pia_icao", "real").iter_rows():
        group = masked.filter(pl.col("icao").is_in([alias, ordinary])).sort(
            "takeoff_time"
        )
        assert group["pia"].n_unique() == 2
        assert group["pia"].rle().len() == 2
        assert set(group.filter("pia")["callsign"]) == {""}
    with pytest.raises(ValueError, match="either"):
        mask(frame, len(counts), sparse=True, low_activity=True)
    with pytest.raises(ValueError, match="2 to 19"):
        mask(frame.head(1), 1, low_activity=True)

    # A one-record aircraft and a busy one remain background candidates.
    flights += [flight("a77777", 0, category="A2", ladd=True)]
    flights += [flight("a88888", h, category="A2", ladd=True) for h in range(20)]
    save(tmp_path, 1, 10, flights)
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    result = benchmark(prepared, len(counts), low_activity=True)
    assert result["eligible"] == result["all"]["cases"] == len(counts)
    assert result["two_to_four_total"]["cases"] == 2
    assert result["five_to_nine_total"]["cases"] == 2
    assert result["ten_to_nineteen_total"]["cases"] == 2
    selection = tmp_path / "held-out.parquet"
    subset = benchmark(prepared, 4, low_activity=True, save_selection=selection)
    assert benchmark(prepared, selection=selection, low_activity=True) == subset
    with pytest.raises(ValueError, match="distinct"):
        benchmark(prepared, 2, selection=selection, low_activity=True)
    excluded = {pl.read_parquet(selection)["icao"][0]}
    with pytest.raises(ValueError, match="excluded"):
        benchmark(prepared, selection=selection, low_activity=True, excluded=excluded)
    pl.DataFrame({"icao": ["a00001", "a00001"]}).write_parquet(selection)
    with pytest.raises(ValueError, match="distinct"):
        benchmark(prepared, selection=selection, low_activity=True)


def test_bounded_batches_never_split_an_aircraft_or_reorder_its_flights(tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    (tmp_path / "manifest.json").write_text("{}")
    rows = pl.DataFrame({"icao": list("abacbdabca"), "id": range(10)})
    rows.write_parquet(parts / "part=0.parquet")
    for limit in (1, 2, 3, 5, 10):
        chunks = list(batches(tmp_path, batch_rows=limit))
        codes = [code for chunk in chunks for code in sorted(set(chunk["icao"]))]
        assert codes == list("abcd")
        assert pl.concat(chunks).sort("id").equals(rows)
        for chunk in chunks:
            assert chunk["id"].is_sorted()
    with pytest.raises(ValueError, match="positive"):
        list(batches(tmp_path, batch_rows=0))


def test_physical_absence_removes_whole_cohort_and_preserves_normal_results(
    tmp_path, monkeypatch
):
    cohort = {"a00001", "a00002"}
    flights = [
        flight(code, 2 * h, category="A2", ladd=True)
        for code in sorted(cohort)
        for h in range(4)
    ]
    save(tmp_path, 1, 10, flights + [flight("a00003", 20, category="A2")])
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    normal = benchmark(prepared, 2, low_activity=True)
    resolve = IdentitySolver.resolve
    seen = []

    def observe(self, *args, **kwargs):
        result = resolve(self, *args, **kwargs)
        seen.append(self.seen.copy())
        if not self.seen & cohort:
            # Simulate a single false match only in the missing-history run.
            result = result.with_columns(accepted=pl.col("pia_icao") == "masked0")
        return result

    monkeypatch.setattr(IdentitySolver, "resolve", observe)
    checked = benchmark(prepared, 2, low_activity=True, check_absence=True)
    assert seen == [{"a00003"}] * 2 + [{"a00003"} | cohort] * 4
    for field in ("all", "independent", "two_to_four_total"):
        assert checked[field].pop("wrong_without_histories") == 1
    for field in ("five_to_nine_total", "ten_to_nineteen_total"):
        assert checked[field].pop("wrong_without_histories") == 0
    unverified = checked["by_registration_evidence"]["insufficient"]
    assert unverified.pop("wrong_without_histories") == 1
    assert checked == normal


def test_partial_absence_introduces_complete_histories_and_keeps_all_aliases(
    tmp_path, monkeypatch
):
    selected = {f"a0000{k}" for k in range(4)}
    flights = [
        flight(code, 2 * h, category="A2", ladd=True)
        for code in sorted(selected)
        for h in range(4)
    ]
    save(tmp_path, 1, 10, flights + [flight("a00004", 20, category="A2")])
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    plain = benchmark(prepared, 4, low_activity=True)
    resolve = IdentitySolver.resolve
    populations = []

    def observe(self, *args, **kwargs):
        rows = resolve(self, *args, **kwargs)
        assert rows.height == len(selected)
        populations.append(self.seen.copy())
        if len(self.seen & selected) < len(selected):
            # Force a wrong address on every missing case.
            rows = rows.with_columns(
                accepted=pl.lit(True), predicted_icao=pl.lit("a00004")
            )
        return rows

    monkeypatch.setattr(IdentitySolver, "resolve", observe)
    selection = tmp_path / "selection.parquet"
    report = benchmark(
        prepared,
        4,
        low_activity=True,
        missing_percent=(25, 75, 50, 25),
        save_selection=selection,
    )
    assert sorted(map(len, populations)) == [2, 3, 4, 5, 5, 5, 5]
    assert populations[0] < populations[1] < populations[2] < populations[3]
    assert all("a00004" in pop for pop in populations)
    assert report["all"] == plain["all"]
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    combined = pool([(selection, path)], set())
    for n in (1, 2, 3):
        trial = combined["mixed_absence"][str(n * 25)]
        assert trial["all"] == recovery(4, 4, 0)
        assert trial["missing"] == recovery(n, n, 0)
        assert trial["present"] == recovery(4 - n, 4 - n, 0)
    report["mixed_absence"]["25"]["missing"]["correct"] = 1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Inconsistent partial absence"):
        pool([(selection, path)], set())
    for percent in (0, 1, 100):
        with pytest.raises(ValueError, match="Cannot withhold"):
            benchmark(prepared, 4, low_activity=True, missing_percent=(percent,))


def test_pool_weights_by_count_and_checks_source_selections(tmp_path):
    def save_group(name, ids, assigned, correct, model="a", absent=True):
        selected = tmp_path / (name + ".parquet")
        output = tmp_path / (name + ".json")
        pl.DataFrame({"icao": ids}).write_parquet(selected)
        observed = recovery(len(ids), assigned, correct)
        observed["wrong_if_absent"] = 1
        if absent:
            observed["wrong_without_histories"] = 0
        output.write_text(
            json.dumps(
                {
                    "prepared": "test",
                    "trace_root": None,
                    "model_sha256": [model],
                    "signatures": None,
                    "altitudes": None,
                    "lower_altitudes": None,
                    "selection_sha256": selection_digest(list(reversed(ids))),
                    "by_method": {"history": recovery(assigned, assigned, correct)},
                    "all": observed,
                }
            )
        )
        return selected, output

    a = save_group("large", ["a", "b", "c", "d"], 3, 3)
    b = save_group("small", ["e"], 1, 0)
    summary = pool([a, b], set())
    assert summary["all"] == {
        **recovery(5, 4, 3),
        "coverage": 4 / 5,
        "wrong_if_absent": 2,
        "wrong_without_histories": 0,
    }
    assert summary["by_method"]["history"]["precision"] == 3 / 4
    assert summary["all"]["iid_lower_95"] == lower_bound(3, 4)
    with pytest.raises(ValueError, match="overlapping"):
        pool([a, a], set())
    with pytest.raises(ValueError, match="overlapping"):
        pool([a, b], {"b"})
    with pytest.raises(ValueError, match="measurement or model"):
        pool([a, save_group("weights", ["f"], 0, 0, model="b")], set())
    strict = save_group("strict", ["i"], 0, 0)
    values = json.loads(strict[1].read_text())
    strict[1].write_text(json.dumps({**values, "conservative": True}))
    with pytest.raises(ValueError, match="measurement or model"):
        pool([a, strict], set())
    strict[1].write_text(json.dumps({**values, "reject_registration_conflicts": True}))
    with pytest.raises(ValueError, match="measurement or model"):
        pool([a, strict], set())
    with pytest.raises(ValueError, match="wrong_without_histories"):
        pool([a, save_group("normal", ["g"], 0, 0, absent=False)], set())
    pl.DataFrame({"icao": ["h"]}).write_parquet(b[0])
    with pytest.raises(ValueError, match="does not match"):
        pool([a, b], set())


def test_optional_trace_data_is_aggregated_per_day_and_survives_round_trip(tmp_path):
    path = tmp_path / "trace.json"
    assert daily_profile(path) is None
    for contents in [b"corrupt", b"[]", b'{"trace": null}', b'{"trace":[]}']:
        path.write_bytes(gzip.compress(contents))
        assert daily_profile(path) is None
    rows = [[0, 1, 2, "ground", 0, 0, 0, 0, None]]
    for code in (2, 1, 2):
        rows.append(
            [0, 1, 2, 5000, 150, 0, 0, 0, {"sda": 2, "nac_v": code, "nav_qnh": 1024}]
        )
    path.write_bytes(gzip.compress(json.dumps({"trace": rows}).encode()))
    sample = daily_profile(path)
    assert sample == Profile(None, 2, 2, False, True, 150, 5000)
    other = Profile(1, 2, 1, False, False, 220, 4000)
    merged = combine_profiles([sample, other, other])
    assert merged == Profile(1, 2, 1, False, True, 220, 5000)
    assert combine_profiles([]) is None
    assert compatibility(merged, None) == 0
    assert compatibility(other, merged) < compatibility(merged, merged)
    destination = tmp_path / "profiles.parquet"
    write_profiles({"a": merged}, destination)
    assert read_profiles(destination) == {"a": merged}


def test_one_outlier_does_not_set_the_equipment_profile(tmp_path):
    path = tmp_path / "trace.json"
    good = [0, 1, 2, 25000, 300, 0, 0, 0, {"sda": 2}]
    bad = [1, 1, 2, 91000, 2400, 0, 0, 0, None]
    for rows in ([bad, *([good] * 300)], [*([good] * 300), bad]):
        path.write_bytes(gzip.compress(json.dumps({"trace": rows}).encode()))
        assert daily_profile(path) == Profile(None, 2, None, False, False, 300, 25000)


def test_single_measurement_in_an_otherwise_missing_series_is_ignored(tmp_path):
    path = tmp_path / "trace.json"
    rows = [[i, 1, 2, None, 180, 0, 0, 0, {"sda": 2}] for i in range(100)]
    rows[17][3] = 30000
    path.write_bytes(gzip.compress(json.dumps({"trace": rows}).encode()))
    assert daily_profile(path) == Profile(None, 2, None, False, False, 180, 0)


def test_public_entry_points_use_all_local_legs_and_only_the_requested_days(tmp_path):
    from pia.main import main, run_pia_algorithm

    flights = [
        flight("a11111", 0),
        flight("a22222", 2, pia=True, callsign="N1A"),
        flight("a22222", 4),
    ]
    save(tmp_path, 1, 10, flights)
    save(tmp_path, 2, 10, [flight("a22222", 25, pia=True, callsign="N1B")])
    expected = {f: "a00002" for f in flights[1:]}
    assert main(DAY, DAY + timedelta(days=1), flight_root=tmp_path) == expected
    assert main(DAY, DAY + timedelta(days=2), flight_root=tmp_path) == {}
    assert run_pia_algorithm(flights_to_flights_df(flights))[0] == expected
    policy = Policy(conservative=True)
    assert main(DAY, DAY + timedelta(days=1), flight_root=tmp_path, policy=policy) == {}
    selected, diagnostics = run_pia_algorithm(
        flights_to_flights_df(flights), policy=policy
    )
    assert selected == {}
    assert diagnostics["reason"].to_list() == ["unconfirmed_callsign"]
    with pytest.raises(ValueError, match="precede"):
        main(DAY, DAY, flight_root=tmp_path)
    with pytest.raises(ValueError, match="No local"):
        main(DAY, DAY + timedelta(days=1), flight_root=tmp_path / "missing")


def test_readers_cannot_silently_omit_a_prepared_partition(tmp_path):
    save(tmp_path, 1, 10, [flight("a11111", 1), flight("a22222", 2)])
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    next((prepared / "parts").glob("*.parquet")).unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        list(batches(prepared))
    with pytest.raises(ValueError, match="Incomplete"):
        profile_requests(prepared, {"a11111"}, {DAY})
    selection = tmp_path / "cohort.parquet"
    with pytest.raises(ValueError, match="Incomplete"):
        benchmark(prepared, 1, save_selection=selection)
    assert not selection.exists()
    pl.DataFrame({"icao": ["a11111"]}).write_parquet(selection)
    with pytest.raises(ValueError, match="Incomplete"):
        validate(prepared, selection)
    with pytest.raises(ValueError, match="Incomplete"):
        audit_intervals(
            prepared,
            pl.DataFrame(
                {
                    "pia_icao": ["a11111"],
                    "predicted_icao": ["a22222"],
                    "accepted": [True],
                }
            ),
        )


def test_withheld_plan_comparison_excludes_ambiguous_self_and_rejected(tmp_path):
    from scripts.pia.evaluate_local import compare_plans

    plans = pl.DataFrame(
        {
            "pia_icao": ["p", "q", "r", "r", "s", "t", "u"],
            "registration": ["N1", "N1A", "N1", "N1A", "N12345", "N1AA", "N1AB"],
        }
    )
    result = pl.DataFrame(
        {
            "pia_icao": ["p", "q", "s", "a00003"],
            "predicted_icao": ["a00001", "a00002", "a00004", None],
            "reason": ["history", "weak_evidence", "registration", "no_candidate"],
            "accepted": [True, False, True, False],
        }
    )
    comparison = compare_plans(result, plans, set("pqrstu"))
    assert comparison["ambiguous"] == 1
    assert comparison["all"] == agreement(
        {"p": "a00001"}, {"p": "a00001", "q": "a00002", "u": "a00004"}
    )
    assert comparison["history_outside_existing_labels"] == comparison["all"]
    inferred = plans.with_columns(via_route=pl.lit(True))
    assert compare_plans(result, inferred, set("pqrstu"))["all"]["labelled"] == 0
    with pytest.raises(ValueError, match="agreement"):
        evaluate(tmp_path, tmp_path, plans=tmp_path, check_plans=tmp_path)


def test_blind_control_uses_only_observed_unambiguous_cases_and_keeps_original_solve():
    aliases = [flight("p", 2, pia=True), flight("q", 60, pia=True)]
    anchors = [
        replace(flight("a00001", 0, ladd=True), landing_airport_ident="AAA"),
        replace(flight("a00001", 4, ladd=True), takeoff_airport_ident="BBB"),
    ]
    solver = IdentitySolver(flights_to_flights_df(aliases))
    solver.add_batch(flights_to_flights_df(anchors))
    original = solver.resolve()
    plans = pl.DataFrame(
        {
            "pia_icao": ["p", "q", "q", "unseen"],
            "registration": ["N1", "N1A", "N1B", "N1"],
        }
    )
    catalogue = {"p", "q", "unseen"}
    controls = blind_controls(solver, original, {}, catalogue, plans)
    assert controls["original"] == agreement({"p": "a00001"}, {"p": "a00001"})
    assert controls["excluded_conflicting_or_invalid"] == 1
    assert controls["references_with_anchor_flights"] == 1
    assert controls["accepted_with_reference_forbidden"] == 0
    different = plans.with_columns(pl.lit("N1C").alias("registration"))
    other = blind_controls(solver, original, {}, {"p"}, different)
    assert other["original"]["disagreements"] == 1
    assert other["references_with_anchor_flights"] == 0
    assert other["accepted_with_reference_forbidden"] == 1
    assert solver.resolve().equals(original)


@pytest.mark.parametrize("service", [False, True])
def test_blind_absence_rescans_without_reference_aircraft(
    tmp_path, monkeypatch, service
):
    raw = tmp_path / "flights"
    alias = "a22222"
    catalogue = tmp_path / "catalogue.csv"
    pl.DataFrame({"icao": [alias]}).write_csv(catalogue)
    monkeypatch.setattr(evaluate_local, "CATALOGUE", catalogue)
    save(
        raw,
        1,
        10,
        [
            replace(flight("a00001", 0, ladd=True), landing_airport_ident="AAA"),
            flight(alias, 2, pia=True, callsign="N1A"),
            replace(flight("a00001", 4, ladd=True), takeoff_airport_ident="BBB"),
            flight("a00002", 2),
            flight("a00001", 26),
        ],
    )
    prepared = tmp_path / "prepared"
    prepare(flight_paths(raw, None, None), prepared, {alias})
    check = tmp_path / "check.parquet"
    pl.DataFrame(
        {"pia_icao": [alias], "day": [DAY], "registration": ["N1"]}
    ).write_parquet(check)
    output = tmp_path / "report"
    broadcasts = tmp_path / "broadcasts.parquet"
    pl.DataFrame(
        {"pia_icao": [alias, alias], "day": [DAY, DAY], "callsign": ["XYZ83", "N1A"]}
    ).write_parquet(broadcasts)
    with pytest.raises(ValueError, match="callsign-hidden"):
        evaluate(prepared, output, check_absence=True)
    result = evaluate(
        prepared,
        output,
        check_plans=check,
        hide_callsigns=not service,
        service_callsigns_only=service,
        check_callsigns=broadcasts,
        as_of=DAY,
        check_absence=True,
        skip_sensitivity=True,
    )
    assert result["blind_controls"]["without_reference_histories"] == {
        "labelled": 1,
        "targets_removed": 1,
        "flight_rows_removed": 2,
        "assigned": 0,
        "by_method": {},
        "compared_to_original": {"unchanged": 0, "switched": 0, "new": 0},
    }
    assert result["flight_rows"] == 4
    assert result["ordinary_icaos"] == 2
    assert result["service_callsigns_only"] is service
    assert result["pia_callsigns_hidden"] is not service
    assert result["withheld_callsigns"]["all"]["disagreements"] == 1
    assert result["withheld_combined"]["excluded_conflicting_or_invalid"] == 1
    assert result["withheld_combined"]["addresses"]["labelled"] == 0
    assert result["withheld_combined"]["accepted_with_reference_forbidden"] == 0
    assert result["withheld_combined"]["without_reference_histories"]["labelled"] == 0
    assert "comparison_including_broadcasts" not in result
    strict = result["conservative_selection"]
    assert strict["distinct_targets"] == 1
    assert strict["reference_comparison"]["correct"] == 1
    assert strict["withheld_combined"]["labelled"] == 0
    assert "comparison_including_broadcasts" not in strict
    # The held-out broadcast disagrees. The filter must not see it.
    assert result["uncontested_identities"]["catalogue_matches"] == 1
    activity = result["uncontested_identities"]["activity"]
    assert activity["catalogue_flight_rows"] == 1
    assert activity["assigned_catalogue_flight_rows"] == 1
    assert activity["by_flight_count"]["1"] == {"addresses": 1, "assigned": 1}
    assert result["uncontested_identities"]["registered_serials"] == {
        "unknown": 1,
        "multiple": 0,
        "targets_with_multiple": 0,
        "timelines_with_multiple": 0,
    }
    details = result["uncontested_identities"]["expanded_reference_detail"]
    assert sum(m["assigned"] for m in details["by_method"].values()) == 1
    assert result["uncontested_identities"]["catalogue_exclusions"] == {}
    assert pl.read_csv(output / "uncontested.csv")["predicted_icao"].to_list() == [
        "a00001"
    ]
    assert result["blind_controls"]["original"]["correct"] == 1
    assert pl.read_csv(output / "accepted.csv")["predicted_icao"].to_list() == [
        "a00001"
    ]
    full = evaluate(
        prepared,
        output,
        plans=check,
        callsigns=broadcasts,
        as_of=DAY,
        skip_sensitivity=True,
    )
    assert "withheld_combined" not in full
    assert "withheld_combined" not in full["conservative_selection"]
    assert (
        full["conservative_selection"]["comparison_including_broadcasts"]["labelled"]
        == 0
    )
    assert (
        full["comparison_including_broadcasts"]["excluded_conflicting_or_invalid"] == 1
    )
    assert (
        full["reference_comparison"]["by_reference_history"]["present"]["labelled"] == 1
    )


def test_combined_absence_adds_targets_only_in_the_combined_control(
    tmp_path, monkeypatch
):
    raw = tmp_path / "flights"
    first, second = "a22222", "a33333"
    catalogue = tmp_path / "catalogue.csv"
    pl.DataFrame({"icao": [first, second]}).write_csv(catalogue)
    monkeypatch.setattr(evaluate_local, "CATALOGUE", catalogue)
    save(
        raw,
        1,
        10,
        [
            flight("a00001", 0),
            flight("a00002", 1),
            flight(first, 2, pia=True),
            flight(second, 3, pia=True, callsign="N1A"),
            flight("a00002", 4),
        ],
    )
    prepared = tmp_path / "prepared"
    prepare(flight_paths(raw, None, None), prepared, {first, second})
    plans = tmp_path / "check.parquet"
    pl.DataFrame({"pia_icao": [first], "registration": ["N1"]}).write_parquet(plans)
    result = evaluate(
        prepared,
        tmp_path / "report",
        check_plans=plans,
        hide_callsigns=True,
        check_absence=True,
        skip_sensitivity=True,
    )
    original = result["blind_controls"]["without_reference_histories"]
    combined = result["withheld_combined"]["without_reference_histories"]
    assert original["labelled"] == original["targets_removed"] == 1
    assert original["flight_rows_removed"] == 1
    assert combined["labelled"] == combined["targets_removed"] == 2
    assert combined["flight_rows_removed"] == 3
    assert combined["assigned"] == 0


def test_masked_traces_never_use_the_same_day_for_both_sides(tmp_path):
    from pia.profile_samples import sample_profiles
    from scripts.pia.masked_benchmark import masked_requests

    flights = flights_to_flights_df(
        [
            flight("a11111", 1),
            flight("masked", 4, pia=True),
            flight("a11111", 25),
            flight("masked", 52, pia=True),
        ]
    )
    dates = {DAY + timedelta(days=i) for i in range(3)}
    requests = masked_requests(
        flights, {"masked": "a11111"}, {"a11111", "masked"}, dates
    )
    assert requests.rows() == [
        (DAY + timedelta(days=1), "a11111", "a11111"),
        (DAY + timedelta(days=2), "masked", "a11111"),
    ]
    for d in [1, 2, 3]:
        path = (
            tmp_path
            / f"year=2026/month=01/day={d:02d}/traces/11/trace_full_a11111.json"
        )
        path.parent.mkdir(parents=True)
        rows = [[0, 1, 2, 5000, 150, 0, 0, 0, {"sda": d}]]
        path.write_bytes(gzip.compress(json.dumps({"trace": rows}).encode()))
    profiles = sample_profiles(requests, tmp_path)
    assert profiles["a11111"].sda == 2
    assert profiles["masked"].sda == 3
    cache = tmp_path / "samples.parquet"
    assert sample_profiles(requests.head(1), tmp_path, cache) == {
        "a11111": profiles["a11111"]
    }
    assert sample_profiles(requests, tmp_path, cache) == profiles
    assert len(pl.read_parquet(cache)) == 2
    # The same cache can supply several masks. Each assignment only sees
    # the appropriate days, even when switching to a different alias.
    masked = requests.tail(1).with_columns(icao=pl.lit("different"))
    assert sample_profiles(masked, tmp_path, cache) == {"different": profiles["masked"]}
    with pytest.raises(ValueError, match="another source"):
        sample_profiles(requests, tmp_path / "other", cache)


def test_cached_trace_days_skip_directory_checks_and_retry_misses(
    tmp_path, monkeypatch
):
    from pia.profile_samples import sample_profiles, trace_dates

    cache = tmp_path / "samples.parquet"
    month = tmp_path / "year=2026/month=01"
    for d in (1, 2, 3):
        (month / f"day={d:02d}/traces/11").mkdir(parents=True)
    rows = [[0, 1, 2, 5000, 150, 0, 0, 0, {"sda": 2}]]
    file = month / "day=02/traces/11/trace_full_a11111.json"
    file.write_bytes(gzip.compress(json.dumps({"trace": rows}).encode()))
    dates = {DAY + timedelta(days=i) for i in range(3)}
    requests = pl.DataFrame({"day": sorted(dates), "icao": ["a11111"] * 3})
    sample_profiles(requests, tmp_path, cache)
    assert trace_dates(tmp_path) == dates
    with pytest.raises(ValueError, match="another source"):
        trace_dates(tmp_path / "other", cache)
    (month / "day=04").mkdir()
    (month / "day=05.tmp").mkdir()
    checks = []
    is_dir = Path.is_dir

    def check(path):
        if path.name == "traces":
            checks.append(path.parent.name)
        return is_dir(path)

    monkeypatch.setattr(Path, "is_dir", check)
    assert trace_dates(tmp_path, cache) == dates
    assert sorted(checks) == ["day=01", "day=03", "day=04"]
    (month / "day=04/traces").mkdir()
    assert trace_dates(tmp_path, cache) == dates | {DAY + timedelta(days=3)}


def test_profiles_respect_overnight_flights_and_cutoffs(tmp_path):
    from scripts.pia.masked_benchmark import masked_requests

    overnight = flight("a11111", 23)
    overnight.landing_time += timedelta(hours=1)
    flights = flights_to_flights_df([overnight, flight("masked", 30, pia=True)])
    dates = {DAY, DAY + timedelta(days=1)}
    requests = masked_requests(
        flights, {"masked": "a11111"}, {"a11111", "masked"}, dates
    )
    assert requests.rows() == [(DAY, "a11111", "a11111")]
    save(tmp_path, 1, 10, [overnight, flight("a22222", 20, pia=True)])
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    selected = profile_requests(prepared, {"a11111", "a22222"}, dates, as_of=DAY)
    assert selected.rows() == [(DAY, "a22222")]
    assert profile_requests(
        prepared, {"a11111", "a22222"}, dates, since=DAY + timedelta(days=1)
    ).is_empty()


def test_plan_checkpoints_reuse_only_complete_unchanged_days(tmp_path, capsys):
    day = tmp_path / "year=2026/month=01/day=01"
    day.mkdir(parents=True)
    log = day / "messages-1.log.gz"
    tag = b'<aircraftDescription registration="N1" aircraftAddress="A22222"/>'
    log.write_bytes(gzip.compress(tag))
    output = tmp_path / "results"
    scan(tmp_path, output, {"a22222"}, 1, resume=True)
    assert "reused" not in capsys.readouterr().out
    scan(tmp_path, output, {"a22222"}, 1, resume=True)
    assert "reused" in capsys.readouterr().out
    log.write_bytes(gzip.compress(tag * 2))
    scan(tmp_path, output, {"a22222"}, 1, resume=True)
    assert "reused" not in capsys.readouterr().out
    assert pl.read_parquet(output / "registrations.parquet")["observations"].item() == 2
    scan(tmp_path, output, {"a11111"}, 1, resume=True)
    assert pl.read_parquet(output / "registrations.parquet").is_empty()
    log.write_bytes(b"not a gzip")
    with pytest.raises(ValueError, match="No readable"):
        scan(tmp_path, output, {"a11111"}, 1, resume=True)


def test_calendar_separates_missing_files_from_empty_dates(tmp_path):
    # One ordinary-only date, one missing file, one file filtered out and
    # a final PIA-only date. Neither part alone covers all departures.
    save(tmp_path, 1, 10, [flight("a11111", 0)])
    save(tmp_path, 3, 10, [flight("c11111", 48)])
    save(tmp_path, 4, 10, [flight("a22222", 73, pia=True)])
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    result = evaluate(prepared, tmp_path / "answers", skip_sensitivity=True)
    assert result["flight_cache"]["days"] == 3
    assert result["flight_calendar"] == {
        "departure_dates": 2,
        "first_departure": "2026-01-01",
        "last_departure": "2026-01-04",
        "file_dates_in_window": 3,
        "missing_files_in_window": ["2026-01-02"],
        "file_dates_without_departures": ["2026-01-03"],
        "departure_dates_without_file": [],
    }


def test_calendar_handles_offset_partitions_and_an_empty_window():
    manifest = {
        "first": "2026-01-01",
        "last": "2026-01-03",
        "missing_days": ["2026-01-02"],
    }
    calendar = evaluate_local.flight_calendar(
        {date(2026, 1, 2)}, manifest, since=date(2026, 1, 2)
    )
    assert calendar["file_dates_in_window"] == 1
    assert calendar["departure_dates_without_file"] == ["2026-01-02"]
    assert calendar["file_dates_without_departures"] == ["2026-01-03"]
    empty = evaluate_local.flight_calendar(set(), manifest, as_of=date(2025, 12, 31))
    assert empty["departure_dates"] == empty["file_dates_in_window"] == 0
    assert empty["first_departure"] is empty["last_departure"] is None
    assert empty["missing_files_in_window"] == []


def test_date_cutoff_applies_to_flights_and_secondary_observations(tmp_path):
    save(tmp_path, 1, 10, [flight("a11111", 0), flight("a22222", 2, pia=True)])
    save(tmp_path, 2, 10, [flight("a33333", 27, pia=True)])
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    extra = pl.DataFrame(
        {
            "pia_icao": ["a22222", "a22222"],
            "callsign": ["N1", "N1A"],
            "day": [DAY, DAY + timedelta(days=1)],
        }
    )
    path = tmp_path / "callsigns.parquet"
    extra.write_parquet(path)
    output = tmp_path / "report"
    metrics = evaluate(prepared, output, callsigns=path, as_of=DAY)
    assert metrics["flight_rows"] == 2
    assert metrics["flight_calendar"]["departure_dates"] == 1
    assert metrics["flight_calendar"]["file_dates_in_window"] == 1
    assert metrics["flight_calendar"]["file_dates_without_departures"] == []
    assert pl.read_csv(output / "accepted.csv")["predicted_icao"].to_list() == [
        "a00001"
    ]
    extra.drop("day").write_parquet(path)
    with pytest.raises(ValueError, match="day column"):
        evaluate(prepared, output, callsigns=path, as_of=DAY)
    with pytest.raises(ValueError, match="profiles have no dates"):
        evaluate(prepared, output, profiles=path, as_of=DAY)


def test_bounded_start_excludes_prior_flights_and_registrations(tmp_path):
    tomorrow = DAY + timedelta(days=1)
    save(
        tmp_path,
        1,
        10,
        [
            flight("a11111", 0),
            flight("a22222", 0, pia=True, callsign="N1"),
            flight("a33333", 23, pia=True),
        ],
    )
    save(
        tmp_path,
        2,
        10,
        [
            flight("a11111", 25),
            flight("a22222", 26, pia=True),
        ],
    )
    save(tmp_path, 3, 10, [flight("a33333", 51, pia=True)])
    prepared = tmp_path / "prepared"
    prepare(flight_paths(tmp_path, None, None), prepared, set())
    source = tmp_path / "reports.parquet"
    reports = pl.DataFrame(
        {
            "pia_icao": ["a22222"] * 3,
            "registration": ["N1", "N1A", "N1B"],
            "day": [DAY, tomorrow, tomorrow + timedelta(days=1)],
        }
    )
    reports.write_parquet(source)
    out = tmp_path / "inside"
    metrics = evaluate(prepared, out, plans=source, since=tomorrow, as_of=tomorrow)
    assert metrics["since"] == metrics["as_of"] == str(tomorrow)
    assert metrics["flight_rows"] == 2
    assert metrics["interval_audit"]["targets_with_cross_address_overlap"] == 0
    assert pl.read_csv(out / "accepted.csv")["predicted_icao"].to_list() == [
        n_number_to_icao("N1A")
    ]
    reports.with_columns(via_route=pl.lit(True)).write_parquet(source)
    with pytest.raises(ValueError, match="route matches"):
        evaluate(prepared, out, plans=source, since=tomorrow)
    with pytest.raises(ValueError, match="filing link"):
        evaluate(prepared, out, filing_links=source, since=tomorrow)
    with pytest.raises(ValueError, match="profiles have no dates"):
        evaluate(prepared, out, profiles=source, since=tomorrow)


def test_evaluation_before_first_trace_keeps_flight_evidence(tmp_path):
    raw = tmp_path / "raw"
    prepared = tmp_path / "prepared"
    output = tmp_path / "report"
    save(raw, 1, 10, [flight("a22222", 2, pia=True, callsign="N1")])
    prepare(flight_paths(raw, None, None), prepared, set())
    traces = tmp_path / "traces"
    (traces / "year=2026/month=01/day=02/traces").mkdir(parents=True)

    # Reusing an output directory must not leave a later profile in place.
    output.mkdir()
    path = output / "profiles.parquet"
    write_profiles({"a22222": Profile(1, 2, 1, False, False, 220, 4000)}, path)
    metrics = evaluate(prepared, output, trace_root=traces, as_of=DAY)
    assert metrics["profiles"] == 0
    assert read_profiles(path) == {}
    assert pl.read_csv(output / "accepted.csv")["predicted_icao"].to_list() == [
        "a00001"
    ]


def test_inventory_separates_records_and_rejects_contradictions(tmp_path):
    raw, prepared = tmp_path / "raw", tmp_path / "prepared"
    save(
        raw,
        1,
        10,
        [
            flight("a00001", 0, category="A3"),
            flight("a11111", 4, pia=True),
            flight("a22222", 4, pia=True),
            flight("a33333", 0, pia=True),
            flight("a44444", 6, pia=True, category="A1"),
            flight("a55555", 8, pia=True, category="A3"),
        ],
    )
    prepare(flight_paths(raw, None, None), prepared, set())
    codes = [
        f"a{i}"
        for i in (
            "11111",
            "22222",
            "33333",
            "44444",
            "55555",
            "66666",
            "77777",
            "88888",
        )
    ]
    decisions = pl.DataFrame(
        {
            "pia_icao": codes,
            "predicted_icao": ["a00001"] + [None] * 7,
            "in_catalogue": [True] * 8,
            "accepted": [True] + [False] * 7,
            "reason": [
                "history",
                "no_candidate",
                "ambiguous",
                "weak_evidence",
                "ambiguous",
                "no_input",
                "no_input",
                "conflicting_sources",
            ],
            "registration_candidates": [0] * 5 + [None, None, 1],
        }
    )
    records = {i: {"a00001": {"groundcontrol"}} for i in codes}
    records["a11111"] = {"a00003": {"groundcontrol"}}
    records["a77777"]["a00002"] = {"archived_broadcast"}
    inventory, summary = supplement(prepared, decisions, records)
    assert decisions.filter("accepted").height == summary["unseeded_predictions"] == 1
    assert summary["added_prior_records"] == 2
    assert summary["records_without_alias_flights"] == 1
    assert summary["rejected_incompatible_records"] == 3
    assert summary["predictions_conflicting_with_prior_records"] == 1
    assert inventory["pia_icao"].to_list() == ["a11111", "a55555", "a66666"]
    assert inventory["predicted_icao"].to_list() == ["a00001"] * 3
    assert inventory["source"].to_list() == ["solver", "groundcontrol", "groundcontrol"]
    assert summary["interval_audit"]["targets_with_cross_address_overlap"] == 0
    assert supplement(prepared, decisions, {})[1]["inventory"] == 1


def test_inventory_requires_agreement_with_a_provisional_history(tmp_path):
    raw, prepared = tmp_path / "raw", tmp_path / "prepared"
    save(raw, 1, 10, [flight("a00001", 0), flight("a11111", 2, pia=True)])
    prepare(flight_paths(raw, None, None), prepared, set())
    decisions = pl.DataFrame(
        {
            "pia_icao": ["a11111"],
            "predicted_icao": ["a00001"],
            "reason": ["uncertain_history"],
            "accepted": [False],
            "registration_candidates": [0],
            "in_catalogue": [True],
        }
    )
    for target, expected in (("a00001", 1), ("a00002", 0)):
        inventory, summary = supplement(
            prepared, decisions, {"a11111": {target: {"groundcontrol"}}}
        )
        assert len(inventory) == summary["added_prior_records"] == expected
        assert summary["unseeded_predictions"] == 0
    assert not decisions["accepted"].item()


def test_inventory_checks_compatibility_separately_from_flight_number_evidence(
    tmp_path,
):
    raw, prepared = tmp_path / "raw", tmp_path / "prepared"
    flights = [
        flight(code, start + 2 * j, pia=is_pia, callsign=f"ABC{100 + j}", category="A2")
        for code, start, is_pia in [("a00001", 0, False), ("a22222", 32, True)]
        for j in range(4)
    ]
    real, alias = histories(prepare_history(flights_to_flights_df(flights)))
    assert compare(alias, real) is None
    save(raw, 1, 10, flights)
    prepare(flight_paths(raw, None, None), prepared, set())
    decisions = pl.DataFrame(
        {
            "pia_icao": ["a22222"],
            "predicted_icao": [None],
            "in_catalogue": [True],
            "accepted": [False],
            "reason": ["no_candidate"],
            "registration_candidates": [0],
        }
    )
    records = {"a22222": {"a00001": {"archived_broadcast"}}}
    inventory, summary = supplement(prepared, decisions, records)
    assert summary["unseeded_predictions"] == 0
    assert summary["added_prior_records"] == 1
    assert inventory["source"].to_list() == ["archived_broadcast"]
