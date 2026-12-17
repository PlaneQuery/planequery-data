"""Offline fixtures for the exact inputs consumed by the local benchmark."""

import gzip
import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from flights.flight_type import Flight, flights_to_flights_df
from pia.equipment import Profile, combine_profiles, compatibility, daily_profile
from pia.history import compare, histories, prepare_history
from pia.solver import IdentitySolver
from scripts.pia.evaluate_local import (
    CATALOGUE,
    activity_report,
    agreement,
    audit_intervals,
    batches,
    blind_controls,
    evaluate,
    flight_paths,
    prepare,
    profile_requests,
    read_profiles,
    write_profiles,
)
from scripts.pia.local_inventory import supplement
from scripts.pia.masked_benchmark import benchmark, mask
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


def test_selects_highest_numeric_version_and_preserves_gaps(tmp_path):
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
    chosen = profile_requests(prepared, {"a22222", "a33333"}, {DAY})
    assert sorted(chosen["icao"]) == ["a22222", "a33333"]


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
    accepted = pl.read_csv(output / "diagnostics.csv", infer_schema_length=None).filter(
        "accepted"
    )
    assert accepted.select("flight_count", "anchor_observed").row(0) == (1, False)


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
        "recovered": 1 / 3,
    }
    assert agreement({}, {"p": "r"})["agreement"] is None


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


def test_masked_traces_never_use_the_same_day_for_both_sides(tmp_path):
    from scripts.pia.evaluate_local import sample_profiles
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
    assert pl.read_csv(output / "accepted.csv")["predicted_icao"].to_list() == [
        "a00001"
    ]
    extra.drop("day").write_parquet(path)
    with pytest.raises(ValueError, match="day column"):
        evaluate(prepared, output, callsigns=path, as_of=DAY)
    with pytest.raises(ValueError, match="profiles have no dates"):
        evaluate(prepared, output, profiles=path, as_of=DAY)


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
