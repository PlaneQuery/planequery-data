import json
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from data_engineering.adsb.partitions import icao_bucket
from scripts.pia import audit_positions as audit

START = datetime(2025, 1, 1, 12, tzinfo=UTC)
DAY = START.date()


def positions(*points):
    return pl.DataFrame(
        [
            (i, START + timedelta(seconds=seconds), 0.0, longitude)
            for i, seconds, longitude in points
        ],
        schema=["icao", "time", "lat", "lon"],
        orient="row",
    )


def test_crossings_include_sibling_aliases_and_respect_scope_and_utc():
    source = positions(
        ("p", 0, 179.9),
        ("p", 0, 179.9),
        ("q", 1, -179.9),
        ("q", 2, 140.0),
        ("p", 32, 179.9),
        ("q", 65, 140.0),
        ("j", 0, 100.0),
        ("a", 0, float("nan")),
        ("a", 86400, 0.0),
    )
    mapping = {"p": "a", "q": "a", "j": "a"}
    scoped = audit.PositionAudit(mapping, {"j": (date(2024, 1, 1), date(2024, 12, 31))})
    unscoped = audit.PositionAudit(mapping)
    audit.check_day(source.lazy(), DAY, [scoped, unscoped])
    assert scoped.summary() == {
        "assignments": 3,
        "aliases_with_comparisons": 2,
        "pairs": 1,
        "pair_days": 1,
        "address_changes": 3,
        "changes_within_30s": 2,
        "changes_over_50km_within_30s": 1,
        "disputed_pair_days": 1,
        "disputed_pairs": 1,
        "aliases_in_disputes": 2,
    }
    assert unscoped.summary()["disputed_pairs"] == 3
    assert unscoped.summary()["aliases_in_disputes"] == 3
    with pytest.raises(ValueError, match="scope"):
        audit.PositionAudit(mapping, {"j": (DAY, None)})


def test_unsupported_pair_stays_in_reference_score(tmp_path, monkeypatch):
    catalogue = tmp_path / "catalogue.csv"
    pl.DataFrame({"icao": ["p", "q"]}).write_csv(catalogue)
    monkeypatch.setattr(audit, "CATALOGUE", catalogue)
    reported = n_number_to_icao("N1")
    predicted = n_number_to_icao("N1A")
    diagnostics = tmp_path / "diagnostics.csv"
    pl.DataFrame(
        {
            "pia_icao": ["p", "q"],
            "predicted_icao": [predicted, None],
            "accepted": [True, False],
            "flight_count": [1, 1],
            "scope_start": [DAY, None],
            "scope_end": [DAY, None],
        }
    ).write_csv(diagnostics)
    plans = tmp_path / "plans.parquet"
    pl.DataFrame(
        {
            "pia_icao": ["p", "p", "q"],
            "registration": ["N1", "N1A", "N1"],
            "via_route": [False, True, False],
            "day": [DAY, DAY, date(2025, 1, 2)],
        }
    ).write_parquet(plans)
    directory = (
        tmp_path / "year=2025/month=01/day=01" / f"icao_bucket={icao_bucket('a00000')}"
    )
    directory.mkdir(parents=True)
    positions(("p", 0, 33.0), (predicted, 0, 33.0), (reported, 0, 105.0)).write_parquet(
        directory / "data.parquet"
    )
    output = tmp_path / "audit.json"
    result = audit.run(tmp_path, diagnostics, plans, output, as_of=DAY)
    assert result["predictions"]["aliases_in_disputes"] == 0
    assert result["references"]["aliases_in_disputes"] == 1
    assert result["agreement"]["labelled"] == 1
    assert result["agreement"]["disagreements"] == 1
    assert result["disagreements_with_direct_reference_check"] == 1
    assert result["disagreements_with_position_conflict_in_reference_pair"] == 1
    assert result["disagreements_with_travel_conflict_in_reference_pair"] == 1
    assert "including_broadcasts" not in result
    assert json.loads(output.read_text()) == result

    # A conflicting registration in a flight excludes p from the expanded
    # comparison. A new report for q must not see a later disagreement.
    pl.DataFrame(
        {
            "icao": ["p", "q"],
            "callsign": ["N1A", ""],
            "takeoff_time": [START, START],
            "landing_time": [START, START],
        }
    ).write_parquet(tmp_path / "pia.parquet")
    calls = tmp_path / "calls.parquet"
    pl.DataFrame(
        {
            "pia_icao": ["q", "q"],
            "callsign": ["N2", "N3"],
            "day": [DAY, DAY + timedelta(days=1)],
        }
    ).write_parquet(calls)
    args = tmp_path, diagnostics, plans, output
    with pytest.raises(ValueError, match="both"):
        audit.run(*args, callsigns=calls)
    extended = audit.run(*args, as_of=DAY, prepared=tmp_path, callsigns=calls)
    extra = extended.pop("including_broadcasts")
    assert extended == result
    assert extra["excluded_conflicting_or_invalid"] == 1
    assert extra["agreement"]["labelled"] == 1
    assert extra["agreement"]["predicted"] == 0
    assert extra["disagreements_with_position_conflict_in_reference_pair"] == 0
    assert extra["references"]["aliases_in_disputes"] == 0
    disputed = extra["conflicting_reports"]
    assert disputed["assigned_with_multiple_ordinary_reports"] == 1
    assert disputed["supporting_prediction"] == {
        "pairs": 1,
        "with_travel_check": 1,
        "with_travel_conflict": 0,
        "with_position_conflict": 0,
    }
    assert disputed["other_reported_targets"] == {
        "pairs": 1,
        "with_travel_check": 1,
        "with_travel_conflict": 1,
        "with_position_conflict": 1,
    }


def test_disputed_reports_do_not_assume_siblings_or_count_invalid_addresses():
    checks = audit._alternative_checks(
        {
            "p": {"r", "s", "t", "q"},
            "q": {"r", "s"},
            "v": {"p", "r"},
            "w": {"r", "s"},
        },
        {"p", "q", "v", "w"},
    )
    # p and q are far apart but the ordinary addresses were never seen.
    # A third alias has only one ordinary alternative. w is unassigned.
    reports = positions(("p", 0, 1.0), ("q", 1, 25.0), ("w", 1, 65.0))
    audit.check_day(reports.lazy(), DAY, list(checks.values()))
    info = audit._alternative_summary({"p": "r", "q": "x", "v": "r"}, checks)
    assert info["assigned_with_multiple_ordinary_reports"] == 2
    assert info["supporting_prediction"]["pairs"] == 1
    assert info["other_reported_targets"]["pairs"] == 4
    for label in ("supporting_prediction", "other_reported_targets"):
        assert info[label]["with_travel_check"] == 0
        assert info[label]["with_travel_conflict"] == 0
        assert info[label]["with_position_conflict"] == 0


def test_overlap_check_compares_new_identities_with_siblings(tmp_path, monkeypatch):
    catalogue = tmp_path / "catalogue.csv"
    pl.DataFrame({"icao": ["p", "q"]}).write_csv(catalogue)
    monkeypatch.setattr(audit, "CATALOGUE", catalogue)
    directory = (
        tmp_path / f"year=2025/month=01/day=01/icao_bucket={icao_bucket('a00000')}"
    )
    directory.mkdir(parents=True)
    positions(("p", 0, 10.0), ("q", 1, 20.0)).write_parquet(directory / "data.parquet")
    diagnostics = tmp_path / "diagnostics.csv"
    pl.DataFrame(
        {
            "pia_icao": ["p", "q"],
            "predicted_icao": ["r", None],
            "conservative": [True, False],
            "accepted": [True, False],
            "flight_count": [1, 2],
            "reason": ["history", "registration_overlap"],
            "scope_start": [None, None],
            "scope_end": [None, None],
        }
    ).write_csv(diagnostics)
    links = tmp_path / "overlap_links.csv"
    pl.DataFrame(
        {
            "pia_icao": ["q"],
            "registered_icao": ["r"],
            "reason": ["interleaved_tracks"],
            "overlaps": [1],
            "observed_changes": [3],
            "aligned_days": [0],
            "aligned_reports": [0],
        }
    ).write_csv(links)
    plans = tmp_path / "plans.parquet"
    pl.DataFrame(
        {"pia_icao": ["q"], "registration": ["N2"], "day": [DAY]}
    ).write_parquet(plans)
    result = audit.run(
        tmp_path, diagnostics, plans, tmp_path / "output.json", overlap_links=links
    )
    assert result["predictions"]["aliases_in_disputes"] == 0
    assert result["overlap_links"]["assignments"] == 1
    assert result["overlap_links"]["aliases_with_comparisons"] == 0
    assert result["conservative_identities"]["aliases_in_disputes"] == 2
    assert result["conservative_identities"]["travel"]["disputed_pairs"] == 1

    strict = tmp_path / "uncontested.csv"
    rows = pl.DataFrame(
        {
            "pia_icao": ["p", "q"],
            "predicted_icao": ["r", "r"],
            "timeline_compatible": [True, False],
        }
    )
    rows.write_csv(strict)

    def check():
        return audit.run(
            tmp_path,
            diagnostics,
            plans,
            tmp_path / "audit.json",
            overlap_links=links,
            uncontested=strict,
        )

    report = check()
    assert report["uncontested_identities"]["aliases_in_disputes"] == 2
    coverage = report["uncontested_identities"]["travel_coverage"]
    assert coverage["catalogue"]["only_with_other_aliases"] == 2
    assert coverage["catalogue"]["with_target"] == 0
    assert coverage["catalogue"]["in_disputes"] == 2
    assert coverage["outside"]["assigned"] == 0
    assert "without_expanded_reference" not in coverage
    assert report["uncontested_timelines"]["assignments"] == 1
    assert report["uncontested_timelines"]["aliases_in_disputes"] == 0
    # q has a reference in the direct filings. Keep both members of the
    # disputed pair when examining each side of the reference split.
    pl.DataFrame(
        {
            "icao": ["p", "q"],
            "callsign": ["", ""],
            "takeoff_time": [START, START],
            "landing_time": [START, START],
        }
    ).write_parquet(tmp_path / "pia.parquet")
    calls = tmp_path / "calls.parquet"
    pl.DataFrame({"pia_icao": ["q"], "callsign": ["N2"], "day": [DAY]}).write_parquet(
        calls
    )
    expanded = audit.run(
        tmp_path,
        diagnostics,
        plans,
        tmp_path / "expanded.json",
        overlap_links=links,
        uncontested=strict,
        prepared=tmp_path,
        callsigns=calls,
    )
    full = expanded["uncontested_identities"]["travel_coverage"]
    lookup = expanded["uncontested_identities"]["including_broadcasts"]
    assert lookup["agreement"]["disagreements"] == 1
    assert lookup["disagreements_with_direct_reference_check"] == 0
    strict_score = expanded["uncontested_timelines"]["including_broadcasts"]
    assert strict_score["agreement"]["predicted"] == 0
    for name in ("with_expanded_reference", "without_expanded_reference"):
        assert full[name]["assigned"] == full[name]["in_disputes"] == 1
    timelines = expanded["uncontested_timelines"]["travel_coverage"]
    assert timelines["with_expanded_reference"]["assigned"] == 0
    assert timelines["without_expanded_reference"]["without_comparisons"] == 1
    rows.head(1).write_csv(strict)
    assert check()["uncontested_identities"]["assignments"] == 1
    rows.clear().write_csv(strict)
    assert check()["uncontested_identities"]["assignments"] == 0
    rows.with_columns(timeline_compatible=pl.lit(True)).write_csv(strict)
    with pytest.raises(ValueError, match="subset"):
        check()


def test_direct_travel_coverage_includes_midnight_and_counts_each_alias_once():
    screen = audit.PositionAudit(dict.fromkeys("pqsu", "r"))
    # The first day contains a comparison between two aliases. Only the
    # later alias switches to the ordinary code shortly after midnight.
    screen.check(("p", "q"), {"p": [(0, "p", 0, 0)], "q": [(5, "q", 0, 0)]})
    screen.across_midnight(DAY, {"q": [(5, "q", 0, 0)]})
    screen.across_midnight(DAY + timedelta(days=1), {"r": [(30_005, "r", 0, 0)]})
    screen.check(
        ("r", "s"),
        {"r": [(30_005, "r", 0, 0), (120_000, "r", 0, 0)], "s": [(75_000, "s", 0, 0)]},
    )
    assert screen.travel_coverage(set("pqsurx")) == {
        "assigned": 4,
        "with_target": 2,
        "with_target_within_30s": 1,
        "only_with_other_aliases": 1,
        "without_comparisons": 1,
        "in_disputes": 0,
    }
    assert screen.travel_coverage({"p"})["only_with_other_aliases"] == 1
    assert screen.travel_coverage({"q"})["with_target_within_30s"] == 1


def test_travel_screen_keeps_day_boundaries_and_ignores_old_reports():
    # Three codes are in the same group. The last report on day one and
    # the first on day two carry different codes, 40 minutes and 20° apart.
    audit1 = audit.PositionAudit({"p": "a", "q": "a"})
    limited = audit.PositionAudit({"p": "a", "q": "a"}, {"q": (DAY, DAY)})
    first = positions(("a", 0, 0), ("p", 36000, 0), ("p", 42000, 0))
    second = positions(("q", 44400, 20), ("p", 54000, 20))
    audit.check_day(first.lazy(), DAY, [audit1, limited])
    audit.check_day(second.lazy(), DAY + timedelta(days=1), [audit1, limited])
    assert audit1.summary()["changes_over_50km_within_30s"] == 0
    assert audit1.travel_summary() == {
        "aliases_with_comparisons": 2,
        "changes_within_24h": 4,
        "including_across_midnight": 2,
        "changes_over_1500kmh_plus_50km": 1,
        "disputed_pairs": 1,
        "aliases_in_disputes": 2,
    }
    assert limited.travel_summary()["disputed_pairs"] == 0
    # Skip a missing day. Its absence cannot move the timestamps closer.
    last = positions(("a", 259200, 130))
    audit.check_day(last.lazy(), DAY + timedelta(days=3), [audit1])
    assert audit1.travel_summary()["changes_within_24h"] == 4


def test_travel_uses_only_the_newest_previous_address_in_a_pair():
    test = audit.PositionAudit({"p": "a"})
    audit.check_day(positions(("p", 41900, 0), ("a", 42000, 0)).lazy(), DAY, [test])
    audit.check_day(
        positions(("a", 43400, 20), ("p", 43500, 20)).lazy(),
        DAY + timedelta(days=1),
        [test],
    )
    assert test.travel_summary()["including_across_midnight"] == 0
    assert test.travel_summary()["changes_within_24h"] == 2
