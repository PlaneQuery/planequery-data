import json
from datetime import date

import polars as pl
import pytest

from scripts.pia.audit_windows import Window, compare, read_runs

FIRST = date(2024, 1, 1)
MID = date(2025, 1, 1)
LAST = date(2026, 1, 1)


def test_window_gaps_do_not_hide_switches_or_add_new_claims():
    start = Window(LAST, LAST, {"a", "b"}, {"a": "x", "b": "y"})
    gap = Window(MID, LAST, {"a", "b"}, {"b": "y"})
    end = Window(FIRST, LAST, {"a", "b", "c"}, {"a": "z", "c": "w"})
    summary, rows = compare({"a": "z", "b": "y", "d": "w"}, [end, start, gap])
    assert summary["changed_across_windows"] == 1
    assert summary["assigned_in_multiple_windows"] == 2
    assert summary["assigned_in_every_window"] == 0
    assert summary["flown_in_every_window"] == 2
    assert [r["assigned_in_common_cohort"] for r in summary["windows"]] == [2, 1, 1]
    assert summary["compared_to_baseline"] == 2
    assert summary["differed_from_baseline_at_least_once"] == 1
    assert rows["windows_assigned"].to_list() == [2, 2, 1, 0]
    assert rows["distinct_window_targets"].to_list() == [2, 1, 1, 0]
    assert (
        rows.filter("differs_from_baseline")["first_difference_window"].item()
        == f"{LAST}/{LAST}"
    )
    assert rows.filter("changed_across_windows")["pia_icao"].item() == "a"
    with pytest.raises(ValueError, match="duplicate"):
        compare({}, [start, start])


def test_disjoint_windows_count_stability_separately_from_baseline_agreement():
    first = Window(FIRST, FIRST, {"a", "b"}, {"a": "x", "b": "y"})
    last = Window(MID, LAST, {"a", "c"}, {"a": "x", "c": "z"})
    summary, rows = compare({"a": "other"}, [last, first])
    assert summary["flown_in_every_window"] == 1
    assert summary["assigned_in_every_window"] == 1
    assert summary["changed_across_windows"] == 0
    assert summary["differed_from_baseline_at_least_once"] == 1
    assert rows["windows_assigned"].to_list() == [2, 1, 1]


def write_run(root, since, **kwargs):
    root.mkdir()
    meta = {
        "known_mappings_supplied": 0,
        "catalogue": 1,
        "catalogue_with_flights": 1,
        "uncontested_identities": {"catalogue_matches": 1},
        "flight_cache": {"first": str(FIRST)},
        "plan_input": None,
        "pia_callsigns_hidden": True,
        "service_callsigns_only": False,
        "policy": {},
        "model_sha256": ["train"],
        "since": str(since),
        "as_of": str(LAST),
        "callsign_input": None,
        "aircraft_register": None,
        "signatures": None,
        "altitudes": None,
        "lower_altitudes": None,
        "handoff_traces": None,
        **kwargs,
    }
    (root / "metrics.json").write_text(json.dumps(meta))
    rows = pl.DataFrame(
        {
            "pia_icao": ["001234", "000000"],
            "predicted_icao": ["002222", "000001"],
            "in_catalogue": [True, False],
            "flight_count": [1, 2],
        }
    )
    rows.write_csv(root / "uncontested.csv")
    rows.with_columns(predicted_icao=pl.lit("009999")).write_csv(
        root / "diagnostics.csv"
    )
    return root


def test_lookups_keep_numeric_codes_and_ignore_diagnostics_and_outside(tmp_path):
    baseline = write_run(tmp_path / "full", FIRST, plan_input="direct")
    one = write_run(tmp_path / "one", FIRST)
    two = write_run(tmp_path / "two", MID)
    original, windows = read_runs(baseline, [one, two])
    assert original == windows[0].choices == windows[1].choices == {"001234": "002222"}
    rows = pl.read_csv(one / "uncontested.csv", infer_schema=False)
    pl.concat([rows, rows]).write_csv(one / "uncontested.csv")
    with pytest.raises(ValueError, match="duplicate"):
        read_runs(baseline, [one, two])


@pytest.mark.parametrize(
    "fields,message",
    [
        ({"known_mappings_supplied": 1}, "unseeded"),
        ({"flight_cache": {"first": "2020-01-01"}}, "cache"),
        ({"model_sha256": ["changed"]}, "settings"),
        ({"filing_links": "links"}, "filings"),
        ({"pia_callsigns_hidden": False}, "settings"),
    ],
)
def test_incomparable_replays_are_rejected(tmp_path, fields, message):
    original = write_run(tmp_path / "full", FIRST)
    altered = write_run(tmp_path / "altered", MID, **fields)
    with pytest.raises(ValueError, match=message):
        read_runs(original, [original, altered])
