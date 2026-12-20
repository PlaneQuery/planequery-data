import json

import polars as pl
import pytest

from scripts.pia.audit_refits import compare


def _run(path, assignments, flights=(4, 5, 6, 7), **overrides):
    path.mkdir()
    meta = {
        "known_mappings_supplied": 0,
        "catalogue": len(flights),
        "catalogue_with_flights": len(flights),
        "uncontested_identities": {"catalogue_matches": len(assignments)},
        "flight_cache": {"days": 2},
        "flight_rows": sum(flights),
        "pia_callsigns_hidden": False,
        "service_callsigns_only": False,
        "policy": {},
        "model_sha256": [path.name],
        "profile_input": str(path / "profiles.parquet"),
        "since": None,
        "as_of": None,
        "callsign_input": None,
        "aircraft_register": None,
        "aircraft_types": None,
        "plan_input": None,
        "filing_links": None,
        "signatures": None,
        "altitudes": None,
        "lower_altitudes": None,
        "handoff_traces": None,
        **overrides,
    }
    (path / "metrics.json").write_text(json.dumps(meta))
    rows = pl.DataFrame(
        {
            "pia_icao": [f"{i:06}" for i in range(len(flights) + 1)],
            "flight_count": [*flights, 3],
            "in_catalogue": [True] * len(flights) + [False],
            "predicted_icao": [
                *(assignments.get(i) for i in range(len(flights))),
                "123456",
            ],
        }
    )
    rows.write_csv(path / "diagnostics.csv")
    rows.drop_nulls().write_csv(path / "uncontested.csv")
    return path


def test_compare_keeps_abstentions_separate_from_changes(tmp_path):
    baseline = _run(tmp_path / "a", {0: "010101", 1: "010101", 2: "030303"})
    first = _run(tmp_path / "b", {0: "010101", 2: "030303", 3: "040404"})
    second = _run(tmp_path / "c", {0: "010101", 1: "010101", 2: "050505"})
    summary, table = compare(baseline, [first, second])
    assert table.rows() == [
        ("000000", "010101", 4, 2, 0, 0),
        ("000001", "010101", 5, 1, 1, 0),
        ("000002", "030303", 6, 1, 0, 1),
    ]
    assert summary["refits"][0]["new"] == 1
    assert summary["refits"][0]["abstained"] == 1
    assert summary["refits"][1]["different"] == 1
    assert summary["switched_at_least_once"] == 1
    assert summary["without_switches"] == [
        {"minimum_repeats": 2, "addresses": 1, "flight_rows": 4},
        {"minimum_repeats": 1, "addresses": 2, "flight_rows": 9},
    ]


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"as_of": "2025-10-01"}, "Inputs"),
        ({"model_sha256": ["base"]}, "Duplicate"),
        ({"model_sha256": []}, "fitted"),
        ({"profile_input": None}, "Inputs"),
        ({"flights": (5, 4, 6, 7)}, "Inputs"),
        ({"policy": {"different": True}}, "policy"),
        ({"known_mappings_supplied": 1}, "unseeded"),
    ],
)
def test_compare_rejects_inconsistent_replays(tmp_path, overrides, reason):
    baseline = _run(tmp_path / "base", {})
    altered = _run(tmp_path / "run", {}, **overrides)
    with pytest.raises(ValueError, match=reason):
        compare(baseline, [altered])


def test_each_set_of_weights_counts_only_once(tmp_path):
    baseline = _run(tmp_path / "base", {})
    alternate = _run(tmp_path / "refit", {1: "001234"})
    summary, table = compare(baseline, [alternate])
    assert table.is_empty()
    assert summary["refits"][0]["new"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        compare(baseline, [alternate, alternate])
    with pytest.raises(ValueError, match="at least one"):
        compare(baseline, [])
