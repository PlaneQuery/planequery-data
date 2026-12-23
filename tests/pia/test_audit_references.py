"""Keep historical labels, their provenance and sensitivity checks separate."""

from pathlib import Path

import polars as pl
import pytest

from scripts.pia import audit_references as audit


def archive():
    labels = pl.DataFrame(
        {
            "icao": list("abcdefg"),
            "real_icao": ["k", "l", "m", "n", "o", "p", "q"],
            "registration": ["N1", "N2", "N3", "N4", "N5", "N6", "N7"],
            "source": ["callsign"] * 3
            + ["groundcontrol", "graph-solve", "callsign", "groundcontrol"],
        }
    )
    broadcasts = pl.DataFrame(
        {"pia_icao": ["a", "b", "c", "e"], "registration": ["N1", "N2", "N21", "N5"]}
    )
    ids = pl.DataFrame(
        {
            "pia_icao": ["b", "b", "c", "c", "d", "f"],
            "ladd_icao": ["l", "l", "m", "m", "n", "wrong"],
            "callsign": ["A234", "A234", "N", "SERV7", "E88", "W333"],
        }
    )
    return labels, broadcasts, ids, {"d": {"n"}}


def test_match_both_keys_and_preserve_ambiguous_support():
    labels = audit.provenance(*archive())
    assert {key: row["historical_group"] for key, row in labels.items()} == {
        "a": "broadcast",
        "b": "broadcast_and_shared",
        "c": "shared_only",
        "d": "ground_control",
        "f": "unclassified",
        "g": "unclassified",
    }
    assert labels["b"]["shared_flight_ids"] == 1
    assert labels["c"]["shared_flight_ids"] == 2
    assert labels["c"]["longest_shared_id"] == 5
    assert (
        labels["d"]["matched_ground_control"]
        and not labels["g"]["matched_ground_control"]
    )
    assert "e" not in labels


def test_duplicate_mapping_is_rejected():
    first, *rest = archive()
    with pytest.raises(ValueError, match="one historical"):
        audit.provenance(pl.concat([first, first.head(1)]), *rest)


def test_cannot_verify_a_candidate_using_an_alias_or_conflicting_sources():
    earlier = {"a": {"u"}, "b": {"u", "b"}, "c": {"w"}, "d": {"z"}, "e": {"b"}}
    later = {"a": {"u": True}, "b": {"u"}, "c": {"v"}}
    assert audit.usable(set("abce"), set("abcde"), earlier, later) == (
        {"a": "u"},
        {"b": {"u", "b"}, "c": {"w", "v"}, "e": {"b"}},
    )


def test_reference_drop_does_not_discard_other_sources():
    recorded = audit.provenance(*archive())
    codes = set("abcdefg")
    flown = codes - {"f"}
    panels = audit.policies(
        recorded,
        {"c": {"s"}, "d": {"n"}},
        {"b": {"o"}, "d": {"n"}},
        {"a": {"k"}},
        {"b": {"l": {1, 2}}},
        flown,
        codes,
    )
    normal, blocked = panels["expanded"]
    assert blocked == {"c": {"m", "s"}}
    assert "c" not in normal and "f" not in normal
    assert panels["without_shared_only"][0] == normal | {"c": "s"}
    assert panels["historical"][0]["c"] == "m"
    assert panels["original_tables"] == ({"a": "k", "d": "n"}, {"b": {"l", "o"}})
    rows = audit.source_rows(codes, flown, recorded, panels)
    assert rows["pia_icao"].to_list() == sorted(codes)
    assert rows["expanded_excluded"].sum() == 1
    assert "predicted_icao" not in rows


def test_counts_distinguish_disputed_missing_and_different_labels():
    predicted = {"a": "k", "b": "m", "d": "s", "f": "v"}
    refs = {"a": "k", "b": "l", "c": "x"}
    result = audit.compare(predicted, refs, {"d": {"s", "u"}, "z": {"x", "y"}})
    assert result == {
        "labels": 3,
        "excluded": 2,
        "assigned_excluded": 1,
        "compared": 2,
        "agree": 1,
        "disagree": 1,
    }
    table = audit.provenance(*archive())
    rows = {
        r["comparison"]: r for r in audit.summary(predicted, table, {"raw": (refs, {})})
    }
    assert rows["raw"]["compared"] == 2
    assert rows["historical_ground_control"]["disagree"] == 1
    assert rows["historical_shared_only"]["compared"] == 0


def test_reject_altered_evaluation_before_writing(tmp_path: Path, monkeypatch):
    study = tmp_path / "study"
    output = tmp_path / "review"
    root = study / "final"
    root.mkdir(parents=True)
    pl.DataFrame(
        {"pia_icao": ["a"], "predicted_icao": ["m"], "in_catalogue": [True]}
    ).write_csv(root / "accepted.csv")
    pl.DataFrame({"pia_icao": ["a"]}).write_csv(root / "diagnostics.csv")
    chosen = {"a": "m"}
    refs = {"a": "m"}
    settings = {
        "flight_cache": {"days": 5},
        "flight_rows": 2,
        "reference_sensitivity": {
            "uncontested": audit.reference_sensitivity(chosen, refs, {})
        },
    }

    def read(path):
        return (
            (settings if path == root else settings | {"flight_rows": 3}),
            {"a"},
            {"a"},
            chosen,
        )

    monkeypatch.setattr(audit, "read_run", read)
    monkeypatch.setattr(audit, "read_labels", lambda *_: ({}, {"expanded": (refs, {})}))
    with pytest.raises(ValueError, match="full-window"):
        audit.run(study, output, [tmp_path / "different"])
    assert not output.exists()
    audit.run(study, output, [])
    assert pl.read_csv(output / "comparisons.csv")["agree"].to_list() == [1, 1]
    assert (output.stat().st_mode & 0o077) == 0
    with pytest.raises(FileExistsError):
        audit.run(study, output, [])
