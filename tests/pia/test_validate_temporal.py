"""Checks for prospective ordering, label consistency and duplicate handling."""

import json
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from scripts.pia.evaluate_local import model_digests
from scripts.pia.masked_benchmark import selection_digest
from scripts.pia.validate_temporal import follow_up, observations, predictions, score

DAY = date(2026, 2, 1)
LATER = DAY + timedelta(days=1)


def test_usable_labels_must_be_unseen_and_unambiguous():
    ids = ["a11111", "a22222", "a33333", "a44444", "a55555", "a66666", "a77777"]
    flights = pl.DataFrame(
        {
            "icao": [*ids, ids[2], "a00003"],
            "callsign": [None, None, None, "N1", None, None, "N12345", "N1", None],
            "landing_time": [datetime(2026, 2, 1, 23, tzinfo=UTC)] * 7
            + [datetime(2026, 2, 2, tzinfo=UTC)] * 2,
        }
    )
    broadcasts = pl.DataFrame(
        {
            "pia_icao": [ids[0].upper(), ids[1], ids[4], ids[5], ids[6]],
            "day": [LATER] * 5,
            "callsign": ["N1", "N1", "N1AA", "N1", "N1"],
        }
    )
    filings = pl.DataFrame(
        {
            "pia_icao": [ids[0], ids[1], ids[3], ids[5]],
            "registration": ["N1", "N1A", "N1", "N1A"],
            "day": [LATER] * 4,
            "via_route": [False, False, False, True],
        }
    )
    observed = observations(flights, broadcasts, filings, set(ids))
    pool = score({DAY: dict.fromkeys(ids, "a00001")}, observed)["pooled"]
    assert pool["first"]["labelled"] == pool["first"]["correct"] == 4
    assert pool["first_with_direct"]["labelled"] == 1
    assert pool["excluded_ambiguous"] == 1


def test_extra_months_compare_only_addresses_already_flown_at_the_cutoff():
    start = dict.fromkeys("abcd", DAY) | {"e": LATER}
    replays = {
        LATER: {"a": "same", "b": "new", "d": "added", "e": "first"},
        DAY: {"a": "same", "b": "old", "c": "withdrawn", "outside": "other"},
    }
    windows = score(replays, (start, {}, {}, set()))["windows"]
    early = windows[str(DAY)]
    assert early["with_flights"] == 4
    assert early["predictions_with_flights"] == 3
    assert early["later_on_same_cohort"][str(LATER)] == {
        "assigned": 3,
        "added": 1,
        "withdrawn": 1,
        "reassigned": 1,
    }
    assert windows[str(LATER)]["predictions_with_flights"] == 4
    assert not windows[str(LATER)]["later_on_same_cohort"]


def test_pooled_first_prediction_includes_a_mistake_even_after_it_was_changed():
    before = DAY - timedelta(days=1)
    first = {"a": before, "b": DAY, "c": LATER}
    observed = (
        first,
        dict.fromkeys(first, LATER),
        {a: {a.upper()} for a in first},
        {"b"},
    )
    result = score(
        {DAY: {"a": "A", "b": "B"}, before: {"a": "X", "b": "B"}, LATER: {"c": "C"}},
        observed,
        training={"B"},
    )
    pool = result["pooled"]
    assert pool["first"]["labelled"] == pool["first"]["predicted"] == 2
    assert pool["first"]["correct"] == 1
    assert pool["latest"]["correct"] == 2
    assert pool["changed_while_unlabelled"] == 1
    assert pool["first_outside_training"]["agreement"] == 0
    assert pool["first_accepted_by_cutoff"] == {str(before): 1, str(DAY): 1}


def test_advance_notice_counts_early_opportunities_and_only_early_decisions():
    observed = (
        {"a": DAY, "b": DAY, "c": LATER},
        dict.fromkeys("abc", DAY + timedelta(days=30)),
        {i: {i.upper()} for i in "abc"},
        set(),
    )
    report = score({LATER: {"a": "A", "b": "B", "c": "C"}, DAY: {"a": "X"}}, observed)
    lead = report["pooled"]["minimum_lead_days"]
    assert lead["7"]["labelled"] == lead["7"]["predicted"] == 3
    assert lead["7"]["correct"] == 2
    assert lead["30"]["labelled"] == 2
    assert lead["30"]["predicted"] == 1
    assert lead["30"]["correct"] == 0
    assert lead["90"]["labelled"] == 0


def test_require_a_clean_cutoff(tmp_path):
    metadata = {"as_of": str(DAY), "known_mappings_supplied": 0, "plan_input": None}
    path = tmp_path / "metrics.json"
    (tmp_path / "accepted.csv").write_text("pia_icao,predicted_icao\n")
    path.write_text(json.dumps(metadata))
    assert predictions([tmp_path]) == {DAY: {}}
    with pytest.raises(ValueError, match="Duplicate cutoff"):
        predictions([tmp_path, tmp_path])
    for bad in (
        {"as_of": None},
        {"plan_input": "direct.parquet"},
        {"known_mappings_supplied": 1},
        {"filing_links": "pairs.parquet"},
    ):
        path.write_text(json.dumps(metadata | bad))
        with pytest.raises(ValueError, match="date-bounded"):
            predictions([tmp_path])


def test_one_assignment_list_for_every_cutoff(tmp_path):
    paths = []
    for day in (DAY, LATER):
        path = tmp_path / str(day)
        path.mkdir()
        paths.append(path)
        (path / "metrics.json").write_text(
            json.dumps(
                {"as_of": str(day), "known_mappings_supplied": 0, "plan_input": None}
            )
        )
        (path / "accepted.csv").write_text("pia_icao,predicted_icao\na,A\nb,B\n")
    assert predictions(paths) == {d: {"a": "A", "b": "B"} for d in (DAY, LATER)}
    (paths[0] / "uncontested.csv").write_text("pia_icao,predicted_icao\na,A\n")
    with pytest.raises(FileNotFoundError):
        predictions(paths, selection="uncontested")
    (paths[1] / "uncontested.csv").write_text("pia_icao,predicted_icao\nb,B\n")
    assert predictions(paths, selection="uncontested") == {
        DAY: {"a": "A"},
        LATER: {"b": "B"},
    }
    with pytest.raises(ValueError, match="assignment list"):
        predictions(paths, selection="diagnostics")


def test_timeline_selection_uses_the_flag_at_each_cutoff(tmp_path):
    paths = []
    header = "pia_icao,predicted_icao,timeline_compatible\n"
    for day, rows in [(DAY, "x,A,true\ny,B,false\n"), (LATER, "x,A,false\ny,B,true\n")]:
        path = tmp_path / str(day)
        path.mkdir()
        paths.append(path)
        (path / "metrics.json").write_text(
            json.dumps(
                {"as_of": str(day), "known_mappings_supplied": 0, "plan_input": None}
            )
        )
        (path / "uncontested.csv").write_text(header + rows)
    selection = "uncontested_timelines"
    assert predictions(paths, selection=selection) == {
        DAY: {"x": "A"},
        LATER: {"y": "B"},
    }
    assert predictions(paths, selection="uncontested") == {
        DAY: {"x": "A", "y": "B"},
        LATER: {"x": "A", "y": "B"},
    }
    target = paths[0] / "uncontested.csv"
    target.write_text(header)
    assert predictions(paths, selection=selection)[DAY] == {}
    for content in (
        "pia_icao,predicted_icao\nx,A\n",
        header + "x,A,unknown\n",
        header + "x,A,true\ny,B,\n",
    ):
        target.write_text(content)
        with pytest.raises(ValueError, match="timeline_compatible"):
            predictions(paths, selection=selection)
    target.write_text(header + "x,A,true\nx,B,false\n")
    with pytest.raises(ValueError, match="duplicate"):
        predictions(paths, selection=selection)


def test_later_activity_uses_first_unlabelled_prediction_and_future_takeoffs():
    stamp = datetime(2026, 2, 2, tzinfo=UTC)
    prior = stamp - timedelta(minutes=10)
    first = {"a": DAY, "b": DAY, "c": DAY, "d": DAY, "e": LATER}
    observed = first, {"c": DAY, "a": LATER}, {}, set()
    replays = {
        DAY: {i: i.upper() for i in first},
        LATER: {"a": "X", "b": "Y"},
    }
    # A nested record on A must not hide its longer 30-minute overlap.
    # The D flight started before the cutoff and is ineligible.
    spans = [
        ("a", stamp + timedelta(minutes=30), stamp + timedelta(hours=2)),
        ("A", stamp, stamp + timedelta(hours=1)),
        ("A", stamp, stamp + timedelta(minutes=2)),
        ("b", stamp, stamp + timedelta(hours=1)),
        ("B", stamp + timedelta(hours=1), stamp + timedelta(hours=3)),
        ("d", stamp, stamp + timedelta(minutes=35)),
        ("D", prior, stamp + timedelta(minutes=35)),
    ]
    flights = pl.LazyFrame(
        spans, schema=["icao", "takeoff_time", "landing_time"], orient="row"
    )
    assert follow_up(replays, observed, flights) == {
        "first_predictions_without_registration": 3,
        "changed_while_unlabelled": 1,
        "never_observed_registration": 2,
        "later_alias_flights": 3,
        "later_ordinary_flights": 2,
        "later_flights_on_both": 2,
        "later_overlap": 1,
        "later_overlap_at_least_30min": 1,
    }


def test_require_earlier_model_weights_and_selection(tmp_path):
    model = tmp_path / "model.txt"
    model.write_text("model")
    companion = tmp_path / "model.signatures.txt"
    companion.write_text("equipment")
    weights = model_digests(model, tmp_path)
    assert weights[:1] == model_digests(model, None)
    assert len(weights) == 2
    metric = {
        "as_of": str(DAY),
        "known_mappings_supplied": 0,
        "plan_input": None,
        "model_sha256": weights,
    }
    (tmp_path / "accepted.csv").write_text("pia_icao,predicted_icao\n")
    (tmp_path / "metrics.json").write_text(json.dumps(metric))
    fit = {
        "as_of": str(DAY),
        "selection_sha256": selection_digest(["a", "b"]),
        "model_sha256": weights,
    }
    training = {"b", "a"}
    assert predictions([tmp_path], metadata=fit, training=training) == {DAY: {}}
    for bad in ({"a"}, set()):
        with pytest.raises(ValueError, match="training selection"):
            predictions([tmp_path], metadata=fit, training=bad)
    companion.write_text("later")
    for change in (
        {"as_of": str(LATER)},
        {"model_sha256": model_digests(model, tmp_path)},
    ):
        with pytest.raises(ValueError, match="Later or different"):
            predictions([tmp_path], metadata=fit | change, training=training)
