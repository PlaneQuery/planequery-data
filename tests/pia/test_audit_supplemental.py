from datetime import date, timedelta

import polars as pl
import pytest

from scripts.pia import audit_supplemental as audit

ALIAS = "a0f000"
TARGET = "a20000"
RIVAL = "a40000"
EPOCH = date(1970, 1, 1)
D = date(2026, 5, 1)
STEP = timedelta(days=1)


def entry(name="one", day=D, target=TARGET, **kwargs):
    stamp = (day - EPOCH).days * audit.DAY
    return {
        "pia_icao": ALIAS,
        "gufi": name,
        "day": day,
        "earliest": day,
        "latest": day,
        "seen": day,
        "first_day": day,
        "dep": stamp,
        "first": stamp,
        "first_alias": stamp,
        "last_alias": stamp + 600_000,
        "alias_reports": 20,
        "primary": ALIAS,
        "addresses": 1,
        "aligned": True,
        "clean": True,
        "reg_n": 1,
        "address_n": 1,
        "other": target,
        "registration": True,
        "equipment": True,
        "plan_call": False,
        "update_call": False,
        "named": False,
        "known": False,
        "own_track": True,
        "own_strict": True,
        **kwargs,
    }


def records(*rows):
    return audit.declarations(pl.DataFrame(rows), {ALIAS}).to_dicts()


def history(target=None, day=D, flown=D - 300 * STEP):
    return (
        {ALIAS: flown},
        {ALIAS: day} if target else {},
        {ALIAS: {target}} if target else {},
        set(),
    )


def test_duplicate_or_missing_claim():
    with pytest.raises(ValueError, match="Duplicate"):
        records(entry(), entry())
    with pytest.raises(ValueError, match="Incomplete"):
        records(entry(known=None))
    with pytest.raises(ValueError, match="records"):
        records(entry(), entry(target=RIVAL, earliest=D - STEP, first_day=D - STEP))


@pytest.mark.parametrize(
    "bad",
    [
        {"target": "unknown"},
        {"alias_reports": 19},
        {"last_alias": 0},
        {"primary": RIVAL},
        {"first_day": D - STEP},
        {"reg_n": 2},
        {"address_n": 2},
        {"registration": False, "equipment": False},
        {"own_track": False},
    ],
)
def test_inconsistent_ledger(bad):
    with pytest.raises(ValueError, match="Inconsistent"):
        records(entry(**bad))


def test_self_placeholders_and_foreign_addresses():
    assert not records(entry(target=ALIAS))
    assert not records(entry(target=next(iter(audit.PLACEHOLDERS))))
    assert not audit.label(records(entry(target="c00011")), set())["any"]
    check = audit.label(records(entry(), entry("x", target="c00011")), set())
    assert check["competing"] and check["reference"] is None


def test_two_dates_or_joint():
    x = entry(equipment=False)
    other = entry("two", equipment=False, own_strict=False)
    later = entry("two", D + STEP, equipment=False, own_strict=False)
    assert not audit.label(records(x, other), set())["primary"]
    result = audit.label(records(x, later), set())
    assert result["primary"] and not result["traced"] and not result["joint"]
    assert audit.label(records(entry()), set())["traced"]
    for field in ("registration", "equipment"):
        result = audit.label(records(entry(**{field: False})), set())
        assert not result["primary"] and result["any"]


def test_unobserved_or_ambiguous_claim():
    weak = entry(alias_reports=19, clean=False)
    multiple = entry(reg_n=2, registration=False)
    for row in (weak, multiple):
        assert not audit.label(records(row), set())["primary"]
    opposed = audit.label(
        records(
            entry("clean"), entry("weak", target=RIVAL, alias_reports=3, clean=False)
        ),
        set(),
    )
    assert opposed["competing"] and not opposed["primary"]
    assert not audit.label(records(entry()), {RIVAL})["joint"]


def test_time_gates_and_repeated_forecasts():
    rows = {ALIAS: records(entry())}
    replay = {
        D - 50 * STEP: {},
        D - 40 * STEP: {ALIAS: TARGET},
        D - STEP: {ALIAS: RIVAL},
        D: {ALIAS: TARGET},
    }
    original = history(TARGET, day=D - STEP)
    first = list(audit.dated(rows, original, replay))
    assert len(first) == 1 and first[0]["first_clue"] == D - STEP
    assert first[0]["lead"] == 39 and first[0]["exposure"] == 49
    assert not first[0]["changes"] and first[0]["correct"]
    assert not list(audit.dated(rows, original, replay, D))
    (earlier,) = audit.dated(rows, history(), replay)
    assert earlier["predicted_icao"] == TARGET and earlier["correct"]
    assert earlier["last_prediction"] == RIVAL and earlier["changes"]
    (not_flown,) = audit.dated(rows, history(flown=D), replay)
    assert not_flown["first_eligible"] is None and not_flown["correct"] is None


def test_first_plan_update_closes_the_window():
    rows = {ALIAS: records(entry(first_day=D - 2 * STEP, earliest=D - 2 * STEP))}
    replay = {D - 3 * STEP: {}, D - 2 * STEP: {ALIAS: TARGET}}
    (case,) = audit.dated(rows, history(), replay)
    assert case["exposure"] == 1 and case["lead"] is None
    assert not list(audit.dated(rows, history(), replay, D - 2 * STEP))


def test_cutoff_uses_only_later_records_and_keeps_disagreement():
    rows = {ALIAS: records(entry("early", day=D - 8 * STEP, target=RIVAL), entry())}
    original = history(RIVAL, D - 10 * STEP)
    replay = {D - 100 * STEP: {ALIAS: RIVAL}, D - STEP: {ALIAS: RIVAL}}
    cases, totals = audit.evaluate(rows, original, replay, {TARGET})
    first, last = cases
    assert first["competing"] and first["correct"] is None
    assert last["primary"] and last["prior_label"] and not last["correct"]
    summary = pl.DataFrame(totals).filter(
        pl.col("window") == "last_run", pl.col("test") == "primary"
    )
    assert summary.filter(pl.col("scope") == "all")["different"].item() == 1
    assert summary.filter(pl.col("scope") != "all")["eligible"].sum() == 0
    assert set(
        audit.exclusions(pl.DataFrame(cases).with_columns(selection=pl.lit("lookup")))[
            "outcome"
        ]
    ) == {"competing_claims", "different"}


def test_lead_time_uses_first_available_prediction():
    rows = {ALIAS: records(entry())}
    replay = {
        D - 100 * STEP: {},
        D - 12 * STEP: {ALIAS: TARGET},
        D - 8 * STEP: {ALIAS: TARGET},
    }
    _, counts = audit.evaluate(rows, history(), replay, set())
    by_lead = {
        x["days"]: (x["eligible"], x["assigned"], x["correct"])
        for x in counts
        if x["scope"] == "new_pair"
        and x["test"] == "primary"
        and x["window"] == "before_any_clue"
    }
    assert by_lead == {0: (1, 1, 1), 7: (1, 1, 1), 30: (1, 0, 0), 90: (1, 0, 0)}
