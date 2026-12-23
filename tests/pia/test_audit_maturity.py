import json
from datetime import UTC, date, datetime

import polars as pl
import pytest

from scripts.pia import audit_maturity as audit

C = pl.col


def steps():
    return pl.DataFrame(
        {
            "pia_icao": ["alias"] * 5 + ["other"] * 2,
            "in_catalogue": [True] * 5 + [False] * 2,
            "cutoff": [
                date(2024, 1, 31),
                date(2024, 2, 12),
                date(2024, 2, 29),
                date(2024, 3, 31),
                date(2024, 4, 30),
                date(2024, 3, 31),
                date(2024, 4, 30),
            ],
            "first_landing": [date(2024, 1, 31)] * 5 + [date(2024, 3, 12)] * 2,
            "flights": [1, 2, 2, 3, 5, 1, 1],
            "without": ["a", "b", None, "c", "a", None, "x"],
            "with_direct": ["a", "b", "a", "a", "a", None, None],
        }
    )


def test_monthly_outcomes():
    counts = audit.monthly(steps())
    assert counts.filter("in_catalogue").select(
        "same", "gained", "lost", "changed", "covered"
    ).rows() == [
        (1, 0, 0, 0, 1),
        (1, 0, 0, 0, 2),
        (0, 1, 0, 0, 2),
        (0, 0, 0, 1, 3),
        (1, 0, 0, 0, 5),
    ]
    assert counts.filter(~C("in_catalogue")).select("lost", "covered").rows() == [
        (0, 0),
        (1, 0),
    ]


def test_month_ends_include_abstentions_and_intermediate_changes():
    rows = audit.follow(steps().reverse())
    values = rows.filter("in_catalogue", C("condition") == "without")
    assert values.select("month", "assigned", "ever", "changed").rows() == [
        (0, True, True, False),
        (1, False, True, False),
        (3, True, True, True),
    ]
    # A switch at the partial February cutoff must not count.
    assert not rows.filter(C("condition") == "with_direct")["changed"].any()
    assert rows.filter(~C("in_catalogue"))["month"].to_list() == [0, 1, 0, 1]
    result = audit.by_age(rows, date(2024, 1, 1))
    assert (
        result.filter("in_catalogue", C("month") == 1, C("condition") == "without")[
            "no_longer"
        ].item()
        == 1
    )
    assert result["cohort"].unique().to_list() == ["available"]
    with pytest.raises(ValueError, match="first"):
        audit.by_age(rows, date(2024, 1, 15))


def test_use_same_observed_cohort_at_each_age():
    rows = audit.follow(steps()).filter(
        "in_catalogue", C("condition") == "without", C("month") == 0
    )
    fixed = rows.with_columns(months_available=pl.lit(6), pia_icao=pl.lit("old"))
    tall = pl.concat([rows, fixed, fixed.with_columns(month=pl.lit(6))])
    out = audit.by_age(tall, date(2024, 1, 1))
    assert out.filter(C("cohort") == "available")["n"].to_list() == [2, 1]
    assert out.filter(C("cohort") == "fixed_6")["n"].to_list() == [1, 1]
    assert not out.filter(C("cohort") == "fixed_12").height


def test_incomplete_months_do_not_silently_lower_coverage():
    data = steps()
    with pytest.raises(ValueError, match="consecutive"):
        audit.follow(data.filter(C("cutoff") != date(2024, 2, 29)))
    with pytest.raises(ValueError, match="single"):
        audit.follow(pl.concat([data, data.head(1)]))
    with pytest.raises(ValueError, match="Incomplete"):
        audit.follow(data.head(6))


def test_landing_drives_first_month(tmp_path):
    pl.DataFrame(
        {
            "icao": ["example"],
            "takeoff_time": [datetime(2026, 1, 31, 23, 50, tzinfo=UTC)],
            "landing_time": [datetime(2026, 2, 1, tzinfo=UTC)],
        }
    ).write_parquet(tmp_path / "pia.parquet")
    assert audit.landing_days(tmp_path).rows() == [("example", date(2026, 2, 1))]


def snapshot(path):
    path.mkdir()
    date_text = path.name
    meta = {
        "as_of": date_text,
        "known_mappings_supplied": 0,
        "model_sha256": ["fingerprint"],
        "plan_input": None,
        "all_flown": 2,
        "catalogue_with_flights": 1,
        "catalogue_flight_rows": 2,
        "catalogue": 2,
        "uncontested_identities": {"catalogue_matches": 1},
        "coverage_by_population": {
            "catalogue_plus_flown": {"uncontested": {"matched": 2}}
        },
    }
    (path / "metrics.json").write_text(json.dumps(meta))
    pl.DataFrame(
        {
            "pia_icao": ["p", "q", "r"],
            "in_catalogue": [True, True, False],
            "flight_count": [2, 0, 1],
        }
    ).write_csv(path / "diagnostics.csv")
    pl.DataFrame(
        {
            "pia_icao": ["p", "r"],
            "in_catalogue": [True, False],
            "predicted_icao": ["x", "y"],
            "scope_start": [None, None],
            "scope_end": [None, None],
        }
    ).write_csv(path / "uncontested.csv")
    return meta


def test_verify_run_and_include_addresses_outside_the_catalogue(tmp_path):
    p = tmp_path / "2026-01-31"
    meta = snapshot(p)
    args = (
        p,
        date(2026, 1, 31),
        {"p": 2, "r": 1},
        {"p", "q"},
        {"as_of": "2024-12-31", "model_sha256": ["fingerprint"]},
    )
    answers, _ = audit.read_run(*args, direct=False)
    assert answers == {"p": "x", "r": "y"}
    with pytest.raises(ValueError, match="settings"):
        audit.read_run(*args, direct=True)
    (p / "metrics.json").write_text(
        json.dumps(meta | {"plan_input": "data/registrations.parquet"})
    )
    assert audit.read_run(*args, direct=True)[0] == answers
    with pytest.raises(ValueError, match="flight counts"):
        audit.read_run(p, args[1], {"p": 1, "r": 1}, *args[3:], direct=True)
    with pytest.raises(ValueError, match="different model"):
        audit.read_run(*args[:-1], dict(args[-1], as_of="2026-02-01"), direct=True)
    rows = pl.read_csv(p / "uncontested.csv")
    pl.concat([rows.head(1), rows.head(1)]).write_csv(p / "uncontested.csv")
    with pytest.raises(ValueError, match="lookup"):
        audit.read_run(*args, direct=True)


@pytest.mark.parametrize(
    "updates",
    [
        {"filing_links": "x"},
        {"known_mappings_supplied": 1},
        {"plan_input": "combined_registrations.parquet"},
        {"since": "2024-02-01"},
    ],
)
def test_wrong_study_rejected(tmp_path, updates):
    p = tmp_path / "2026-01-31"
    meta = snapshot(p)
    (p / "metrics.json").write_text(json.dumps(meta | updates))
    with pytest.raises(ValueError, match="settings"):
        audit.read_run(
            p,
            date(2026, 1, 31),
            {"p": 2, "r": 1},
            {"p", "q"},
            {"as_of": "2024-12-31", "model_sha256": ["fingerprint"]},
            direct="plan_input" in updates,
        )


def test_paired_series_uses_direct_replays_from_first_filing(tmp_path, monkeypatch):
    prepared = tmp_path / "flight/prepared"
    prepared.mkdir(parents=True)
    pl.DataFrame(
        {
            "icao": ["p", "p", "r"],
            "landing_time": [datetime(2026, 1, 20, tzinfo=UTC)] * 3,
        }
    ).write_parquet(prepared / "pia.parquet")
    catalogue = tmp_path / "catalogue.csv"
    pl.DataFrame({"icao": ["p", "q"]}).write_csv(catalogue)
    monkeypatch.setattr(audit, "CATALOGUE", catalogue)
    for key in ("controls", "tracked-signals", "base", "direct"):
        (tmp_path / key).mkdir()
    (tmp_path / "controls/fit2024.txt.json").write_text(
        json.dumps({"as_of": "2024-12-31", "model_sha256": ["fingerprint"]})
    )
    plans = tmp_path / "tracked-signals/registrations.parquet"
    pl.DataFrame({"day": [date(2026, 2, 6)]}).write_parquet(plans)
    base = tmp_path / "base"
    direct = tmp_path / "direct"
    snapshot(base / "2026-01-31")
    keys = dict.fromkeys(
        (
            "altitudes",
            "lower_altitudes",
            "signatures",
            "aircraft_register",
            "handoff_traces",
            "flight_rows",
            "callsign_input",
            "policy",
            "ordinary_icaos",
        ),
        "setting",
    )
    for folder in [base, direct]:
        target = folder / "2026-02-28"
        meta = snapshot(target)
        if folder == direct:
            meta["plan_input"] = str(plans)
            rows = pl.read_csv(target / "uncontested.csv")
            rows.with_columns(predicted_icao=pl.lit("y")).write_csv(
                target / "uncontested.csv"
            )
        (target / "metrics.json").write_text(json.dumps(meta | keys))
    out = tmp_path / "report"
    audit.run(tmp_path, base, direct, date(2026, 1, 1), out)
    assert pl.read_csv(out / "monthly.csv").filter("in_catalogue")[
        "changed"
    ].to_list() == [0, 1]
    changed = pl.read_csv(out / "age.csv").filter(
        "in_catalogue", C("month") == 1, C("condition") == "with_direct"
    )
    assert changed["changed"].item() == 1
    pl.DataFrame({"day": [date(2026, 2, 6)], "via_route": [True]}).write_parquet(plans)
    with pytest.raises(ValueError, match="direct filings"):
        audit.read_series(tmp_path, base, direct)
