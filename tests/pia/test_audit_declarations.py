"""Declaration review never supplies or changes a lookup."""

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from scripts.pia import audit_declarations as audit
from scripts.pia.audit_supplemental import PLACEHOLDERS
from tests.pia.test_audit_supplemental import ALIAS, STEP, D, entry

X = "a0f001"
Y = "a0f002"
ONE = n_number_to_icao("N1")
TWO = n_number_to_icao("N2")
C = pl.col


def data():
    source = pl.DataFrame(
        {
            "pia_icao": [ALIAS, X, Y],
            "predicted_icao": [TWO, TWO, ONE],
            "in_catalogue": [True, True, False],
            "flight_count": [12, 0, 8],
        }
    )
    answers = pl.DataFrame(
        {
            "pia_icao": [ALIAS, Y],
            "predicted_icao": [ONE, TWO],
            "in_catalogue": [True, False],
        }
    )
    return source, answers


def roster():
    return audit.population(*data())


def ledger(*entries):
    return pl.DataFrame(entries)


def test_uses_accepted_export_and_preserves_all_aliases():
    review, table = audit.report(
        roster(),
        ledger(
            entry(target=ONE),
            entry(target=TWO, registration=False),
            entry("other", target=ONE, pia_icao=X, primary=X),
        ),
    )
    assert review["pia_icao"].to_list() == [ALIAS, X, Y]
    assert review["predicted_icao"].to_list() == [ONE, None, TWO]
    assert review["filing_ids"].to_list() == [1, 1, 0]
    assert review["agreeing_events"].to_list() == [1, 0, 0]
    assert review["agreeing_registration"].to_list() == [True, False, False]
    assert review["alternatives"].to_list() == [1, 0, 0]
    assert review["to_review"].to_list() == [1, 0, 0]
    assert review["clean_candidates"].to_list() == [2, 1, 0]
    assert table["other_lookups"].to_list() == [0, 1, 1]
    assert table["distant"].null_count() == 3
    assert table["same_airframe"].null_count() == 3


def test_two_fields_on_different_flights_are_not_joint():
    cases = [
        entry("a", target=TWO, equipment=False),
        entry("b", target=TWO, registration=False),
        entry("c", target=TWO, equipment=False),
    ]
    review, table = audit.report(roster(), ledger(*cases))
    assert table["clean_events"].item() == 3 and table["registration_days"].item() == 1
    assert not table["registration_test"].item()
    assert not review["registrations_to_review"].sum()
    later = entry("d", day=D + STEP, target=TWO, equipment=False)
    review, table = audit.report(roster(), ledger(*cases, later))
    assert (
        table["registration_test"].item()
        and review["registrations_to_review"].sum() == 1
    )


def test_no_candidate_is_distinct_from_no_filing():
    events = ledger(
        entry("self", target=ALIAS),
        entry("other_alias", target=X),
        entry("foreign", target="ca0001"),
        entry("example", target=min(PLACEHOLDERS)),
    )
    review, table = audit.report(roster(), events)
    assert table.is_empty()
    assert review["filing_ids"].to_list() == [4, 0, 0]
    assert review["other_alias_ids"].to_list() == [1, 0, 0]
    assert review["outside_us_ids"].to_list() == [1, 0, 0]
    assert review["alternatives"].sum() == 0


def test_ambiguous_identifiers_cannot_supply_a_second_registration_day():
    events = ledger(
        entry("both", target=TWO, equipment=False),
        entry("both", target="ca0001", registration=False),
        entry("next", day=D + STEP, target=TWO, equipment=False, address_n=2),
    )
    review, table = audit.report(roster(), events)
    assert review["filing_ids"].to_list() == [2, 0, 0]
    assert review["outside_us_ids"].to_list() == [1, 0, 0]
    assert table["clean_days"].item() == 2
    assert table["registration_days"].item() == 1
    assert table["multiple_events"].item() == 1
    assert table["to_review"].item() and not table["registration_test"].item()
    assert not review["agreeing_registration"].any()
    blank, _ = audit.report(roster(), events.clear())
    assert blank["filing_ids"].to_list() == [0, 0, 0]


def test_keep_weak_or_ambiguous_observations():
    review, table = audit.report(
        roster(),
        ledger(
            entry("weak", target=TWO, clean=False, alias_reports=19),
            entry("ambiguous", target=ONE, registration=False, reg_n=2),
        ),
    )
    assert table["clean_events"].to_list() == [1, 0]
    assert review["multiple_fields"].sum() == 1
    assert review["ordinary_candidates"].sum() == 2
    assert review["clean_candidates"].sum() == 1
    assert review["alternatives"].sum() == 0


def positions(flight, reported):
    return pl.DataFrame(
        {
            "group": ["alias"],
            "primary": [ALIAS],
            "target": [TWO],
            "flights_minutes": [4],
            "flights_far": [flight],
            "report_minutes": [4],
            "report_far": [reported],
        }
    )


def test_overlapping_minute_sets_are_not_added():
    raw = ledger(entry(target=TWO))
    a, b = audit.report(roster(), raw, comparisons=positions(2, 2))
    assert a["to_review"].sum() == 1 and not b["distant"].item()
    a, b = audit.report(roster(), raw, comparisons=positions(3, 2))
    assert a["to_review"].sum() == 0 and b["distant"].item()
    assert a["alternatives"].sum() == 1 and a["alternatives_distant"].sum() == 1
    none = positions(0, 0).with_columns(
        pl.lit(0).alias("flights_minutes"), pl.lit(0).alias("report_minutes")
    )
    _, b = audit.report(roster(), raw, comparisons=none)
    assert b["distant"].item() is None
    for invalid in (
        positions(9, 0),
        none.with_columns(flights_far=pl.lit(0.5)),
        none.with_columns(primary=pl.lit("bad")),
        pl.concat([none, none]),
    ):
        with pytest.raises(ValueError, match="position"):
            audit.report(roster(), raw, comparisons=invalid)


def test_shared_airframe_requires_unambiguous_register():
    reg = pl.DataFrame(
        {
            "icao": [ONE, TWO],
            "registration_number": ["N1", "N2"],
            "aircraft_manufacturer": ["M", "M"],
            "aircraft_model": ["K", "K"],
            "openairframes_id": ["ID", "ID"],
            "serial_number": ["33", "33"],
        }
    )
    raw = ledger(entry(target=TWO))
    result, pairs = audit.report(roster(), raw, register=reg)
    assert pairs["same_airframe"].item()
    assert result["alternatives"].sum() == 1 and result["to_review"].sum() == 0
    uncertain = pl.concat([reg, reg.tail(1).with_columns(serial_number=pl.lit("44"))])
    result, pairs = audit.report(roster(), raw, register=uncertain)
    assert pairs["same_airframe"].item() is None
    assert result["to_review"].sum() == 1


def test_refuse_mismatched_or_duplicate_inputs():
    source, lookups = data()
    with pytest.raises(ValueError, match="Duplicate or invalid"):
        audit.population(pl.concat([source, source.head(1)]), lookups)
    with pytest.raises(ValueError, match="outside"):
        audit.population(source, lookups.with_columns(in_catalogue=~C("in_catalogue")))
    with pytest.raises(ValueError, match="ordinary lookup"):
        audit.population(source, lookups.with_columns(predicted_icao=pl.lit(X)))
    with pytest.raises(ValueError, match="flight counts"):
        audit.population(source.with_columns(flight_count=pl.lit(1.5)), lookups)
    with pytest.raises(ValueError, match="Duplicate supplemental"):
        audit.report(roster(), ledger(entry(), entry()))


def test_export_does_not_overwrite_inputs(tmp_path):
    final = tmp_path / "final"
    final.mkdir()
    source, lookups = data()
    source.write_csv(final / "diagnostics.csv")
    lookups.write_csv(final / "uncontested.csv")
    path = tmp_path / "ledger.parquet"
    ledger(entry(target=TWO)).write_parquet(path)
    output = tmp_path / "review"
    audit.run(tmp_path, path, output)
    counts = pl.read_csv(output / "counts.csv")
    assert counts["aliases"].sum() == 3 and counts["flights"].sum() == 20
    assert counts["alternatives"].sum() == 1
    assert pl.read_csv(output / "review.csv").height == 3
    assert pl.read_parquet(output / "candidates.parquet")["to_review"].item()
    with pytest.raises(FileExistsError):
        audit.run(tmp_path, path, output)
