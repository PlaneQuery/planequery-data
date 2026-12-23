"""Compare retained PIA lookups with a local ledger of filing declarations.

Also retain aliases with no lookup or no reports. The comparison measures
the consistency of evidence. The reports can share errors with the solver.
"""

import argparse
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.airframes import read_register, registered_airframes
from scripts.pia.audit_supplemental import KEY, SOURCES, declarations

C = pl.col
ALIAS = "pia_icao"
LOOKUP = "predicted_icao"
PAIR = [ALIAS, "other"]
HEX = r"^[0-9a-f]{6}$"


def population(diagnostics: pl.DataFrame, lookups: pl.DataFrame) -> pl.DataFrame:
    """Use the entire observed population and the retained export only."""
    roster = diagnostics.select(ALIAS, "in_catalogue", "flight_count")
    subset = lookups.select(ALIAS, LOOKUP, "in_catalogue")
    for frame in (roster, subset):
        if (
            frame[ALIAS].n_unique() != len(frame)
            or not frame[ALIAS].str.contains(HEX).fill_null(False).all()
        ):
            raise ValueError("Duplicate or invalid alias")
        if (
            frame["in_catalogue"].dtype != pl.Boolean
            or frame["in_catalogue"].has_nulls()
        ):
            raise ValueError("Missing or invalid catalogue membership")
    counts = roster["flight_count"]
    if not counts.dtype.is_integer() or counts.has_nulls() or (counts < 0).any():
        raise ValueError("Invalid flight counts")
    if subset.filter(
        ~C(LOOKUP).str.contains(HEX).fill_null(False)
        | C(LOOKUP).is_in(roster[ALIAS].implode())
    ).height:
        raise ValueError("Invalid ordinary lookup address")
    if subset.join(roster, on=[ALIAS, "in_catalogue"], how="anti").height:
        raise ValueError("Lookup outside the supplied population")
    return roster.join(
        subset.drop("in_catalogue"), on=ALIAS, how="left", validate="1:1"
    ).sort(ALIAS)


def _positions(table: pl.DataFrame | None) -> pl.DataFrame:
    """The two sets of UTC minute bins can overlap. Never sum them."""
    cols = ["flights_minutes", "flights_far", "report_minutes", "report_far"]
    if table is None:
        return pl.DataFrame(
            schema={
                ALIAS: pl.String,
                "other": pl.String,
                **dict.fromkeys(cols, pl.UInt32),
            }
        )
    frame = table.filter(C("group") == "alias").select(
        *cols, pia_icao="primary", other="target"
    )
    if (
        frame.n_unique(PAIR) != len(frame)
        or any(not frame[k].dtype.is_integer() for k in cols)
        or frame.filter(
            pl.any_horizontal(~C(k).str.contains(HEX).fill_null(False) for k in PAIR)
            | pl.any_horizontal(C(k).is_null() | (C(k) < 0) for k in cols)
            | (C("flights_minutes") < C("flights_far"))
            | (C("report_minutes") < C("report_far"))
        ).height
    ):
        raise ValueError("Invalid or duplicate position comparisons")
    return frame


def candidates(roster, identified, register=None, comparisons=None):
    """Keep weak, repeated and conflicting evidence on separate rows by target."""
    # A flight identifier can contribute at most one observation per proposed
    # address. Agreement on registration and equipment must be on the same one.
    entries = identified.filter("claimed", "ordinary")
    clean = C("clean")
    single = clean & ~C("multiple")
    stats = entries.group_by(PAIR).agg(
        events=pl.len(),
        first=C("day").min(),
        last=C("day").max(),
        clean_events=clean.sum(),
        clean_days=C("day").filter(clean).n_unique(),
        registration_days=C("day").filter(single & C("registration")).n_unique(),
        equipment_days=C("day").filter(single & C("equipment")).n_unique(),
        joint_events=(single & C("registration") & C("equipment")).sum(),
        multiple_events=C("multiple").sum(),
        clean_traced=(clean & C("own_strict")).sum(),
        **{key: C(key).sum() for key in SOURCES},
    )
    assigned = roster.drop_nulls(LOOKUP).group_by(LOOKUP).len("aliases")
    names = (
        stats.join(roster.select(ALIAS, LOOKUP), on=ALIAS, validate="m:1")
        .join(assigned, left_on="other", right_on=LOOKUP, how="left", validate="m:1")
        .with_columns(
            other_lookups=C("aliases").fill_null(0)
            - (C("other") == C(LOOKUP)).fill_null(False).cast(pl.UInt32)
        )
        .drop("aliases")
    )
    codes = set(names["other"]) | set(names[LOOKUP].drop_nulls())
    keys = {} if register is None else registered_airframes(register, codes)
    common = [
        keys[a] == keys[b] if a in keys and b in keys else None
        for a, b in names.select(LOOKUP, "other").iter_rows()
    ]
    paired = names.with_columns(
        same_airframe=pl.Series(common, dtype=pl.Boolean),
        agrees=C("other") == C(LOOKUP),
        registration_test=(C("registration_days") >= 2) | (C("joint_events") > 0),
    ).join(_positions(comparisons), on=PAIR, how="left", validate="1:1")
    measured = pl.max_horizontal("flights_minutes", "report_minutes") > 0
    distant = pl.max_horizontal("flights_far", "report_far") >= 3
    return paired.with_columns(distant=pl.when(measured).then(distant)).sort(PAIR)


def report(roster, ledger, *, register=None, comparisons=None):
    """Never consult a historical reference or use an alternative as a lookup."""
    aliases = set(roster[ALIAS])
    evidence = declarations(ledger, aliases)
    pairs = candidates(roster, evidence, register, comparisons)
    # An identifier may have several proposals and the sets can overlap.
    # Count only the distinct identifiers in each group. Neither group
    # contributes a US registration to the ordinary candidate table.
    other_alias = C("other").is_in(sorted(aliases))
    outside = (
        evidence.filter("claimed", "clean", ~C("ordinary"))
        .group_by(ALIAS)
        .agg(
            other_alias_ids=C("gufi").filter(other_alias).n_unique(),
            outside_us_ids=C("gufi").filter(~other_alias).n_unique(),
        )
    )
    counts = (
        ledger.unique(KEY)
        .group_by(ALIAS)
        .agg(
            filing_ids=pl.len(),
            clean_ids=C("clean").sum(),
            traced_ids=(C("clean") & C("own_strict")).sum(),
            multiple_fields=((C("reg_n") > 1) | (C("address_n") > 1)).sum(),
        )
    )
    admitted = C("clean_events") > 0
    hit = admitted & C("agrees")
    rival = admitted & ~C("agrees")
    # A missing comparison is inconclusive. Preserve it in the review set.
    inspect = (
        rival & ~C("distant").fill_null(False) & ~C("same_airframe").fill_null(False)
    )
    pairs = pairs.with_columns(to_review=inspect.fill_null(False))
    grouped = pairs.group_by(ALIAS).agg(
        ordinary_candidates=pl.len(),
        clean_candidates=admitted.sum(),
        agreeing_events=C("clean_events").filter(hit).sum(),
        agreeing_traced=C("clean_traced").filter(hit).sum(),
        agreeing_registration=C("registration_test").filter(hit).any(),
        alternatives=rival.sum(),
        alternatives_with_registration=(rival & C("registration_test")).sum(),
        alternatives_distant=(rival & C("distant")).sum(),
        alternatives_same_airframe=(rival & C("same_airframe")).sum(),
        to_review=C("to_review").sum(),
        registrations_to_review=(C("to_review") & C("registration_test")).sum(),
    )
    review = roster
    for frame in (counts, outside, grouped):
        review = review.join(frame, on=ALIAS, how="left", validate="1:1").with_columns(
            pl.col(frame.columns).exclude(ALIAS).fill_null(strategy="zero")
        )
    return review.sort(ALIAS), pairs


def run(
    study: Path,
    ledger: Path,
    output: Path,
    aircraft_register: Path | None = None,
    comparisons: Path | None = None,
):
    final = study / "final"

    def read(name):
        return pl.read_csv(
            final / name,
            infer_schema_length=None,
            schema_overrides={
                ALIAS: pl.String,
                LOOKUP: pl.String,
                "in_catalogue": pl.Boolean,
            },
        )

    roster = population(read("diagnostics.csv"), read("uncontested.csv"))
    register = None if aircraft_register is None else read_register(aircraft_register)
    traces = None if comparisons is None else pl.read_parquet(comparisons)
    review, pairs = report(
        roster, pl.read_parquet(ledger), register=register, comparisons=traces
    )
    summary = (
        review.with_columns(assigned=C(LOOKUP).is_not_null())
        .group_by("in_catalogue", "assigned")
        .agg(
            aliases=pl.len(),
            flights=C("flight_count").sum(),
            **{
                k: (C(k) > 0).sum()
                for k in [
                    "filing_ids",
                    "clean_ids",
                    "traced_ids",
                    "multiple_fields",
                    "other_alias_ids",
                    "outside_us_ids",
                    "ordinary_candidates",
                    "clean_candidates",
                    "agreeing_events",
                    "agreeing_traced",
                    "alternatives",
                    "alternatives_with_registration",
                    "alternatives_distant",
                    "alternatives_same_airframe",
                    "to_review",
                    "registrations_to_review",
                ]
            },
            agreeing_registration=C("agreeing_registration").sum(),
        )
        .sort("in_catalogue", "assigned")
    )
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    review.write_csv(output / "review.csv")
    pairs.write_parquet(output / "candidates.parquet")
    summary.write_csv(output / "counts.csv")
    print(
        summary.select(
            "in_catalogue",
            "assigned",
            "aliases",
            "agreeing_events",
            "alternatives",
            "to_review",
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aircraft-register", type=Path)
    parser.add_argument(
        "--comparisons",
        type=Path,
        help="Optional direct-position comparisons in Parquet",
    )
    run(**vars(parser.parse_args()))
