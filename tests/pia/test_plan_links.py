from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise

import polars as pl
import pytest

from pia.anchors import Confirmations
from pia.equipment import Profile
from pia.history import histories, prepare_history
from pia.plan_links import corroborate_links
from pia.solver import Decision, IdentitySolver, Policy


def legs(icao, start, call="", airports="ABCDEA"):
    for day, (origin, destination) in enumerate(pairwise(airports), start):
        departure = datetime(2025, 1, 1, tzinfo=UTC).replace(tzinfo=None) + timedelta(
            days=day
        )
        yield {
            "icao": icao,
            "takeoff_time": departure,
            "landing_time": departure + timedelta(hours=2),
            "takeoff_airport_ident": origin,
            "landing_airport_ident": destination,
            "category": "A1",
            "callsign": call,
        }


def filing(alias="pia2", filed="pia1", **changes):
    return {
        "pia_icao": alias,
        "filed_icao": filed,
        "registered_icao": None,
        "departures": 4,
        "dates": 3,
        "precise": 2,
        **changes,
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_same_method_cannot_overwrite_a_disputed_member(reverse):
    solver = IdentitySolver(pl.DataFrame(legs("pia", 10)))
    solver.add_batch(pl.DataFrame(legs("real", 0)))
    e = solver.evidence["pia"][0]
    a, b = replace(e, pia="a"), replace(e, pia="b")
    groups = [
        {"pia": (e, "a"), "a": (a, "pia")},
        {"pia": (replace(e, real="rival"), "b"), "b": (b, "pia")},
    ]
    proposals = Confirmations()
    proposals.together("paired_filings", reversed(groups) if reverse else groups)
    assert not proposals.supported()
    proposals.independent("linked_plan", {"a": (a, "prior")})
    assert proposals.supported() == {"a": ("linked_plan", a, "prior")}


def test_an_overlap_cancels_only_groups_that_require_the_lost_match():
    solver = IdentitySolver(
        pl.DataFrame(
            [
                *legs("first", 10),
                *legs("second", 20),
                *legs("third", 30),
                *legs("locked", 10),
            ]
        )
    )
    solver.add_batch(pl.DataFrame(legs("real", 0)))
    a, b, c = (solver.evidence[i][0] for i in ("first", "second", "third"))
    choices = {i: Decision() for i in solver.index.aliases}
    choices["locked"] = Decision("real", "registration")
    proposals = Confirmations()
    proposals.together(
        "paired_filings",
        [
            {"first": (a, "second"), "second": (b, "first")},
            {"second": (b, "third"), "third": (c, "second")},
        ],
    )
    solver._apply_confirmations(choices, proposals, Policy(), {})
    assert choices["locked"].reason == "registration"
    assert choices["first"].reason == "alias_overlap"
    assert choices["second"].accepted and choices["second"].supporting_alias == "third"
    assert choices["third"].accepted and choices["third"].supporting_alias == "second"


def test_late_overlap_withdraws_transitive_support_without_raw_traces(monkeypatch):
    solver = IdentitySolver(
        pl.DataFrame(
            [
                *legs("parent", 10),
                *legs("child", 20),
                *legs("grandchild", 30),
                *legs("new", 10),
            ]
        )
    )

    def late_conflict(choices, *_):
        choices["parent"] = Decision("real", "history")
        choices["child"] = Decision("real", "linked_plan", supporting_alias="parent")
        choices["grandchild"] = Decision(
            "real", "continuation", supporting_alias="child"
        )
        choices["new"] = Decision("real", "registration")
        solver._reject_overlaps(choices)

    monkeypatch.setattr(solver, "_use_sequence_trips", late_conflict)
    result = solver.resolve()
    assert result.filter("accepted")["pia_icao"].to_list() == ["new"]
    assert dict(result.select("pia_icao", "reason").iter_rows()) == {
        "parent": "alias_overlap",
        "child": "conflicting_support",
        "grandchild": "conflicting_support",
        "new": "registration",
    }


def resolve(links, *, prior="N1", extra=(), start=50, route="ABCDEA", **kwargs):
    flights = [
        *legs("pia1", 10, prior),
        *legs("pia2", start, airports=route),
        *extra,
    ]
    solver = IdentitySolver(pl.DataFrame(flights), filing_links=pl.DataFrame(links))
    solver.add_batch(pl.DataFrame(legs("a00001", 0)))
    # Disable acceptance on the standalone history score for this test.
    result = solver.resolve(Policy(minimum_score=1000), **kwargs)
    return {row["pia_icao"]: row for row in result.iter_rows(named=True)}


@pytest.mark.parametrize(
    "link", [filing(), filing("pia1", "pia2"), filing(filed="A00001")]
)
def test_filed_evidence_needs_an_independent_identified_alias(link):
    match = resolve([link])["pia2"]
    assert match["reason"] == "linked_plan"
    assert match["predicted_icao"] == "a00001"
    assert match["supporting_alias"] == "pia1"
    assert match["margin"] is None
    assert not resolve([link], prior="")["pia2"]["accepted"]
    assert not resolve([link], forbidden_mapping={"pia2": "A00001"})["pia2"]["accepted"]


def paired_result(
    *, stop="Z", rival=False, changes=None, gear=True, forbidden=None, shuttle=False
):
    route = "HAHBHCHDHEHFH" + ("AHBHCHDHEHFH" if shuttle else "IJKLMNOPQRSH")
    records = [
        *legs("pia1", 26, "FLY11", airports=stop + route),
        *legs("pia2", 52, "FLY12", airports=route),
    ]
    link = filing(departures=8, dates=5, precise=3)
    link.update(changes or {})
    solver = IdentitySolver(pl.DataFrame(records), filing_links=pl.DataFrame([link]))
    for code in ("a00001", "a00002") if rival else ("a00001",):
        solver.add_batch(pl.DataFrame(legs(code, 0, airports=route + stop)))
    profiles = dict.fromkeys(
        ("pia1", "pia2", "a00001"), Profile(1, 2, 1, True, True, 280, 14000)
    )
    # Isolate the filing rule from the standalone score and leave a
    # possible second aircraft without a profile to test ambiguity.
    return solver.resolve(
        Policy(minimum_score=1000),
        profiles if gear else {},
        forbidden_mapping=forbidden,
    ).sort("pia_icao")


def test_two_filed_periods_require_an_independent_ordinary_handoff():
    result = paired_result()
    assert result["predicted_icao"].to_list() == ["a00001", "a00001"]
    assert result["reason"].to_list() == ["paired_filings", "paired_filings"]
    assert result["supporting_alias"].to_list() == ["pia2", "pia1"]


@pytest.mark.parametrize(
    "options",
    [
        {"stop": "H"},
        {"shuttle": True},
        {"rival": True},
        {"gear": False},
        {"changes": {"precise": 1}},
        {"changes": {"dates": 2}},
        {"changes": {"registered_icao": "a00002"}},
        {"forbidden": {"pia1": "a00001"}},
        {"forbidden": {"pia2": "a00001"}},
    ],
)
def test_link_alone_cannot_resolve_two_weak_histories(options):
    assert not paired_result(**options)["accepted"].any()


@pytest.mark.parametrize(
    "links",
    [
        [filing(registered_icao="a00002")],
        [filing(), filing(filed="a00002")],
        [filing(dates=1)],
        [filing(departures=2, dates=2)],
        [filing(precise=0)],
    ],
)
def test_conflicting_or_insufficient_filings_do_not_identify_an_aircraft(links):
    assert not resolve(links)["pia2"]["accepted"]


def test_independent_filings_can_explain_a_gap_but_cannot_supply_missing_links():
    extra = list(legs("pia3", 135))
    first = filing()
    assert not resolve([filing("pia3")], extra=extra)["pia3"]["accepted"]
    combined = resolve([first, filing("pia3")], extra=extra)
    assert all(combined[i]["accepted"] for i in ("pia1", "pia2", "pia3"))
    chain = resolve([first, filing("pia3", "pia2")], extra=extra)
    assert chain["pia2"]["accepted"]
    assert not chain["pia3"]["accepted"]
    unrelated = resolve([first, filing("pia3")], route="AXYZWA", extra=extra)
    assert not unrelated["pia2"]["accepted"]
    assert not unrelated["pia3"]["accepted"]


def test_overlapping_and_incompatible_links_remain_unresolved():
    for start in (0, 10):
        assert not resolve([filing()], start=start)["pia2"]["accepted"]
    conflict = resolve([filing(), filing("pia3")], extra=legs("pia3", 50))
    assert conflict["pia1"]["accepted"]
    assert not conflict["pia2"]["accepted"]
    assert not conflict["pia3"]["accepted"]
    profiles = {
        "pia2": Profile(1, 2, 2, False, False, 150, 8000),
        "a00001": Profile(1, 3, 1, True, True, 450, 40000),
    }
    assert not resolve([filing()], profiles=profiles)["pia2"]["accepted"]


def test_profile_change_requires_an_independent_handover_between_aliases():
    observed = Profile(1, 2, 2, False, True, 300, 25000)
    old = Profile(1, 2, 2, False, False, 300, 20000)

    def check(*, start=20, other=observed, ordinary=old, distinct=True):
        rows = []
        for code, day in (("pia1", 10), ("pia2", start)):
            for k, row in enumerate(legs(code, day, "FLY101")):
                if k == 0 and (code == "pia1" or distinct):
                    row["callsign"] = "FLY102"
                rows.append(row)
        aliases = {h.icao: h for h in histories(prepare_history(pl.DataFrame(rows)))}
        root = next(histories(prepare_history(pl.DataFrame(legs("r", 0)))))
        return corroborate_links(
            pl.DataFrame([filing()]),
            aliases,
            {"r": root},
            {"pia1": "r"},
            {"pia1": "r"},
            {"pia2"},
            {},
            {"r": ordinary, "pia1": other, "pia2": observed},
        )

    assert check()["pia2"][1] == "pia1"
    assert not check(other=None)
    assert not check(start=45)
    assert not check(distinct=False)
    assert not check(ordinary=Profile(1, 1, 2, False, False, 300, 20000))


def test_rotation_only_explains_a_gap_for_its_own_parent():
    rows = pl.DataFrame(
        [
            *legs("a00001", 0),
            *legs("pia1", 10),
            *legs("pia2", 50),
            *legs("pia3", 135),
        ]
    )
    aliases = {h.icao: h for h in histories(prepare_history(rows))}
    ordinary = {"a00001": aliases.pop("a00001")}

    def check(witness, parent):
        return corroborate_links(
            pl.DataFrame([filing("pia3", witness)]),
            aliases,
            ordinary,
            {"pia1": "a00001"},
            {"pia1": "a00001", "pia2": "a00001"},
            {"pia3"},
            {},
            {},
            rotations={"pia2": parent},
        )

    assert not check("pia1", "elsewhere")
    assert not check("pia2", "pia1")
    result = check("pia1", "pia1")
    assert result["pia3"][1] == "pia1"


def test_incompatible_previously_accepted_occupant_blocks_link():
    extra = [{**flight, "category": "A3"} for flight in legs("pia3", 25, "N1")]
    result = resolve([filing()], extra=extra)
    assert result["pia3"]["reason"] == "registration"
    assert not result["pia2"]["accepted"]
