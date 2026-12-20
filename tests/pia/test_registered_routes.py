from itertools import pairwise

import polars as pl
import pytest

from pia.altimetry import Altitudes
from pia.anchors import Confirmations
from pia.equipment import Profile
from pia.history import HistoryIndex, histories, prepare_history
from pia.registered_routes import repeated_routes, route_series

DAY = 86_400_000


def _legs(code, day, stops, interval=2, *, prefix="ABC", number=10):
    locations = {"H": 0, "A": 27, "B": 12, "C": 5, "X": 7}
    for n, (a, b) in enumerate(pairwise(stops)):
        start = (day + interval * n) * DAY
        yield {
            "icao": code,
            "takeoff_time": start,
            "landing_time": start + DAY // 6,
            "takeoff_airport_ident": a,
            "landing_airport_ident": b,
            "first_lat": locations[a],
            "first_lon": 2.0,
            "last_lat": locations[b],
            "last_lon": 2.0,
            "callsign": f"{prefix}{number}",
            "category": "A2",
        }


def _frame(rows):
    return pl.DataFrame(rows).with_columns(
        pl.col("takeoff_time", "landing_time").cast(pl.Datetime("ms"))
    )


def _check(issue=""):
    journey = "H" + "AHAHBHAHCH" * 2 + "A"
    ordinary = _frame([*_legs("root", 0, journey, 1), *_legs("root", 220, "AHAH")])
    prior = "ABCBAHAHAHA" if issue != "other_trip" else "ABXBAHAHAHA"
    records = [
        *_legs("prior", 30, prior, number=11),
        *_legs("direct", 70, "AHA", number=12),
        *_legs("left", 80, "AHAHAHAHAHA", 4, number=13),
        *_legs(
            "right",
            128,
            "AHAHABCBAHAHAH",
            3,
            prefix="DEF" if issue == "other_service" else "ABC",
            number=14,
        ),
        *_legs("last", 178, journey, number=15),
    ]
    if issue == "rival":
        records.extend(_legs("rival", 85, "AHAHAHAHAHA", 4, number=16))
    if issue == "position":
        next(r for r in records if r["icao"] == "right")["first_lat"] += 1
    index = HistoryIndex(_frame(records))
    root = next(iter(histories(prepare_history(ordinary))))
    if issue == "busy":
        # These ordinary flights have unrelated flight IDs, and none is
        # an eligible anchor. They must still count towards route usage.
        traffic = _frame(
            [next(_legs(f"other{k}", 30, "CB", number=k + 100)) for k in range(11)]
        )
        index.pairs(prepare_history(traffic))
        assert index.route_users["B", "C"] == 11
    accepted = {"direct": "root", "prior": "root"}
    available = {"left", "right", "last"}
    forbidden = {"left": "root"} if issue == "hidden" else {}
    if issue == "ineligible":
        available.remove("left")
    alias = index.aliases
    profiles = dict.fromkeys([*alias, "root"], Profile(1, 2, 2, True, True, 450, 39000))
    if issue == "missing":
        del profiles["left"]
    data = [
        (h.icao, f.start // DAY, 10 if h.icao == "right" and issue == "bias" else 65)
        for h in [root, *alias.values()]
        for f in h.flights
        if h.icao != "right" or issue != "no_readings"
    ]
    offsets = Altitudes(
        pl.DataFrame(data, schema=["icao", "day", "offset_ft"], orient="row")
    )
    routes = repeated_routes(
        alias,
        {"root": root},
        {"direct": "root"},
        accepted,
        available,
        forbidden,
        profiles,
        offsets,
    )
    assert set(routes) == {"last"}
    proposals = Confirmations()
    proposals.independent("repeated_route", routes)
    proposals.together(
        "route_series",
        route_series(
            index,
            {"root": root},
            {} if issue == "no_witness" else {"prior": "root"},
            routes,
            accepted,
            available,
            forbidden,
            profiles,
            offsets,
        ),
    )
    return proposals


def test_route_series_checks_complete_gap_and_preserves_independent_return():
    checks = _check()
    answers = checks.supported()
    assert set(answers) == {"last", "left", "right"}
    for code in ("left", "right"):
        reason, proof, source = answers[code]
        assert (reason, proof.real, source) == ("route_series", "root", "direct")
        assert proof.matches == proof.switches == 2
        assert list(checks.supported({code})) == ["last"]
    assert checks.supported({"last"}) == {}


@pytest.mark.parametrize(
    "issue",
    [
        "busy",
        "other_trip",
        "no_witness",
        "missing",
        "bias",
        "no_readings",
        "rival",
        "hidden",
        "ineligible",
        "position",
        "other_service",
    ],
)
def test_route_series_rejects_missing_or_disputed_links(issue):
    assert list(_check(issue).supported()) == ["last"]
