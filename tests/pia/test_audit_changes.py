from datetime import date, timedelta

import numpy as np
import pytest

from aircraft.registration import n_number_to_icao
from pia.history import _DAY_MS, History, Leg
from pia.registration_days import self_identified
from scripts.pia import audit_changes as changes


def trips(call, day, *, count=12, offset=0, category="A2", spokes="BCDE"):
    code = n_number_to_icao(call) if call else "alias"
    legs = []
    for i in range(count):
        start = (day + i) * _DAY_MS
        dest = spokes[i % len(spokes)]
        for a, b in (("H", dest), (dest, "H")):
            x, y = (offset, offset + 3) if a == "H" else (offset + 3, offset)
            legs.append(
                Leg(
                    code,
                    start,
                    start + 3600000,
                    a,
                    b,
                    0,
                    x,
                    0,
                    y,
                    call,
                    category,
                    bool(call),
                )
            )
            start += 7200000
    return History(legs)


class Scores:
    def __init__(self, values):
        self.values = values

    def scores(self, evidence):
        assert len(evidence) == len(self.values)
        return np.array(self.values)


def test_airframe_only_requires_support_from_both_registrations():
    alias, old, new = trips("", 20), trips("N101", 1), trips("N102", 40)
    assert all(map(changes.eligible, (alias, old, new)))
    assert not self_identified(alias)
    assert self_identified(old)
    assert not self_identified(History(old.flights[:2]))
    assert not self_identified(History(old.flights, {"N103"}))
    assert not changes.eligible(trips("N101", 1, spokes="BCD"))
    assert not changes.inside(alias, old, trips("N102", 25))
    assert not changes.inside(alias, old, trips("N102", 160))
    assert not changes.inside(alias, old, trips("N102", 40, category="A1"))
    assert not changes.matches(alias, trips("N101", 1, offset=1), new)
    assert not changes.matches(alias, old, trips("N102", 40, spokes="FGIJ"))
    for weak in (0.0, 1.49, float("nan")):
        assert changes.audit([alias], [(old, new)], Scores([2, weak])) == (1, [])
    n, options = changes.audit([alias], [(old, new)], Scores([1.5, 2]))
    assert n == 1
    frame = changes.report(options)
    assert "predicted_icao" not in frame.columns
    epoch = date(1970, 1, 1)
    assert frame.rows() == [
        (
            "alias",
            old.icao,
            new.icao,
            epoch + timedelta(days=12),
            epoch + timedelta(days=40),
            5,
            4,
        )
    ]


def test_neither_alias_nor_registration_can_have_multiple_explanations():
    alias, old, new = trips("", 20), trips("N101", 1), trips("N102", 40)
    first = (alias, old, new)
    for rival in (
        (alias, trips("N103", 1), trips("N104", 40)),
        (trips("N103", 20), old, trips("N104", 40)),
        (trips("N103", 20), trips("N104", 1), new),
        (trips("N103", 60), new, trips("N104", 80)),
    ):
        assert changes.report([first, rival]).is_empty()


@pytest.mark.parametrize("earlier", [True, False])
@pytest.mark.parametrize("omit", [0, 1])
def test_validation_separates_flights_and_strips_identifiers(
    monkeypatch, earlier, omit
):
    old, new = trips("N101", 1), trips("N102", 40)
    source = old if earlier else new
    kept, alias = changes.split(source, earlier, omit, "trial")
    assert alias.icao == "trial" and not alias.callsigns and not alias.ladd
    assert len(kept.flights) + len(alias.flights) == len(source.flights) - omit
    past, future = (kept, alias) if earlier else (alias, kept)
    assert past.flights[-1].end < future.starts[0]
    assert not changes.split(trips("N103", 1, count=9), earlier, omit, "short")

    def signatures(root, *, masked, labels):
        assert labels.rows() == [("hidden-0", source.icao)]
        assert set(masked["icao"]) == {"hidden-0", source.icao}
        assert len(masked) == len(source.flights) - omit
        return Scores([2.0, 2.0])

    monkeypatch.setattr(changes, "load_signatures", signatures)
    assert changes.validate([(old, new)], None, earlier, omit) == {
        "cases": 1,
        "comparisons": 1,
        # Removing a return flight leaves a 333 km discontinuity.
        "assigned": 1 - omit,
        "errors": 0,
        "substitutes": 0,
    }
