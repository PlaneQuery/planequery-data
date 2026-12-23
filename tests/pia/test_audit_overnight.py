from datetime import date, datetime, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from pia.history import History, Leg
from scripts.pia import audit_overnight as audit

D = date(2025, 1, 11)
DAY = timedelta(days=1)
ALIAS = "a00077"
REG = "N987Q"
TARGET = n_number_to_icao(REG)


def test_midnight_chain():
    pairs = [(D + DAY, D + 3 * DAY), (D, D + DAY), (D + 4 * DAY, D + 5 * DAY), (D, D)]
    got = audit.components(pairs)
    assert len(got) == 6
    assert got[D + 2 * DAY] == got[D] == (D, D + 3 * DAY)
    assert got[D + 4 * DAY] == (D + 4 * DAY, D + 5 * DAY)
    assert audit.components([(D, D)]) == {}
    with pytest.raises(ValueError, match="Invalid flight"):
        audit.components([(D, D - DAY)])


def test_support_resets_on_conflicts_not_unknown_days():
    span = audit.Interval(D, D + DAY)
    dates = {D + i * DAY: TARGET for i in (-10, -4, -2, 0, 1, 5, 10)}
    claims = {d: {v} for d, v in dates.items()}
    assert audit.support(span, TARGET, claims, dates) == (3, 2)
    claims[D - 3 * DAY] = {TARGET, "other"}
    claims[D + 9 * DAY] = {"other"}
    assert audit.support(span, TARGET, claims, dates) == (1, 1)
    claims[D + DAY].add("other")
    assert audit.support(span, TARGET, claims, dates) is None


def flight(i=ALIAS, start=86_000_000, end=88_000_000):
    return Leg(i, start, end, "KAAA", "KBBB", 33, -118, 35, -117, "XYZ123", "A1", False)


def test_chronology_multiple_anchors():
    leg = flight()
    near = flight(TARGET, leg.end, leg.end + 1000)._replace(
        first_lat=35, first_lon=-117
    )
    assert audit.chronology([leg], [History([near])]) is None
    overlap = near._replace(icao="a98765", start=leg.end - 1)
    assert (
        audit.chronology([leg], [History([near]), History([overlap])])
        == "overlap_or_category"
    )
    assert (
        audit.chronology([leg], [History([near._replace(category="A3")])])
        == "overlap_or_category"
    )
    assert (
        audit.chronology([leg], [History([near._replace(first_lon=120)])]) == "too_far"
    )
    assert audit.chronology([leg._replace(start=leg.end)], []) == "invalid_component"


def test_registration_status():
    def call(events):
        return audit.register_status(events, TARGET, audit.Interval(D, D + DAY))

    initial = (D - 60 * DAY, TARGET, D - 100 * DAY)
    assert call([]) == "no_earlier_record"
    assert call([initial]) == "supported"
    assert (
        call([initial, (D - 50 * DAY, "other", D - 90 * DAY)])
        == "different_registration"
    )
    assert call([initial, (D - 20 * DAY, TARGET, D - 20 * DAY)]) == "near_certificate"
    assert call([initial, (D + 31 * DAY, "other", None)]) == "near_change"
    assert call([initial, (D + 32 * DAY, "other", None)]) == "supported"
    assert call([(D - 2 * DAY, TARGET, None)]) == "certificate_unknown"


def match():
    f = flight()
    return {
        "primary": ALIAS,
        "gufi": "one",
        "icao": ALIAS,
        "start": f.start,
        "end": f.end,
        "unique_route": True,
        "reconstructed": True,
        "addresses": 1,
        "pia": True,
        "callsign": f.callsign,
        "origin": f.origin,
        "dest": f.destination,
        "dep": f.start,
        "arr": f.end,
        "reg_n": 1,
        "address_n": 1,
        "address": ALIAS,
        "broadcast": None,
        "reg": REG,
        "model": "C172",
        "model_n": 1,
    }


@pytest.mark.parametrize(
    "update,status",
    [
        ({}, "precise"),
        ({"arr": 88_120_000}, "precise"),
        ({"arr": 88_120_001}, "route"),
        ({"dep": 85_100_000}, "route"),
        ({"dep": 85_099_999}, "unconfirmed"),
        ({"callsign": "XYZ12"}, "unconfirmed"),
        ({"origin": "KXYZ"}, "unconfirmed"),
        ({"addresses": 2}, "unconfirmed"),
        ({"primary": TARGET}, "unconfirmed"),
        ({"unique_route": False}, "unconfirmed"),
        ({"reconstructed": False}, "unconfirmed"),
        ({"reg_n": 2}, "conflict"),
        ({"reg": None, "reg_n": 0}, "unconfirmed"),
        ({"reg": None, "reg_n": 1}, "conflict"),
        ({"model_n": 2}, "conflict"),
        ({"model": None, "model_n": 0}, "precise"),
        ({"address_n": 0}, "conflict"),
        ({"address": "a99999"}, "conflict"),
        ({"address_n": 0, "address": None}, "precise"),
        ({"broadcast": "N911"}, "conflict"),
        ({"reg": "N12345"}, "conflict"),
    ],
)
def test_plan_evidence(update, status):
    assert (
        audit.plan_evidence(flight(), TARGET, {**match(), **update}, {ALIAS}) == status
    )


def test_reject_tied_plan(tmp_path):
    path = tmp_path / "plans.parquet"
    pl.DataFrame([match(), {**match(), "gufi": "two"}]).write_parquet(path)
    with pytest.raises(ValueError, match="repeated plan"):
        audit.read_plans(path, {ALIAS})


@pytest.fixture
def local(tmp_path):
    root = tmp_path / "flight/prepared"
    (root / "parts").mkdir(parents=True)
    (root / "manifest.json").write_text("{}")
    for folder in ["final", "per-flight", "tracked-signals"]:
        (tmp_path / folder).mkdir()
    days = [D - 2 * DAY, D, D, D + DAY, D + 3 * DAY]
    starts = [
        datetime.combine(day, datetime.min.time()) + timedelta(hours=h)
        for day, h in zip(days, [15, 10, 23, 5, 12])
    ]
    pia = pl.DataFrame(
        {
            "icao": [ALIAS] * 5,
            "callsign": [REG, REG, REG, "XYZ123", REG],
            "takeoff_time": starts,
            "landing_time": [s + timedelta(hours=1) for s in starts],
            "category": ["A1"] * 5,
        }
    ).with_columns(pl.col("takeoff_time", "landing_time").cast(pl.Datetime("ms")))
    pia.write_parquet(root / "pia.parquet")
    pia.clear().write_parquet(root / "parts/part=1.parquet")
    rows = pia.with_row_index("prepared_row").select(
        "prepared_row",
        "takeoff_time",
        "landing_time",
        pia_icao="icao",
        lookup_icao=pl.lit(None, pl.String),
        span_icao=pl.lit(None, pl.String),
        day_icao=pl.Series([TARGET, None, None, None, TARGET]),
        in_catalogue=pl.lit(True),
        radio_check=pl.Series(["direct", "relay_only", "direct", "direct", "direct"]),
        direct_positions=pl.Series([1, 0, 55, 2, 3]),
    )
    rows.write_parquet(tmp_path / "per-flight/flights.parquet")
    folder = tmp_path / "final"
    pl.DataFrame({"pia_icao": [ALIAS]}).write_csv(folder / "diagnostics.csv")
    declared = pl.DataFrame(
        {
            "pia_icao": [ALIAS] * 4,
            "day": sorted(set(days)),
            "observed_icao": [TARGET] * 4,
        }
    )
    declared.write_csv(folder / "unresolved_observations.csv")
    declared[[0, 3]].rename({"observed_icao": "predicted_icao"}).write_csv(
        folder / "registration_days.csv"
    )
    source = tmp_path / "tracked-signals"
    pl.DataFrame(
        {"pia_icao": [ALIAS], "day": [D + DAY], "callsign": [REG]}
    ).write_parquet(source / "callsigns.parquet")
    pl.DataFrame(
        schema={"pia_icao": pl.String, "day": pl.Date, "registration": pl.String}
    ).write_parquet(source / "combined_registrations.parquet")
    return pl.DataFrame(
        {
            "icao": [TARGET],
            "registration_number": [REG],
            "day": [D - 60 * DAY],
            "certificate_issue_date": [D - 90 * DAY],
            "aircraft_manufacturer": ["MODEL"],
            "aircraft_model": ["C172"],
            "serial_number": ["123"],
            "openairframes_id": ["MODEL|C172|123"],
        }
    )


def test_review_requires_flight_level_evidence(tmp_path, local):
    result = audit.audit(tmp_path, local)
    assert result["prepared_row"].to_list() == [1, 2, 3]
    assert result["crosses_midnight"].to_list() == [False, True, False]
    assert result["bracketed"].all()
    assert result["review"].to_list() == [
        "source",
        "callsign",
        "missing_flight_evidence",
    ]
    original = tmp_path / "per-flight/flights.parquet"
    pl.read_parquet(original).head(4).write_parquet(original)
    with pytest.raises(ValueError, match="full matching"):
        audit.audit(tmp_path, local)


def test_no_matching_dates_produce_empty_report(tmp_path, local):
    original = tmp_path / "per-flight/flights.parquet"
    pl.read_parquet(original).with_columns(day_icao=pl.lit(TARGET)).write_parquet(
        original
    )
    report = audit.audit(tmp_path, local)
    assert not len(report)
    assert report.schema == audit.SCHEMA


@pytest.mark.parametrize(
    "update,disputed",
    [
        ({"address": TARGET}, False),
        ({"address": None, "address_n": 0}, False),
        ({"address": "a99999"}, True),
        ({"address": ALIAS, "address_n": 2}, True),
        ({"reg": None, "reg_n": 0, "address": "a99999"}, True),
        ({"address": "a99999", "reconstructed": False}, False),
    ],
)
def test_other_leg_declaration_can_dispute_component(tmp_path, local, update, disputed):
    # The last leg in this two-day period has a service ID. Its plan
    # cannot add support to the previous leg, but can contradict it.
    start, end = (
        pl.read_parquet(tmp_path / "flight/prepared/pia.parquet")
        .select(pl.col("takeoff_time", "landing_time").dt.epoch("ms"))
        .row(3)
    )
    row = {**match(), "start": start, "end": end, **update}
    path = tmp_path / "plans.parquet"
    pl.DataFrame([row]).write_parquet(path)
    report = audit.audit(tmp_path, local, path)
    if disputed:
        assert report["review"].to_list() == ["disputed_component"] * 3
    else:
        assert report["review"][1] == "callsign"
        assert report["previous"].to_list() == [1] * 3
        assert report["following"].to_list() == [1] * 3


def test_other_ordinary_flight_excludes_entire_component(tmp_path, local):
    base = tmp_path / "flight/prepared"
    other = pl.read_parquet(base / "pia.parquet").slice(1, 1)
    other.with_columns(icao=pl.lit(TARGET)).write_parquet(base / "parts/part=1.parquet")
    assert (
        audit.audit(tmp_path, local)["timing"].to_list() == ["overlap_or_category"] * 3
    )
