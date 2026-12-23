from datetime import date, timedelta

import polars as pl
import pytest

from aircraft.registration import n_number_to_icao
from scripts.pia import audit_performance as audit


def days(code, statuses, speeds=None):
    return pl.DataFrame(
        {
            "icao": [code] * len(statuses),
            "day": [date(2026, 1, 1) + timedelta(days=i) for i in range(len(statuses))],
            "nic_baro": statuses,
            "p95_gs": speeds if speeds is not None else [100.0] * len(statuses),
        },
        schema_overrides={"nic_baro": pl.Float64, "p95_gs": pl.Float64},
    )


def test_missing_observations_and_equal_day_weights():
    source = pl.concat(
        [
            days(
                "a00001",
                [0] * 5 + [None],
                [10.0, 30.0, float("nan"), None, 20.0, float("inf")],
            ),
            days("a00002", [1, 1, 1, 1, None, None]),
            days("a00003", [1, 1, 1, 0, 1, 1]),
            days("a00004", [0.5] * 5),
            days("a00005", [None] * 5, [None] * 5),
        ]
    )
    rows = audit.profiles(source.lazy()).sort("icao")
    assert rows["constant_nic_baro"].to_list() == [0, None, None, None, None]
    assert rows["speed_days"].to_list() == [3, 6, 6, 5, 0]
    assert rows["typical_kt"].to_list() == [20.0, 100.0, 100.0, 100.0, None]
    with pytest.raises(ValueError, match="daily record"):
        audit.profiles(pl.concat([source, source.head(1)]).lazy())


def test_register_consistency_and_reuse():
    def reg(tail, serial, key, code=None):
        return (code or n_number_to_icao(tail), tail, "MAKE", "a-B/2", serial, key)

    register = pl.DataFrame(
        [
            reg("N101", "1", "a"),
            reg("N101", "1", "a"),
            reg("N102", "2", "b"),
            reg("N102", "3", "c"),
            reg("N103", "UNKNOWN", "d"),
            reg("N104", "4", "e", "a00001"),
            reg("N105", "5", "f"),
            reg("N106", "5", "f"),
            reg("N107", "7", "g"),
            reg("N108", "8", "h"),
        ],
        schema=[
            "icao",
            "registration_number",
            "aircraft_manufacturer",
            "aircraft_model",
            "serial_number",
            "openairframes_id",
        ],
        orient="row",
    )
    roster = audit.registrations(register)
    assert sorted(roster["key"]) == ["a", "f", "f", "g", "h"]
    assert set(roster["model"]) == {"AB2"}
    data = audit.profiles(
        pl.concat(
            [
                days(n_number_to_icao(f"N{n}"), [0] * (4 if n == 107 else 5))
                for n in range(101, 109)
            ]
        ).lazy()
    )
    panel = audit.panel(roster, data, {n_number_to_icao("N108")})
    assert panel == {"AB2": [(100.0, n_number_to_icao("N101"))]}


def test_remove_both_sides_before_counting_and_ranking():
    peers = [(float(i), str(i)) for i in range(21)]
    assert audit.benchmark(peers, "0", "20") == (19, None)
    assert audit.benchmark(peers, "0", "foreign") == (20, 19.0)
    assert audit.benchmark(peers, "20", "20") == (20, 18.0)
    assert audit.benchmark(peers, "outside", "foreign") == (21, 19.0)
    assert audit.benchmark([(10.0, code) for _, code in peers], "1", "1") == (20, 10.0)


def decisions(directory):
    ids = pl.DataFrame(
        {
            "pia_icao": ["a00101", "a00102", "a00103"],
            "predicted_icao": ["a00201", "a00202", "a00203"],
            "reason": ["history", "registration", "weak_evidence"],
            "in_catalogue": [True, True, False],
        }
    )
    ids.with_columns(pl.lit("weak_evidence").alias("reason")).write_csv(
        directory / "diagnostics.csv"
    )
    ids.head(2).write_csv(directory / "identities.csv")
    ids.head(1).write_csv(directory / "uncontested.csv")
    return ids


def test_no_duplicate_original_proposals_or_rescued_weak_labels(tmp_path):
    ids = decisions(tmp_path)
    data, excluded = audit.proposals(tmp_path)
    assert data["selection"].to_list() == ["lookup", "withheld", "weak"]
    assert excluded == set(ids["pia_icao"]) | {"a00201", "a00202"}
    ids.tail(1).write_csv(tmp_path / "uncontested.csv")
    with pytest.raises(ValueError, match="Inconsistent"):
        audit.proposals(tmp_path)
    pl.concat([ids, ids.head(1)]).write_csv(tmp_path / "diagnostics.csv")
    with pytest.raises(ValueError, match="one decision"):
        audit.proposals(tmp_path)


@pytest.mark.parametrize(
    ("bound", "speed", "expected"),
    [
        (100, 150, True),
        (100, 149, False),
        (200, 250, False),
        (200, 260, True),
    ],
)
def test_speed_requires_absolute_and_relative_excess(bound, speed, expected):
    codes = [str(i) for i in range(21)]
    roster = pl.DataFrame({"icao": codes, "key": codes, "model": ["A"] * 21})
    values = audit.profiles(
        pl.concat(
            [
                *[days(code, [1] * 5, [bound] * 5) for code in codes],
                days("alias", [0] * 5, [speed] * 5),
                days("short", [1] * 4, [speed] * 4),
            ]
        ).lazy()
    )
    trials = pl.DataFrame(
        {
            "pia_icao": ["alias", "short", "missing"],
            "predicted_icao": ["1", "1", "1"],
            "selection": ["lookup"] * 3,
            "in_catalogue": [True] * 3,
        }
    )
    result = audit.review(trials, roster, values, {"1"})
    assert result["speed_flag"].to_list() == [expected, None, None]
    assert result["status_flag"].to_list() == [True, None, None]
    assert result["peers"].to_list() == [20] * 3
    counts = audit.summary(result).row(0, named=True)
    assert counts["total"] == 3 and counts["neither_tested"] == 2
    assert counts["any_flag"] == counts["speed_tested"] == counts["status_tested"] == 1


def test_local_study_without_ordinary_flights(tmp_path):
    files = tmp_path / "final"
    files.mkdir()
    rows = decisions(files)
    register = tmp_path / "register.csv"
    reg = n_number_to_icao("N1")
    pl.DataFrame(
        {
            "registration_number": ["N1"],
            "transponder_code_hex": [reg],
            "status": ["Valid Registration"],
            "aircraft_model": ["A-1"],
            "aircraft_manufacturer": ["A"],
            "serial_number": ["SERIAL"],
            "openairframes_id": ["ID"],
            "download_date": ["2025-01-11"],
        }
    ).write_csv(register)
    for name in ("identities", "uncontested"):
        rows.head(1).with_columns(pl.lit(reg).alias("predicted_icao")).write_csv(
            files / f"{name}.csv"
        )
    with pytest.raises(ValueError, match="No local daily"):
        audit.audit(tmp_path, register)
    root = tmp_path / "measurements/daily"
    root.mkdir(parents=True)
    for i, row in enumerate(days("a00101", [0] * 5).iter_slices(1), 1):
        row.write_parquet(root / f"2026-01-{i:02}.parquet")
    got = audit.audit(tmp_path, register)
    lookup = got.filter(pl.col("selection") == "lookup").row(0, named=True)
    assert lookup["model"] == "A1"
    assert lookup["peers"] == 0
    assert lookup["alias_constant_nic_baro"] == 0
    assert lookup["ordinary_speed_days"] is None
    assert lookup["status_flag"] is lookup["speed_flag"] is None


def changed_history(span=30, first=200, last=260):
    offsets = [0, 1, 2, 3, 4, span - 4, span - 3, span - 2, span - 1, span]
    return pl.DataFrame(
        {
            "icao": ["a00101"] * 10,
            "day": [date(2026, 1, 1) + timedelta(days=i) for i in offsets],
            "p95_gs": [first] * 5 + [last] * 5,
            "p95_alt": [15000] * 5 + [20000] * 5,
            "nic_baro": [0, 0, 0, None, 1, 1, 1, 1, 1, 1],
            "n_nav_altitude_mcp_ft": [0.1] * 10,
            "n_nav_modes": [0.0] * 4 + [0.08, None] + [0.1] * 4,
        }
    )


def one_change(frame):
    selected = pl.DataFrame({"role": ["assigned"], "icao": ["a00101"]})
    return audit.changes(frame.lazy(), selected).row(0, named=True)


@pytest.mark.parametrize(
    ("a", "b", "flag", "higher"),
    [
        (200, 260, True, True),
        (200, 259, False, True),
        (150, 100, True, False),
        (149, 100, False, False),
    ],
)
def test_ordered_changes_check_both_speed_directions(a, b, flag, higher):
    data = changed_history(first=a, last=b)
    row = one_change(data.reverse())
    assert row["early_end"] < row["late_start"]
    assert row["speed_change"] is row["change_flag"] is flag
    assert row["higher"] is higher
    assert row["modes_change"] is True
    assert row["status_change"] is None
    assert row["early_speed_kt"] == a
    assert row["late_speed_kt"] == b


def test_change_dates_require_two_complete_windows_and_thirty_days():
    for data in (
        changed_history(span=29),
        changed_history()[:-1],
        changed_history().head(0),
        changed_history().with_columns(pl.lit(70).alias("p95_gs")),
    ):
        row = one_change(data)
        assert row["change_flag"] is row["early_start"] is row["late_start"] is None
    with pytest.raises(ValueError, match="one daily record"):
        one_change(pl.concat([changed_history(), changed_history().head(1)]))


def test_change_unreported_fields_and_unchanged_status():
    data = changed_history().with_columns(pl.lit(0.09).alias("n_nav_altitude_mcp_ft"))
    row = one_change(data)
    assert row["change_flag"] is row["status_change"] is row["modes_change"] is None
    assert row["speed_change"] is True
    assert (
        one_change(data.with_columns(pl.lit(0).alias("nic_baro")))["change_flag"]
        is False
    )
    opposite = data.with_columns(pl.Series("nic_baro", [1] * 4 + [None] * 2 + [0] * 4))
    assert one_change(opposite)["change_flag"] is True


def test_history_report_preserves_rows_with_no_evidence(tmp_path):
    root = tmp_path / "final"
    root.mkdir()
    decisions(root)
    review, _ = audit.proposals(root)
    days_dir = tmp_path / "measurements/daily"
    days_dir.mkdir(parents=True)
    for i, day in enumerate(changed_history().iter_slices(1), 1):
        day.write_parquet(days_dir / f"2026-01-{i:02}.parquet")
    result = audit.history_review(tmp_path, review)
    assert result.select("role", "icao", "days", "change_flag").rows() == [
        ("additional", "a00103", 0, None),
        ("assigned", "a00101", 10, True),
        ("target", "a00201", 0, None),
        ("unresolved", "a00102", 0, None),
    ]
