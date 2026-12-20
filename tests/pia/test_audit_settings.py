import gzip
import json
from datetime import UTC, date, datetime

import polars as pl
import pytest

from scripts.pia import audit_settings as audit


def _row(height=37024, pressure=1013.6, level=36000, source="adsb_icao"):
    meta = {"nav_qnh": pressure, "nav_altitude_mcp": height}
    return [0, 0, 0, level, 200, 0, 0, 0, meta, source]


def test_count_valid_points_separately_for_each_setting():
    good = _row()
    bad = [
        None,
        [],
        [1],
        _row(level="ground"),
        _row(level=None),
        _row(level=float("nan")),
        _row(source="tisb_icao"),
        _row(height=37001, pressure=None),
        _row(height=37056, pressure=1016),
    ]
    assert audit.settings([good] * 14 + bad) == {}
    assert audit.settings([good] * 15 + bad) == {"pressure": 1, "mcp8": 1}
    # A reading at 36,000 is on the reporting grid already. Compare
    # only points at the same remainder modulo 32.
    assert audit.settings([_row(36000, 1012.8)] * 15) == {"pressure": 0}
    a = [_row(36992, 1012.8)] * 15 + [_row(38016)] * 15
    assert audit.settings(a) == {"pressure": 0.5, "mcp8": 0, "mcp16": 1}
    assert audit.settings([_row(39008, level=13500)] * 15) == {"mcp24": 1}


def test_compare_effect_of_a_later_change_with_the_same_address():
    # Three nearby days agree. A later change on one address can alter
    # the result if all its readings are treated equally.
    a = {"pressure": {1: 1, 2: 1, 3: 1}}
    b = {"pressure": {5: 1, 6: 1, 7: 1, **dict.fromkeys(range(10, 40), 0)}}
    x = audit.report([("a", "b"), ("c", "b")], {"a": a, "b": b})
    assert x["minimum_days_apart"].to_list() == [2, None]
    assert x["nearest_flag"].to_list() == [False, None]
    assert x["full_flag"].to_list() == [True, None]
    assert x["full_fields"].to_list() == ["pressure", None]
    assert audit.compare(a, {"pressure": {5: 1, 6: 1}}) == []
    assert audit.compare(a, {"mcp8": b["pressure"]}) == []
    assert audit.compare(b, a) == audit.compare(a, b)
    assert audit._nearest([4, 2, 1, 5], [3]) == [2, 4, 1]


def _trace(root, code, day, rows):
    p = (
        root
        / f"year={day:%Y}/month={day:%m}/day={day:%d}/traces/{code[-2:]}/trace_full_{code}.json"
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    base = datetime(day.year, day.month, day.day, tzinfo=UTC)
    content = json.dumps({"icao": code, "timestamp": base.timestamp(), "trace": rows})
    p.write_bytes(gzip.compress(content.encode()))
    return p


def test_audit_uses_only_direct_reports_on_the_requested_utc_dates(tmp_path):
    root = tmp_path / "traces"
    daily = tmp_path / "daily"
    daily.mkdir()
    a, b = "a00001", "a12345"
    assignments = tmp_path / "uncontested.csv"
    chosen = pl.DataFrame(
        {
            "pia_icao": [a, "a00003"],
            "predicted_icao": [b, b],
            "in_catalogue": [True, False],
        }
    )
    chosen.write_csv(assignments)
    days = [date(2025, 1, i) for i in range(1, 4)]
    (tmp_path / "signatures.json").write_text(
        json.dumps({"days": list(map(str, days))})
    )
    for day in days:
        pl.DataFrame({"icao": [a, b], "day": [day, day]}).write_parquet(
            daily / f"{day}.parquet"
        )
        late = _row()
        late[0] = 86400
        _trace(root, a, day, [_row()] * 15)
        path = _trace(root, b, day, [_row(36992, 1012.8)] * 15 + [late] * 20)
    result, totals = audit.audit(assignments, tmp_path, root)
    assert result["nearest_fields"].item() == "pressure,mcp8"
    assert totals["compared"] == totals["assignments"] == 1
    assert totals["unreadable"] == 0
    path.write_bytes(b"unreadable")
    _, counts = audit.audit(assignments, tmp_path, root)
    assert counts["unreadable"] == 1
    assert counts["compared"] == 0
    for invalid in [
        pl.concat([chosen, chosen]),
        chosen.with_columns(scope_start=pl.lit(days[0])),
        chosen.with_columns(predicted_icao=pl.lit(a)),
        chosen.with_columns(pia_icao=pl.lit("../bad")),
    ]:
        invalid.write_csv(assignments)
        with pytest.raises(ValueError, match="assignments"):
            audit.audit(assignments, tmp_path, root)
