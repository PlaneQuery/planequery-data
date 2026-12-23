"""Compare airline flight numbers with local BTS on-time reports after inference.

Even agreement on every flight leaves open the possibility of a faulty
transmission. Keep these observations out of the assignment timeline.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import UTC, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
from timezonefinder import TimezoneFinder

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from aircraft.registration import n_number_to_icao
from flights.providers.bts_carriers import BTS_CARRIER_ICAO_CODES
from pia.rebroadcasts import neighbors

_KEY = ["callsign", "origin", "destination", "day"]
_TOLERANCE_S = 360


def reported_icao(callsign: str, tail: str | None) -> str | None:
    """Convert a BTS operating carrier's tail field to its US allocation.

    In both local BTS archives G4 omits the leading N on tails with
    three digits and two letters. Only restore this specific format
    after matching the operating flight. Leave other carriers and
    free-form flight IDs subject to normal N-number validation.
    """
    if tail is not None:
        tail = tail.strip().upper()
        if re.fullmatch(r"AAY[0-9]+", callsign) and re.fullmatch(
            r"[1-9][0-9]{2}[A-Z]{2}", tail
        ):
            tail = "N" + tail
    return n_number_to_icao(tail)


def _airports(path: Path, selected: set[str]):
    finder = TimezoneFinder()
    locations = (
        pl.scan_csv(path, infer_schema=False)
        .select("ident", "iata_code", "longitude_deg", "latitude_deg")
        .filter(pl.col("ident").is_in(sorted(selected)))
        .drop_nulls()
        .collect()
        .unique()
    )
    result = {}
    for ident, code, x, y in locations.filter(pl.len().over("ident") == 1).iter_rows():
        zone = finder.timezone_at(lng=float(x), lat=float(y))
        if zone:
            result[ident] = code, ZoneInfo(zone)
    return result


def _takeoff_day(fields: set[str]) -> pl.Expr:
    """Anchor the wheels-off clock to the local day of actual takeoff.

    FL_DATE is the scheduled service date. Use the scheduled departure,
    gate delay and taxi time to choose the closest day for WHEELS_OFF.
    The report's clock still supplies the time we compare. This handles
    multi-day delays, early departures and 2400 at midnight.
    """
    day = (
        pl.col("FL_DATE")
        .str.split(" ")
        .list.first()
        .str.to_date("%m/%d/%Y", strict=False)
    )
    if "CRS_DEP_TIME" not in fields:
        return day
    scheduled = pl.col("CRS_DEP_TIME").cast(pl.Int32, strict=False)
    actual = pl.col("WHEELS_OFF").cast(pl.Int32, strict=False)
    expected = (scheduled // 100) * 60 + scheduled % 100
    for column in ("DEP_DELAY", "TAXI_OUT"):
        if column in fields:
            expected = expected + pl.col(column).cast(pl.Float64, strict=False)
    clock = (actual // 100) % 24 * 60 + actual % 100
    shift = ((expected - clock + 720) / 1440).floor().cast(pl.Int32, strict=False)
    valid = scheduled.is_between(0, 2400) & (scheduled % 100 < 60)
    return pl.when(valid).then(day + pl.duration(days=shift))


def _month(path: Path, calls: list[str], *, takeoff_dates: bool = False):
    c = pl.col
    source = pl.scan_csv(path, infer_schema=False)
    fields = set(source.collect_schema()) if takeoff_dates else set()
    return (
        source.filter(
            (c("CANCELLED").cast(pl.Float64, strict=False) == 0)
            & (c("DIVERTED").cast(pl.Float64, strict=False) == 0)
        )
        .select(
            pl.concat_str(
                c("OP_UNIQUE_CARRIER").replace_strict(
                    BTS_CARRIER_ICAO_CODES, default=None
                ),
                c("OP_CARRIER_FL_NUM").cast(pl.Int32, strict=False).cast(pl.String),
            ).alias("callsign"),
            c("ORIGIN").alias("origin"),
            c("DEST").alias("destination"),
            _takeoff_day(fields).alias("day"),
            c("TAIL_NUM").str.strip_chars(),
            c("WHEELS_OFF", "WHEELS_ON").cast(pl.Int32, strict=False),
            c("AIR_TIME").cast(pl.Float64, strict=False),
        )
        .filter(c("callsign").is_in(calls), c("AIR_TIME").is_between(1, 1440))
        .drop_nulls()
        .collect(engine="streaming")
    )


def _seconds(t):
    return t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6


def _delta(t, hhmm):
    if not 0 <= hhmm <= 2400 or hhmm % 100 >= 60:
        return float("inf")
    expected = 3600 * (hhmm // 100) + 60 * (hhmm % 100)
    return abs((t - expected + 43200) % 86400 - 43200)


def _departure_windows(day, seconds):
    """Allow a small recording error across midnight without repeating a day."""
    yield day, seconds
    if seconds <= _TOLERANCE_S:
        yield day - timedelta(days=1), seconds + 86400
    if seconds >= 86400 - _TOLERANCE_S:
        yield day + timedelta(days=1), seconds - 86400


def _months(day):
    """Include delayed flights from the prior month and early flights from the next."""
    first = day.replace(day=1)
    for d in (first - timedelta(days=1), first, first + timedelta(days=32)):
        yield d.strftime("year=%Y/month=%m")


def _error(row):
    off = row["WHEELS_OFF"]
    if not 0 <= off <= 2400 or off % 100 >= 60:
        return float("inf")
    # The day was matched in the join. A circular difference here would
    # also accept a flight almost 24 hours early or late on the same date.
    runway = ((off // 100) % 24 * 60 + off % 100) * 60
    return max(
        abs(row["off"] - runway),
        _delta(row["on"], row["WHEELS_ON"]),
        abs(row["duration"] - row["AIR_TIME"] * 60),
    )


def matched_reports(flights: pl.DataFrame, airports: Path, root: Path):
    """Yield all qualifying reports with the input row index, including conflicts."""
    calls = "|".join(BTS_CARRIER_ICAO_CODES.values())
    selected = flights.with_row_index("_row").filter(
        pl.col("callsign").str.contains(rf"^({calls})[0-9]+$")
    )
    origin, destination = "takeoff_airport_ident", "landing_airport_ident"
    locations = _airports(
        airports,
        set(selected[origin].drop_nulls()) | set(selected[destination].drop_nulls()),
    )
    requests = defaultdict(list)
    for index, i, call, a, b, start, end in (
        selected.select(
            "_row",
            "icao",
            "callsign",
            origin,
            destination,
            "takeoff_time",
            "landing_time",
        )
        .drop_nulls()
        .iter_rows()
    ):
        if a not in locations or b not in locations or end <= start:
            continue
        src, z1 = locations[a]
        dst, z2 = locations[b]
        off = (start if start.tzinfo else start.replace(tzinfo=UTC)).astimezone(z1)
        on = (end if end.tzinfo else end.replace(tzinfo=UTC)).astimezone(z2)
        duration = (end - start).total_seconds()
        for day, clock in _departure_windows(off.date(), _seconds(off)):
            query = (
                call,
                src,
                dst,
                day,
                i,
                index,
                off.date(),
                clock,
                _seconds(on),
                duration,
            )
            for month in _months(off.date()):
                requests[month].append(query)

    for month, rows in sorted(requests.items()):
        files = [r / month / "T_ONTIME_REPORTING.csv" for r in (root / "v2", root)]
        path = next((p for p in files if p.is_file()), None)
        if not path:
            continue
        lookup = pl.DataFrame(
            rows,
            schema=[*_KEY, "alias", "index", "observed", "off", "on", "duration"],
            orient="row",
        )
        reports = _month(path, sorted(set(lookup["callsign"])), takeoff_dates=True)
        joined = lookup.join(reports, on=_KEY)
        for row in joined.iter_rows(named=True):
            delta = _error(row)
            if delta <= _TOLERANCE_S:
                code = reported_icao(row["callsign"], row["TAIL_NUM"])
                yield row["alias"], row["index"], row["observed"], code, delta


def audit(flights: pl.DataFrame, airports: Path, root: Path) -> pl.DataFrame:
    """Require the operating number, route, local date, both times and duration."""
    matches = defaultdict(list)
    for i, index, day, code, delta in matched_reports(flights, airports, root):
        matches[i].append((index, day, code, delta))
    total = Counter(flights["icao"])
    rows = []
    for i, evidence in matches.items():
        targets = {j for _, _, j, _ in evidence}
        j = next(iter(targets)) if len(targets) == 1 else None
        days = len({day for _, day, _, _ in evidence})
        hits = len({k for k, _, _, _ in evidence})
        rows.append(
            (
                i,
                j,
                total[i],
                hits,
                days,
                max(delta for *_, delta in evidence),
                bool(j and j != i and hits == total[i] and days >= 3),
                j in set(neighbors(i)),
            )
        )
    return pl.DataFrame(
        rows,
        schema={
            "pia_icao": pl.String,
            "reported_icao": pl.String,
            "flights": pl.UInt32,
            "matched": pl.UInt32,
            "days": pl.UInt32,
            "max_error_s": pl.Float64,
            "complete_multi_day": pl.Boolean,
            "one_bit": pl.Boolean,
        },
        orient="row",
    ).sort("pia_icao")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "results", "airports", "bts-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((args.results / "metrics.json").read_text())
    if metrics["as_of"] or metrics["pia_callsigns_hidden"]:
        raise ValueError("Airline audit requires a full run with callsigns visible")
    result = pl.read_csv(args.results / "diagnostics.csv", infer_schema_length=None)
    airlines = audit(
        pl.read_parquet(args.prepared / "pia.parquet"), args.airports, args.bts_root
    )
    links = airlines.join(
        result.select("pia_icao", "accepted", "predicted_icao", "in_catalogue"),
        on="pia_icao",
        validate="1:1",
    ).with_columns(
        pl.when(pl.col("accepted"))
        .then(pl.col("predicted_icao") == pl.col("reported_icao"))
        .alias("agrees")
    )
    args.output.mkdir(exist_ok=True, parents=True, mode=0o700)
    links.write_csv(args.output / "scheduled.csv")
    summary = json.dumps(
        {
            "addresses": len(links),
            "matched_flights": links["matched"].sum(),
            "accepted_compared": links["agrees"].count(),
            "agreed": links["agrees"].sum(),
            "complete_outside_assignments": len(
                links.filter("in_catalogue", "complete_multi_day", ~pl.col("accepted"))
            ),
        },
        indent=2,
    )
    (args.output / "scheduled.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
