"""Compare airline flight numbers with local BTS on-time reports after inference.

Even agreement on every flight leaves open the possibility of a faulty
transmission. Keep these observations out of the assignment timeline.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC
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


def _month(path: Path, calls: list[str]):
    c = pl.col
    return (
        pl.scan_csv(path, infer_schema=False)
        .filter(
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
            c("FL_DATE")
            .str.split(" ")
            .list.first()
            .str.to_date("%m/%d/%Y", strict=False)
            .alias("day"),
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


def audit(flights: pl.DataFrame, airports: Path, root: Path) -> pl.DataFrame:
    """Require the operating number, route, local date, both times and duration."""
    calls = "|".join(BTS_CARRIER_ICAO_CODES.values())
    selected = flights.filter(pl.col("callsign").str.contains(rf"^({calls})[0-9]+$"))
    origin, destination = "takeoff_airport_ident", "landing_airport_ident"
    locations = _airports(
        airports,
        set(selected[origin].drop_nulls()) | set(selected[destination].drop_nulls()),
    )
    requests = defaultdict(list)
    for index, (i, call, a, b, start, end) in enumerate(
        selected.select(
            "icao", "callsign", origin, destination, "takeoff_time", "landing_time"
        ).iter_rows()
    ):
        if a not in locations or b not in locations or end <= start:
            continue
        src, z1 = locations[a]
        dst, z2 = locations[b]
        off = start.replace(tzinfo=UTC).astimezone(z1)
        on = end.replace(tzinfo=UTC).astimezone(z2)
        requests[off.strftime("year=%Y/month=%m")].append(
            (
                call,
                src,
                dst,
                off.date(),
                i,
                index,
                _seconds(off),
                _seconds(on),
                (end - start).total_seconds(),
            )
        )

    matches = defaultdict(list)
    for month, rows in sorted(requests.items()):
        files = [r / month / "T_ONTIME_REPORTING.csv" for r in (root / "v2", root)]
        path = next((p for p in files if p.is_file()), None)
        if not path:
            continue
        lookup = pl.DataFrame(
            rows,
            schema=[*_KEY, "alias", "index", "off", "on", "duration"],
            orient="row",
        )
        reports = _month(path, sorted(set(lookup["callsign"])))
        for _, _, _, date, i, k, x, y, duration, tail, off, on, minutes in lookup.join(
            reports, on=_KEY
        ).iter_rows():
            delta = max(_delta(x, off), _delta(y, on), abs(duration - minutes * 60))
            if delta <= 360:
                matches[i].append((k, date, n_number_to_icao(tail), delta))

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
