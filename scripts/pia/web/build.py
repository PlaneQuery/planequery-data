"""Refresh the Next.js explorer snapshot from the combined export and its prepared study."""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

WEB = Path(__file__).resolve().parent
REPO = WEB.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from pia.local import missing_flight_days, prepared_parts

DAY_MS = 86_400_000


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def address(value):
    if not re.fullmatch(r"[0-9a-fA-F]{6}", value):
        raise ValueError(f"Invalid ICAO {value!r}")
    return value.upper()


def read_flights(prepared, pias, first, last):
    targets = {p["real"] for p in pias.values() if p["real"]}
    if targets.intersection(pias):
        raise ValueError("PIA also appears as an ordinary address")
    flights = {key: [] for key in sorted(targets.union(pias))}
    # Filter the large ordinary-aircraft partitions before collecting anything.
    ordinary = pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
    ordinary = ordinary.filter(pl.col("icao").is_in([k.lower() for k in targets]))
    columns = [
        "icao",
        pl.col("takeoff_time", "landing_time").dt.epoch("ms"),
        "takeoff_airport_ident",
        "landing_airport_ident",
    ]
    for source in (pl.scan_parquet(prepared / "pia.parquet"), ordinary):
        frame = source.select(columns).sort("takeoff_time", "landing_time")
        records = frame.collect(engine="streaming")
        for key, start, end, origin, dest in records.iter_rows():
            if not first * DAY_MS <= start < end < (last + 1) * DAY_MS:
                raise ValueError(f"Invalid flight interval for {key}")
            flights[key.upper()].append([start, end, origin, dest])
    return flights


def add_evidence(folder, pias, first, last):
    def day(value):
        if not first <= value <= last:
            raise ValueError(f"Evidence outside the study on {value}")
        return value

    # A dated filing or observed change is never a whole-address prediction.
    for r in rows(folder / "registration_days.csv"):
        p = pias[address(r["pia_icao"])]
        p.setdefault("registrationDays", []).append(
            {
                "day": day(r["day"]),
                "real": address(r["predicted_icao"]),
                "source": r["source"],
                "flights": int(r["flight_rows"]),
            }
        )
    for r in rows(folder / "handoff_days.csv"):
        p = pias[address(r["pia_icao"])]
        p.setdefault("handoffDays", []).append(
            {
                "day": day(r["day"]),
                "real": address(r["registered_icao"]),
                "changes": int(r["observed_changes"]),
                "delayed": int(r["delayed_identifications"]),
            }
        )
    for r in rows(folder / "overlap_links.csv"):
        p = pias[address(r["pia_icao"])]
        if p["compatible"] is not False or p["real"] != address(r["registered_icao"]):
            raise ValueError(f"Conflicting overlap evidence for {p['id']}")
        p["overlap"] = {
            "overlaps": int(r["overlaps"]),
            "changes": int(r["observed_changes"]),
            "aligned": int(r["aligned_reports"]),
            "days": int(r["aligned_days"]),
        }
    accepted = {}
    for r in rows(folder / "accepted.csv"):
        if r["reason"] == "observed_span":
            p = pias[address(r["pia_icao"])]
            if p["real"] or r["scope_start"] > r["scope_end"]:
                raise ValueError(f"Conflicting date scope for {p['id']}")
            p["span"] = {
                "real": address(r["predicted_icao"]),
                "first": day(r["scope_start"]),
                "last": day(r["scope_end"]),
            }
        else:
            accepted[address(r["pia_icao"])] = address(r["predicted_icao"])
    for key, p in pias.items():
        if p["compatible"] and p["real"] != accepted.get(key):
            raise ValueError(f"Timeline disagrees with accepted.csv for {key}")
        if p["compatible"] is False and "overlap" not in p:
            raise ValueError(f"Missing overlap evidence for {key}")


def build_data(root: Path) -> dict:
    run = root / "2026"
    prepared = run / "study/flight/prepared"
    manifest = json.loads((prepared / "manifest.json").read_text())
    first, last = manifest["first"], manifest["last"]
    epoch = date(1970, 1, 1)
    start = date.fromisoformat(first)
    offset = (start - epoch).days
    stop = (date.fromisoformat(last) - epoch).days

    catalogue = list(rows(root / "2025-2026/all_pias.csv"))
    if not catalogue or not "2025-01-01" <= first <= last <= "2026-12-31":
        raise ValueError("Expected a nonempty 2025–2026 study")
    pias = {}
    for r in catalogue:
        key = address(r["pia_icao"])
        real = address(r["predicted_icao"]) if r["predicted_icao"] else None
        compatible = {"": None, "true": True, "false": False}[r["timeline_compatible"]]
        if (
            key in pias
            or bool(real) != (compatible is not None)
            or r["status"] != ("matched" if real else "unresolved")
        ):
            raise ValueError(f"Invalid or duplicate result for {key}")
        pias[key] = {
            "id": key,
            "real": real,
            "reason": r["reason"],
            "compatible": compatible,
            "serials": int(r["registered_serials"])
            if r["registered_serials"]
            else None,
            "reports": [],
        }

    flags = pl.read_parquet(run / "flags.parquet", columns=["icao", "day", "current"])
    for key, day, count in flags.sort("day").iter_rows():
        reports = pias[key.upper()]["reports"]
        index = (day - start).days
        if (
            not 0 <= index <= stop - offset
            or count <= 0
            or (reports and reports[-1][0] == index)
        ):
            raise ValueError(f"Invalid report day for {key} on {day}")
        reports.append([index, count])

    flights = read_flights(prepared, pias, offset, stop)
    for r in catalogue:
        key = r["pia_icao"].upper()
        legs = flights[key]
        reports = pias[key]["reports"]
        days = {t // DAY_MS - offset for t, *_ in legs} | {d for d, _ in reports}
        if (
            len(legs) != int(r["flight_count"])
            or sum(n for _, n in reports) != int(r["flagged_reports"])
            or len(days) != int(r["seen_days"])
            or not days
            or min(days) != (date.fromisoformat(r["first_seen"]) - start).days
            or max(days) != (date.fromisoformat(r["last_seen"]) - start).days
        ):
            raise ValueError(f"Prepared activity disagrees with all_pias.csv for {key}")
    add_evidence(run / "full", pias, first, last)
    return {
        "attribution": "Flight results derived from ADSB.lol (ODbL 1.0, https://opendatacommons.org/licenses/odbl/1-0/). Owner records via FAA and PlaneQuery/OpenAirframes. Airports via OurAirports.",
        "first": first,
        "last": last,
        "missing": sorted(map(str, missing_flight_days(prepared))),
        "pias": list(pias.values()),
        "flights": flights,
    }


def airport_lookup(history: Path, flights: dict, last: str) -> dict:
    """Use the last known point for each historical airport ident, including retired ones."""
    identifiers = Counter(
        code for legs in flights.values() for leg in legs for code in leg[2:] if code
    )
    points = (
        pl.scan_parquet(history)
        .filter(
            pl.col("present"),
            pl.col("observed_at").dt.date() <= date.fromisoformat(last),
            pl.col("ident").is_in(sorted(identifiers)),
            pl.col("latitude_deg").is_between(-90, 90),
            pl.col("longitude_deg").is_between(-180, 180),
        )
        .sort("observed_at", "id")
        .unique("ident", keep="last")
        .sort("ident")
        .select("ident", "latitude_deg", "longitude_deg", "municipality")
        .collect()
    )
    return {
        code: [round(lat, 5), round(lon, 5), city, identifiers[code]]
        for code, lat, lon, city in points.iter_rows()
    }


def write_snapshot(data: dict, output: Path):
    # Keep independent records on separate lines for review in Git.
    def compact(obj):
        return json.dumps(
            obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", dir=output.parent, delete=False, encoding="utf-8"
    ) as f:
        f.write("{\n")
        for i, (name, value) in enumerate(data.items()):
            if i:
                f.write(",\n")
            f.write(compact(name) + ":")
            if isinstance(value, dict):
                items = (
                    compact(k) + ":" + compact(v) for k, v in sorted(value.items())
                )
                f.write("{\n" + ",\n".join(items) + "\n}")
            elif name == "pias":
                f.write("[\n" + ",\n".join(map(compact, value)) + "\n]")
            else:
                f.write(compact(value))
        f.write("\n}\n")
    Path(f.name).replace(output)


def main():
    from scripts.pia.web.associations import attach
    from scripts.pia.web.owners import flight_owners, owner_history

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="PIA directory containing 2025-2026/ and 2026/",
    )
    parser.add_argument(
        "--register", type=Path, required=True, help="OpenAirframes FAA history CSV"
    )
    parser.add_argument(
        "--master", type=Path, required=True, help="Study-end FAA registry ZIP"
    )
    parser.add_argument(
        "--adsb", type=Path, required=True, help="OpenAirframes ADS-B daily CSV.gz"
    )
    parser.add_argument(
        "--airports", type=Path, help="OurAirports airport_versions.parquet"
    )
    parser.add_argument("--output", type=Path, default=WEB / "snapshot/study.json")
    args = parser.parse_args()
    data = build_data(args.root)
    airports = (
        args.airports
        or args.root.parent / "raw/ourairports/history/airport_versions.parquet"
    )
    data["airports"] = airport_lookup(airports, data["flights"], data["last"])
    addresses = sorted({l["real"] for l in data["pias"] if l["real"]})
    first, last = data["first"], data["last"]
    data["registry"] = owner_history(
        addresses, args.register, first, last, master=args.master
    )
    prepared = args.root / "2026/study/flight/prepared"
    data["reported"] = flight_owners(addresses, prepared, first, last, adsb=args.adsb)
    attach(data)
    write_snapshot(data, args.output)
    print(
        f"Wrote {len(data['pias'])} PIAs and {len(data['airports'])} airports to {args.output}"
    )


if __name__ == "__main__":
    main()
