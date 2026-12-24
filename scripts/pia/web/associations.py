"""Prepare a review CSV or rebuild the Explorer's associations from reviewed rows."""

import argparse
import csv
import json
import re
import sys
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import polars as pl

WEB = Path(__file__).resolve().parent
REPO = WEB.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from aircraft.associations import FIELDS, certificates, resolve_associations
from aircraft.registration import is_valid_n_number

REVIEWED = REPO / "resources/pia/associations.csv"
SHEET = "https://docs.google.com/spreadsheets/d/1SsdEMEs-ACQem2l1mox-hzlw8-bG1_rEKNYPP3bfpfg/edit#gid=1440833509"
FAA = "https://www.faa.gov/about/officeorg/headquartersoffices/avs/faa-certificated-aircraft-operators-legal-part-135-holders"


def attach(data, path=REVIEWED):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        data["associations"] = resolve_associations(
            data["registry"], csv.DictReader(handle)
        )


def column(number):
    letters = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def sheet_rows(rows):
    """Read adjacent name / registration columns, ignoring aggregate links and notes."""
    columns = {}
    for n, row in enumerate(rows, 1):
        for j, value in enumerate(row):
            if j and re.fullmatch(r"Section \d+", value.strip()):
                columns[j] = row[j - 1].strip()
        for j, category in columns.items():
            if j >= len(row) or category not in {
                "Business",
                "People",
                "Celebrity",
                "Schools",
                "Helicopters & Blimps",
                "Sports",
                "Government",
                "Special Charter",
            }:
                continue
            name = " ".join(row[j - 1].split())
            if (
                not name
                or name.startswith(("[X]", "http", "=", "+", "-", "@"))
                or "://" in row[j]
            ):
                continue
            if category == "Helicopters & Blimps":
                role = ""  # Mixed individuals and companies, classify during review.
            else:
                role = (
                    "person" if category in {"People", "Celebrity"} else "organization"
                )
            cells = f"{column(j)}{n}:{column(j + 1)}{n}"
            for item in re.split(r"[,;\n]", row[j]):
                tail = item.strip().upper()
                if is_valid_n_number(tail):
                    yield (
                        tail,
                        role,
                        name,
                        f"TheAirTraffic · {cells}",
                        f"{SHEET}&range={cells}",
                    )
    if "People" not in columns.values() or "Business" not in columns.values():
        raise ValueError("Missing Aircraft sheet section headers")


def directory_rows(path):
    from lxml import html

    cards = html.parse(str(path)).xpath("//tr[@data-tail-list]")
    if not cards:
        raise ValueError("Missing AeroPattern directory")
    for card in cards:
        for link in card.xpath('.//a[@class="pd-name"]'):
            slug = link.get("href", "")
            if not re.fullmatch(r"/principals/[a-z0-9-]+", slug):
                continue
            role = (
                "organization"
                if card.get("data-type") in {"Company", "Charter"}
                else "person"
            )
            for tail in card.get("data-tail-list").upper().split():
                if is_valid_n_number(tail):
                    yield (
                        tail,
                        role,
                        link.text_content().strip(),
                        "AeroPattern",
                        "https://aeropattern.com" + slug,
                    )


def charter_rows(workbook, master, index, as_of):
    """Cross-check the FAA list against the aircraft serial and certificate in MASTER."""
    from openpyxl import load_workbook

    with ZipFile(master) as archive, archive.open("MASTER.txt") as handle:
        records = pl.read_csv(
            handle,
            columns=["N-NUMBER", "SERIAL NUMBER", "CERT ISSUE DATE", "STATUS CODE"],
            infer_schema=False,
        ).filter(
            pl.col("N-NUMBER").str.strip_chars().is_in([t[1:] for t in index]),
            pl.col("STATUS CODE").str.strip_chars() == "V",
        )
    current = {
        "N" + r["N-NUMBER"].strip(): (
            r["SERIAL NUMBER"].strip(),
            date.fromisoformat(r["CERT ISSUE DATE"].strip()).isoformat(),
        )
        for r in records.iter_rows(named=True)
        if r["SERIAL NUMBER"] and (r["CERT ISSUE DATE"] or "").strip()
    }
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        rows = iter(book.active.values)
        header = next(rows)
        fields = [
            header.index(k) for k in ("Name", "Registration No.", "Serial No.", "DSGN")
        ]
        for row in rows:
            name, tail, serial, cert = (str(row[i] or "").strip() for i in fields)
            if tail not in current or not name or not serial:
                continue
            expected, issued = current[tail]
            if issued not in index[tail] or issued > as_of:
                continue
            if expected != serial and not (
                expected.isdigit() and serial.isdigit() and int(expected) == int(serial)
            ):
                print(f"Skipped {tail}: different serials", file=sys.stderr)
                continue
            yield tail, issued, "charter", name, f"FAA Part 135 · {cert}", FAA, as_of
    finally:
        book.close()


def candidates(args, registry):
    index = certificates(registry)
    if args.sheet:
        with args.sheet.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(sheet_rows(csv.reader(handle)))
    else:
        rows = []
    if args.directory:
        rows.extend(directory_rows(args.directory))
    for tail, role, name, label, url in rows:
        if tail in index:
            # A changed certificate requires explicit review before publication.
            issued = next(iter(index[tail])) if len(index[tail]) == 1 else ""
            yield tail, issued, role, name, label, url, args.checked
    if args.part135:
        yield from charter_rows(args.part135, args.master, index, args.list_date)


def main():
    from scripts.pia.web.build import write_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=WEB / "snapshot/study.json")
    parser.add_argument(
        "--candidates",
        type=Path,
        help="Write proposed links without updating the study",
    )
    parser.add_argument("--sheet", type=Path, help="TheAirTraffic Aircraft CSV")
    parser.add_argument("--directory", type=Path, help="AeroPattern principals HTML")
    parser.add_argument(
        "--checked",
        type=lambda s: date.fromisoformat(s).isoformat(),
        help="Date the public directories were checked",
    )
    parser.add_argument("--part135", type=Path, help="FAA operators XLSX")
    parser.add_argument("--master", type=Path, help="Corresponding FAA registry ZIP")
    parser.add_argument(
        "--list-date",
        type=lambda s: date.fromisoformat(s).isoformat(),
        help="FAA Part 135 list date (YYYY-MM-DD)",
    )
    args = parser.parse_args()
    data = json.loads(args.snapshot.read_bytes())
    if args.candidates:
        if not (args.sheet or args.directory or args.part135):
            parser.error("Supply at least one source export")
        if (args.sheet or args.directory) and not args.checked:
            parser.error("Supply --checked for public directories")
        if args.part135 and not (args.master and args.list_date):
            parser.error("Supply --master and --list-date for the FAA list")
        rows = sorted(set(candidates(args, data["registry"])))
        with args.candidates.open("x", encoding="utf-8", newline="") as handle:
            out = csv.writer(handle, lineterminator="\n")
            out.writerow(FIELDS)
            out.writerows(rows)
        print(f"Wrote {len(rows)} candidates to {args.candidates}")
    else:
        if args.sheet or args.directory or args.part135:
            parser.error("Use --candidates to review new sources before publishing")
        attach(data)
        write_snapshot(data, args.snapshot)
        print(f"Linked {len(data['associations'])} real ICAOs in {args.snapshot}")


if __name__ == "__main__":
    main()
