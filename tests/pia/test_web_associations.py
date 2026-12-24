import csv
import json
from zipfile import ZipFile

import pytest

from aircraft.associations import resolve_associations
from scripts.pia.web import associations as sources


def certificate(tail="N1", **updates):
    return {
        "registration": tail,
        "status": "Valid Registration",
        "issued": "2025-03-01",
        "name": "Example Trustee",
        **updates,
    }


def evidence(**updates):
    return {
        "registration": "n1",
        "issued": "2025-03-01",
        "name": "Alex Example",
        "role": "person",
        "url": "https://example.org/1",
        "source": "Directory",
        "as_of": "2026-12-24",
        **updates,
    }


def test_certificate_join_does_not_propagate_to_other_clients_or_new_certificates():
    registry = {
        "A00001": [certificate(), certificate(issued="2025-08-17")],
        "A00002": [certificate("N1A")],
    }
    rows = [
        evidence(),
        evidence(),
        evidence(source="Article", url="https://example.org/2"),
        evidence(role="operator", name="Operator LLC"),
        evidence(issued="2023-09-01"),
    ]
    result = resolve_associations(registry, rows)
    assert result == resolve_associations(registry, reversed(rows))
    assert list(result) == ["A00001"]
    links = result["A00001"]
    assert {r["issued"] for r in links} == {"2025-03-01"}
    assert {r["name"] for r in links} == {"Alex Example", "Operator LLC"}
    assert [s["label"] for s in links[1]["sources"]] == ["Article", "Directory"]
    assert registry["A00001"][0]["name"] == "Example Trustee"
    assert not resolve_associations({"A00001": [certificate(status="Pending")]}, rows)
    with pytest.raises(ValueError, match="disagree"):
        resolve_associations({"A00002": [certificate()]}, rows)


@pytest.mark.parametrize(
    "change",
    [
        {"source": ""},
        {"name": ""},
        {"role": "owner"},
        {"issued": ""},
        {"url": "javascript:alert('X')"},
        {"as_of": "2025-01-01"},
    ],
)
def test_reject_invalid_evidence(change):
    with pytest.raises(ValueError):
        resolve_associations({"A00001": [certificate()]}, [evidence(**change)])


def test_sheet_cells_keep_coordinates_and_skip_summary_links():
    rows = [
        [
            "Business",
            "Section 1",
            "People",
            "Section 1",
            "Helicopters & Blimps",
            "Section 1",
        ],
        [
            "Company",
            "https://example.org/?reg=N1,N1A",
            "Alex",
            "n1, N1A, N1I",
            "Mixed",
            "N2",
        ],
        ["Office", "N42", "[X] Former", "N123"],
    ]
    found = list(sources.sheet_rows(rows))
    assert [r[:3] for r in found] == [
        ("N1", "person", "Alex"),
        ("N1A", "person", "Alex"),
        ("N2", "", "Mixed"),
        ("N42", "organization", "Office"),
    ]
    assert found[0][-1].endswith("#gid=1440833509&range=C2:D2")
    assert sources.column(40) == "AN"
    with pytest.raises(ValueError):
        list(sources.sheet_rows([["not a CSV export"]]))


def test_directory_uses_only_listed_tails_and_direct_source_links(tmp_path):
    path = tmp_path / "directory.html"
    path.write_text(
        '<table><tr data-tail-list="n1 n1a invalid" data-type="Company"><td>'
        '<a class="pd-name" href="/principals/acme">Acme</a>N44'
        '<a class="pd-name" href="//example.invalid">Unrelated</a></td></tr></table>'
    )
    assert list(sources.directory_rows(path)) == [
        (
            tail,
            "organization",
            "Acme",
            "AeroPattern",
            "https://aeropattern.com/principals/acme",
        )
        for tail in ["N1", "N1A"]
    ]


def test_charter_requires_matching_registration_serial_and_issued_date(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    master = tmp_path / "faa.zip"
    with ZipFile(master, "w") as archive:
        archive.writestr(
            "MASTER.txt",
            "N-NUMBER,SERIAL NUMBER,CERT ISSUE DATE,STATUS CODE\n"
            "1 ,92,20250301,V\n1A,123,20250301,V\n2,234,20250303,V\n",
        )
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["Name", "Registration No.", "Serial No.", "DSGN"])
    for tail, serial in [("N1", "092"), ("N1A", "A-123"), ("N2", "234")]:
        sheet.append(["Charter LLC", tail, serial, "ABC"])
    workbook = tmp_path / "operators.xlsx"
    book.save(workbook)
    index = {tail: {"2025-03-01": "unused"} for tail in ("N1", "N1A", "N2")}
    assert list(sources.charter_rows(workbook, master, index, "2025-03-04")) == [
        (
            "N1",
            "2025-03-01",
            "charter",
            "Charter LLC",
            "FAA Part 135 · ABC",
            sources.FAA,
            "2025-03-04",
        )
    ]


def test_shipped_snapshot_reproduces_every_reviewed_source():
    data = json.loads((sources.WEB / "snapshot/study.json").read_bytes())
    expected = data.pop("associations")
    sources.attach(data)
    assert expected == data["associations"]
    assert expected.keys() <= {p["real"] for p in data["pias"] if p["real"]}
    with sources.REVIEWED.open() as handle:
        rows = list(csv.DictReader(handle))
    assert sum(len(r["sources"]) for items in expected.values() for r in items) == len(
        rows
    )
    assert [a["name"] for a in expected["A835AF"] if a["role"] == "person"] == [
        "Elon Musk"
    ]
    assert "serial" not in json.dumps(expected).lower()
