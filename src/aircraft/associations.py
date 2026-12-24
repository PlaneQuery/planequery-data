"""Resolve sourced aircraft associations independently of registration and flight labels."""

from datetime import date
from urllib.parse import urlsplit

from aircraft.registration import n_number_to_icao

FIELDS = ("registration", "issued", "role", "name", "source", "url", "as_of")
ROLES = ("person", "organization", "operator", "charter")


def certificates(registry):
    """Index only valid, dated certificates for an ordinary US address."""
    result = {}
    for code, history in registry.items():
        for record in history:
            if record["status"] != "Valid Registration" or not record.get("issued"):
                continue
            tail = record["registration"]
            if n_number_to_icao(tail) != code.lower():
                raise ValueError(f"Registration and ICAO disagree for {tail}")
            result.setdefault(tail, {})[record["issued"]] = code
    return result


def resolve_associations(registry, rows):
    """Join reviewed evidence to certificates. Never use a trustee as a lookup key.

    Keep all distinct sources and all names. An as_of date is a reference date,
    not the start of an ownership interval. A charter list is a point observation.
    """
    index = certificates(registry)
    grouped = {}
    for row in rows:
        tail, issued, role, name, source, url, as_of = (
            (row[k] or "").strip() for k in FIELDS
        )
        tail = tail.upper()
        link = urlsplit(url)
        if (
            not n_number_to_icao(tail)
            or role not in ROLES
            or not name
            or not source
            or link.scheme != "https"
            or not link.hostname
            or link.username is not None
            or any(c.isspace() for c in url)
            or date.fromisoformat(issued).isoformat() != issued
            or date.fromisoformat(as_of).isoformat() != as_of
            or as_of < issued
        ):
            raise ValueError(f"Invalid association for {tail} / {name} / {source}")
        code = index.get(tail, {}).get(issued)
        if not code:
            continue
        key = (code, issued, role, name)
        evidence = grouped.setdefault(key, set())
        evidence.add((source, url, as_of))

    result = {}
    for (code, issued, role, name), sources in sorted(grouped.items()):
        result.setdefault(code, []).append(
            {
                "issued": issued,
                "role": role,
                "name": name,
                "sources": [
                    {"label": label, "url": url, "asOf": as_of}
                    for label, url, as_of in sorted(sources)
                ],
            }
        )
    return result
