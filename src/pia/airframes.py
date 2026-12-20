"""Cross-check changes of registration against a local aircraft register."""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import polars as pl

from aircraft.registration import n_number_to_icao
from pia.equipment import Profile, compatibility
from pia.history import _DAY_MS, History, _distance

_KEY = ("aircraft_manufacturer", "aircraft_model", "serial_number", "openairframes_id")
CHANGE_SCHEMA = {
    "pia_icao": pl.String,
    "earlier_icao": pl.String,
    "later_icao": pl.String,
    "last_earlier_day": pl.Date,
    "first_later_day": pl.Date,
    "supported_days": pl.UInt32,
    "flight_rows": pl.UInt32,
}


def read_register(path: Path, as_of: date | None = None) -> pl.DataFrame:
    """Read only the aircraft fields from a local OpenAirframes FAA history.

    A row is an observation, not the end of a validity interval. A certificate
    can appear in the register long after its issue date. Apply the cutoff to
    when the record became available.
    """
    source = pl.scan_csv(path, infer_schema=False)
    certificate = (
        pl.col("certificate_issue_date").str.to_date("%Y-%m-%d", strict=False)
        if "certificate_issue_date" in source.collect_schema()
        else pl.lit(None, dtype=pl.Date)
    )
    lf = source.filter(pl.col("status") == "Valid Registration").select(
        pl.col("transponder_code_hex")
        .str.strip_chars()
        .str.to_lowercase()
        .alias("icao"),
        pl.col("registration_number").str.strip_chars(),
        pl.col("download_date").str.to_date().alias("day"),
        certificate.alias("certificate_issue_date"),
        pl.col(*_KEY).str.strip_chars().str.to_uppercase(),
    )
    if as_of:
        lf = lf.filter(pl.col("day") <= as_of)
    return lf.collect(engine="streaming")


def _identity(code, tail, key):
    if (
        code
        and n_number_to_icao(tail) == code
        and all(key)
        and key[2] not in {"NONE", "UNKNOWN", "N/A", "0"}
    ):
        return tuple(key)
    return None


def registered_codes(
    register: pl.DataFrame, wanted: set[str]
) -> dict[str, tuple[str, date]]:
    """Interpret explicitly filed addresses with a single recorded airframe."""
    observations = register.filter(pl.col("icao").is_in(sorted(wanted)))
    result = {}
    for (code,), rows in observations.partition_by("icao", as_dict=True).items():
        unique = rows.select("registration_number", *_KEY).unique()
        if len(unique) == 1 and not rows["day"].null_count():
            tail, *key = unique.row(0)
            if _identity(code, tail, key):
                result[code] = tail, rows["day"].min()
    return result


class CertificateChange(NamedTuple):
    previous: str
    current: str
    witness: str


class FilingChange(NamedTuple):
    previous: str
    issued: date

    def follows(self, alias: History, before: History, after: History) -> bool:
        """Both ordinary addresses must have flown in order before the alias."""
        issued = (self.issued - date(1970, 1, 1)).days
        return (
            bool(alias.category)
            and before.category == after.category == alias.category
            and before.flights[-1].end <= after.starts[0]
            and issued <= before.starts[-1] // _DAY_MS
            and 0 <= alias.starts[0] - after.flights[-1].end <= 14 * _DAY_MS
            and len(alias.routes.keys() & after.routes.keys()) >= 3
            and all(
                h.valid
                and not h.mixed_categories
                and not h.stale_timing
                and len({t // _DAY_MS for t in h.starts}) >= 3
                and len(h.callsigns) == 1
                and n_number_to_icao(next(iter(h.callsigns))) == h.icao
                for h in (before, after)
            )
        )


def filing_changes(register: pl.DataFrame, filed: set[str]) -> dict[str, FilingChange]:
    """Find a former address for a registration independently seen in a filing.

    An earlier use of the old address is possible. Its last record must
    identify the very same aircraft and certificate as the new address.
    Discard conflicting dates, additional transfers and reused new codes.
    """
    if not filed or not {"day", "certificate_issue_date"} <= set(register.columns):
        return {}
    identities = registered_airframes(register, filed)
    wanted = register.filter(pl.col("icao").is_in(sorted(identities)))
    related = register.join(wanted.select(_KEY).unique(), on=list(_KEY), how="semi")
    rows = register.filter(pl.col("icao").is_in(related["icao"].implode()))
    by_code = defaultdict(list)
    by_key = defaultdict(set)
    for code, tail, day, cert, *fields in rows.select(
        "icao", "registration_number", "day", "certificate_issue_date", *_KEY
    ).iter_rows():
        identity = _identity(code, tail, fields)
        by_key[tuple(fields)].add(code)
        by_code[code].append((day, cert, identity))
    found = {}
    for current, key in identities.items():
        addresses = by_key[key]
        if len(addresses) != 2:
            continue
        previous = next(iter(addresses - {current}))
        old, new = by_code[previous], by_code[current]
        if any(d is None for d, _, _ in old + new):
            continue
        end = max(d for d, _, _ in old)
        issue = new[0][1]
        if (
            issue
            and issue <= end < min(d for d, _, _ in new)
            and all(cert == issue for _, cert, _ in new)
            and all((cert, ident) == (issue, key) for d, cert, ident in old if d == end)
        ):
            found[current] = FilingChange(previous, issue)
    return found


def certificate_renewals(
    aliases: Mapping[str, History], register: pl.DataFrame
) -> dict[str, frozenset[int]]:
    """Find a new certificate on an unchanged aircraft and registration.

    Require observations of both certificates and prompt publication of the
    second. Keep historical issue dates even if the aircraft subsequently
    received another certificate. The date alone cannot establish a change
    of transponder address.
    """
    if not {"day", "certificate_issue_date"} <= set(register.columns):
        return {}
    days = {
        a.starts[0] // _DAY_MS - offset
        for a in aliases.values()
        if a.category and len(a.flights) >= 10 and len(a.specific) == 1
        for offset in range(31)
    }
    if not days:
        return {}
    issued = pl.col("certificate_issue_date").cast(pl.Date).cast(pl.Int32)
    recent = register.filter(issued.is_in(sorted(days)))
    if recent.is_empty():
        return {}
    # Check both directions of the association across the complete register.
    related = register.join(recent.select(_KEY).unique(), on=list(_KEY), how="semi")
    unique = related.group_by(_KEY).agg(pl.col("icao").n_unique().alias("codes"))
    rows = register.filter(pl.col("icao").is_in(recent["icao"].implode())).join(
        unique, on=list(_KEY), how="left"
    )
    valid = (
        rows.group_by("icao")
        .agg(
            pl.struct("registration_number", *_KEY).n_unique().alias("identities"),
            pl.col("codes").eq(1).fill_null(False).all().alias("single"),
            pl.col("registration_number", *_KEY).first(),
            issued.filter(pl.col("day") == pl.col("day").min()).min().alias("prior"),
            pl.col("day").min().cast(pl.Int32).alias("first"),
            pl.col("day").is_not_null().all().alias("dated"),
        )
        .filter(
            pl.col("identities") == 1,
            "single",
            "dated",
            pl.col("prior") <= pl.col("first"),
        )
    )
    issues = (
        recent.group_by("icao", issued.alias("issue"))
        .agg(pl.col("day").min().cast(pl.Int32).alias("recorded"))
        .join(valid.select("icao", "first"), on="icao")
        .filter(
            pl.col("first") < pl.col("issue"),
            (pl.col("recorded") - pl.col("issue")).is_between(0, 14),
        )
        .group_by("icao")
        .agg("issue")
    )
    return {
        code: frozenset(dates)
        for code, dates, tail, *key in valid.join(issues, on="icao")
        .select("icao", "issue", "registration_number", *_KEY)
        .iter_rows()
        if _identity(code, tail, key)
    }


def certificate_changes(
    aliases: Mapping[str, History],
    witnesses: Mapping[str, str],
    register: pl.DataFrame,
) -> dict[str, CertificateChange]:
    """Find short blocks starting on the issue date of a new registration.

    The later alias must independently identify the new address. The date on
    a register download alone cannot establish when an address changed.
    """
    if not witnesses or not {"day", "certificate_issue_date"} <= set(register.columns):
        return {}
    relevant = register.filter(pl.col("icao").is_in(sorted(set(witnesses.values()))))
    related = register.join(relevant.select(_KEY).unique(), on=list(_KEY), how="semi")
    # Check the complete history of *both* addresses for subsequent reuse.
    rows = register.filter(pl.col("icao").is_in(related["icao"].implode()))
    keys = defaultdict(set)
    addresses = defaultdict(set)
    seen = defaultdict(set)
    issued = defaultdict(set)
    for code, tail, day, cert, *key in rows.select(
        "icao", "registration_number", "day", "certificate_issue_date", *_KEY
    ).iter_rows():
        identity = _identity(code, tail, key)
        keys[code].add(identity)
        addresses[identity].add(code)
        seen[code].add(day)
        issued[code].add(cert)
    by_day = defaultdict(list)
    for witness, current in sorted(witnesses.items()):
        if (
            len(keys[current]) != 1
            or None in keys[current]
            or len(issued[current]) != 1
        ):
            continue
        identity = next(iter(keys[current]))
        cert = next(iter(issued[current]))
        if not cert or len(addresses[identity]) != 2:
            continue
        previous = next(iter(addresses[identity] - {current}))
        if (
            keys[previous] == {identity}
            and None not in seen[previous] | seen[current]
            and max(seen[previous]) < cert
            and 0 <= (min(seen[current]) - cert).days <= 14
        ):
            by_day[cert].append(CertificateChange(previous, current, witness))
    found = {}
    for i, a in aliases.items():
        if not a.changing_designators or not a.valid or a.stale_timing:
            continue
        day = date(1970, 1, 1) + timedelta(days=a.starts[0] // _DAY_MS)
        choices = {
            c.current: c
            for c in by_day[day]
            if aliases[c.witness].starts[0] > a.flights[-1].end
            and a.changing_designators & aliases[c.witness].changing_designators
        }
        if len(choices) == 1:
            found[i] = next(iter(choices.values()))
    return found


def connects_change(
    alias: History, before: History, after: History, profiles: Mapping[str, Profile]
) -> bool:
    """Require the alias to account for a relocation between registrations."""
    if (
        not alias.category
        or len(alias.flights) < 4
        or len(before.flights) < 5
        or len(after.flights) < 10
        or any(
            not x.destination or x.destination != y.origin
            for x, y in pairwise(alias.flights)
        )
        or any(
            not h.valid
            or h.stale_timing
            or h.category != alias.category
            or compatibility(profiles.get(alias.icao), profiles.get(h.icao)) < 3
            for h in (before, after)
        )
    ):
        return False
    landing, departure = before.flights[-1], after.flights[0]
    first, last = alias.flights[0], alias.flights[-1]
    return (
        bool(landing.destination and departure.origin)
        and landing.destination == first.origin
        and departure.origin == last.destination
        and first.origin != last.destination
        and 0 <= first.start - landing.end <= _DAY_MS
        and last.end <= departure.start <= landing.end + 7 * _DAY_MS
        and _distance(landing, departure) >= 100
        and max(_distance(landing, first), _distance(last, departure)) <= 2
    )


def registered_airframes(
    register: pl.DataFrame, wanted: set[str]
) -> dict[str, tuple[str, ...]]:
    """Return only addresses tied to one fully identified aircraft throughout."""
    identities = defaultdict(set)
    for code, tail, *key in (
        register.filter(pl.col("icao").is_in(sorted(wanted)))
        .select("icao", "registration_number", *_KEY)
        .unique()
        .iter_rows()
    ):
        identities[code].add(_identity(code, tail, key))
    return {
        code: next(iter(keys))
        for code, keys in identities.items()
        if len(keys) == 1 and None not in keys
    }


class _RegistrationChange(NamedTuple):
    old: str
    new: str
    last_old: date
    first_new: date
    unique: bool


def _ordered_registrations(
    register: pl.DataFrame, *, allow_chains: bool
) -> Iterator[_RegistrationChange]:
    """Compare adjacent, strictly ordered records on the same airframe.

    Require every address to be accounted for. Skipping a reused or
    invalid address could join records that were never consecutive.
    Observation dates indicate order, not the exact date of transfer.
    """
    count = pl.col("addresses")
    observations = (
        register.group_by(*_KEY, "icao", "registration_number")
        .agg(
            pl.col("day").min().alias("first"),
            pl.col("day").max().alias("last"),
            pl.col("day").is_not_null().all().alias("dated"),
        )
        .with_columns(
            pl.col("icao").n_unique().over(_KEY).alias("addresses"),
            (pl.len().over("icao") == 1).alias("unique"),
        )
        .filter(count >= 2 if allow_chains else count == 2)
        .sort("first")
    )
    chains = (
        observations.group_by(_KEY)
        .agg(
            count.first(),
            pl.col("dated").all(),
            pl.col("icao", "registration_number", "first", "last", "unique"),
        )
        .filter("dated", pl.col("icao").list.len() == count)
    )
    for codes, tails, first, last, unique, *key in chains.select(
        "icao", "registration_number", "first", "last", "unique", *_KEY
    ).iter_rows():
        if any(left >= right for left, right in zip(last[:-1], first[1:])):
            continue
        if not all(_identity(code, tail, key) for code, tail in zip(codes, tails)):
            continue
        for i, (old, new) in enumerate(pairwise(codes)):
            yield _RegistrationChange(
                old, new, last[i], first[i + 1], unique[i] and unique[i + 1]
            )


def successive_registrations(register: pl.DataFrame) -> dict[str, str]:
    """Return later to earlier addresses for independent evaluation.

    Require exactly two addresses over the entire recorded history and
    one aircraft per address. The solver can also check longer chains
    for conflicts. Those chains never become evaluation labels.
    """
    return {
        change.new: change.old
        for change in _ordered_registrations(register, allow_chains=False)
        if change.unique
    }


def same_airframe(
    days: pl.DataFrame, decisions: pl.DataFrame, register: pl.DataFrame
) -> pl.DataFrame:
    """Report when all dated alternatives refer to a single registered airframe.

    Keep the two ordinary addresses separate. Never extend the evidence to
    the gap between them, or promote either to a whole-history assignment.
    An address reused for a different airframe makes the check inconclusive.
    """
    conflicts = decisions.filter(
        ~pl.col("accepted"),
        pl.col("reason") == "conflicting_registrations",
        pl.col("registration_candidates") == 2,
    )
    observed = days.filter(pl.col("pia_icao").is_in(conflicts["pia_icao"].implode()))
    identities = registered_airframes(
        register, set(observed["predicted_icao"].drop_nulls())
    )

    rows = []
    for (alias,), part in observed.sort("day").group_by("pia_icao"):
        codes = part["predicted_icao"].unique(maintain_order=True)
        if len(codes) != 2:
            continue
        first, second = codes
        if first not in identities or identities[first] != identities.get(second):
            continue
        before = part.filter(pl.col("predicted_icao") == first)["day"]
        after = part.filter(pl.col("predicted_icao") == second)["day"]
        if min(before.n_unique(), after.n_unique()) < 2 or before.max() >= after.min():
            continue
        rows.append(
            (
                alias,
                first,
                second,
                before.max(),
                after.min(),
                len(part),
                part["flight_rows"].sum(),
            )
        )
    return pl.DataFrame(rows, schema=CHANGE_SCHEMA, orient="row").sort("pia_icao")
