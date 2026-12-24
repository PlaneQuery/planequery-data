"""Dated labels for ordinary ICAOs. Never infer owners for flights or aliases.

PlaneQuery/OpenAirframes releases include a change history, a dated FAA master
and daily ADS-B ownOp values. The history deduplicates records, so download_date
is an observation, not the start or end of an ownership interval.
"""

import json
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import polars as pl

from aircraft.registration import n_number_to_icao


def _name(text):
    value = " ".join((text or "").split())
    if value.upper() in {"", "N/A", "NONE", "UNKNOWN", "WITHHELD", "REDACTED"}:
        return None
    return value


def _cancellations(archive, wanted):
    """Match a cancellation to its specific FAA certificate, not just its address."""
    if not wanted or "DEREG.txt" not in archive.namelist():
        return {}
    with archive.open("DEREG.txt") as source:
        table = pl.read_csv(
            source,
            columns=[
                "MODE S CODE HEX",
                "SERIAL-NUMBER",
                "CERT-ISSUE-DATE",
                "CANCEL-DATE",
            ],
            infer_schema=False,
        )
    rows = table.select(
        pl.col("MODE S CODE HEX").str.strip_chars().str.to_uppercase(),
        pl.col("SERIAL-NUMBER").str.strip_chars(),
        pl.col("CERT-ISSUE-DATE", "CANCEL-DATE")
        .str.strip_chars()
        .str.to_date("%Y%m%d", strict=False)
        .cast(pl.String),
    ).filter(pl.col("MODE S CODE HEX").is_in(sorted(wanted)))
    return {
        (key, serial, issued): cancelled
        for key, serial, issued, cancelled in rows.iter_rows()
        if issued and serial and cancelled
    }


def _boundary(record, day, status):
    return {
        "observed": day,
        "status": status,
        "registration": record["registration"],
        "name": None,
        "issued": None,
        "expires": None,
        "type": None,
    }


def _snapshot(path, histories, last):
    """Verify the final FAA listing, since the change log omits deletions."""
    if not Path(path).stem.endswith("_" + last):
        raise ValueError("Use the FAA master snapshot dated on the end of the study")
    with ZipFile(path) as archive, archive.open("MASTER.txt") as master:
        table = pl.read_csv(
            master,
            columns=["MODE S CODE HEX", "N-NUMBER", "NAME", "STATUS CODE"],
            infer_schema=False,
        )
        key = pl.col("MODE S CODE HEX").str.strip_chars().str.to_uppercase()
        rows = table.with_columns(key).filter(
            pl.col("MODE S CODE HEX").is_in(list(histories))
        )
        snapshot = {r["MODE S CODE HEX"]: r for r in rows.iter_rows(named=True)}
        cancellations = _cancellations(archive, histories)
    for code, history in histories.items():
        if not history:
            continue
        # A later listing of the same ICAO can refer to another certificate.
        # Insert in reverse so each comparison uses the next original record.
        for i in range(len(history) - 2, -1, -1):
            record, following = history[i], history[i + 1]
            cancelled = cancellations.get(
                (code, record["serial_number"], record["issued"])
            )
            if (
                not cancelled
                or not record["observed"] <= cancelled < following["observed"]
            ):
                continue
            issued = following["issued"]
            if issued and record["observed"] < issued <= cancelled:
                continue
            history.insert(
                i + 1, _boundary(record, cancelled, "Registration cancelled")
            )

        latest = history[-1]
        r = snapshot.get(code)
        if r is None:
            cancelled = cancellations.get(
                (code, latest["serial_number"], latest["issued"])
            )
            if cancelled and latest["observed"] <= cancelled <= last:
                history.append(_boundary(latest, cancelled, "Registration cancelled"))
            else:
                history.append(_boundary(latest, last, "Not listed in snapshot"))
            continue
        valid = r["STATUS CODE"].strip() == "V"
        if (
            latest["registration"] != "N" + r["N-NUMBER"].strip()
            or valid != (latest["status"] == "Valid Registration")
            or (valid and latest["name"] != _name(r["NAME"]))
        ):
            raise ValueError(
                f"FAA registration history and snapshot disagree for {code}"
            )
        latest["confirmed"] = last


def owner_history(addresses, register, first, last, *, master=None):
    """Return one pre-window baseline and subsequent observations per real ICAO.

    Keep blank names and non-valid statuses as explicit boundaries. The public
    register describes registrants, who can be trustees or leasing companies.
    No contact details, addresses, serials or other names enter the web data.
    """
    histories = {code.upper(): [] for code in sorted(addresses)}
    code = pl.col("transponder_code_hex").str.strip_chars().str.to_uppercase()
    rows = (
        pl.scan_csv(register, infer_schema=False)
        .select(
            code.alias("id"),
            pl.col("download_date").alias("observed"),
            pl.col("registration_number").str.strip_chars().alias("registration"),
            pl.col("serial_number").str.strip_chars(),
            pl.col("certificate_issue_date").alias("issued"),
            pl.col("expiration_date").alias("expires"),
            pl.col("registrant_name").alias("name"),
            pl.col("registrant_type").alias("type"),
            "status",
        )
        .filter(pl.col("id").is_in(list(histories)), pl.col("observed") <= last)
        .sort("observed")
        .collect(engine="streaming")
    )
    for r in rows.iter_rows(named=True):
        key = r.pop("id")
        if n_number_to_icao(r["registration"]) != key.lower():
            raise ValueError(f"Registration and ICAO disagree for {key}")
        history = histories[key]
        r["name"] = _name(r["name"]) if r["status"] == "Valid Registration" else None
        if r["observed"] < first:
            history.clear()
            if r["expires"] and r["expires"] < first:
                continue
        history.append(r)
    if master:
        _snapshot(master, histories, last)
    for history in histories.values():
        for record in history:
            record.pop("serial_number", None)
    return histories


def _departures(prepared, addresses, first, last):
    """The prepared partitions omit owner. Read it from the original flights."""
    files = json.loads((prepared / "manifest.json").read_bytes())["input_files"]
    partitions = {True: [], False: []}
    for path in files:
        partitions["owner" in pl.read_parquet_schema(path)].append(path)

    for has_owner, paths in partitions.items():
        if not paths:
            continue
        frame = (
            pl.scan_parquet(paths, hive_partitioning=False)
            .filter(
                pl.col("icao").is_in(addresses),
                pl.col("takeoff_time").dt.date().is_between(first, last),
            )
            .select("icao", "takeoff_time", "owner" if has_owner else pl.lit(None))
            .sort("takeoff_time")
            .collect(engine="streaming")
        )
        for code, departure, owner in frame.iter_rows():
            yield code.upper(), departure.date().isoformat(), _name(owner)


def _adsb_labels(adsb, missing):
    """Supplement only missing address-days, using exact UTC day matches."""
    wanted = sorted({key.lower() for key, _ in missing})
    rows = (
        pl.scan_csv(adsb, infer_schema=False, low_memory=True)
        .filter(pl.col("icao").is_in(wanted))
        .select("icao", pl.col("time").str.slice(0, 10), "ownOp")
        .collect(engine="streaming")
    )
    for code, day, label in rows.iter_rows():
        pair = (code.upper(), day)
        if pair in missing and (name := _name(label)):
            yield pair, name


def flight_owners(addresses, prepared, first, last, *, adsb=None):
    """Keep actual observation dates, including reversions and same-day changes."""
    histories = {code.upper(): [] for code in sorted(addresses)}
    wanted = [code.lower() for code in histories]
    observations = {}
    for code, day, owner in _departures(
        prepared, wanted, date.fromisoformat(first), date.fromisoformat(last)
    ):
        entries = observations.setdefault((code, day), [])
        if owner and owner not in entries:
            entries.append(owner)
    missing = {pair for pair, names in observations.items() if not names}
    if adsb and missing:
        for pair, owner in _adsb_labels(adsb, missing):
            observations[pair].append(owner)

    for pair, entries in sorted(observations.items()):
        code, day = pair
        source = "ADS-B" if pair in missing else "Flight"
        history = histories[code]
        for name in entries:
            if (
                not history
                or history[-1]["name"] != name
                or history[-1]["source"] != source
            ):
                history.append(
                    {
                        "name": name,
                        "source": source,
                        "first": day,
                        "last": day,
                        "days": 0,
                        "dates": [],
                    }
                )
            entry = history[-1]
            entry["dates"].append(day)
            entry["last"] = day
            entry["days"] += 1
    return histories
