"""Audit individual flights missed by the conservative UTC day rule.

Report evidence for review only. Never carry a registration across
a gap, assign a whole day or change an existing lookup. Inputs are
the full local study, its source-checked flight export and, optionally,
the matched supplemental flight plan records described in study.md.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pia.airframes import _KEY, read_register, registered_airframes
from pia.history import (
    _HOUR_MS,
    _MAX_SWITCH_KMH,
    History,
    _implausible_switch,
    compatible_histories,
    histories,
    prepare_history,
)
from pia.local import prepared_parts
from pia.registration_days import _day, _observed_days, registration_target

C = pl.col
ONE = timedelta(days=1)
MARGIN = timedelta(days=30)
KEY = ["prepared_row", "pia_icao", "takeoff_time", "landing_time"]
TARGETS = ("lookup_icao", "span_icao", "day_icao")


class Interval(NamedTuple):
    first: date
    last: date


def components(pairs):
    """Days connected by flights crossing midnight, including both endpoints."""
    groups = []
    for first, last in sorted(pairs):
        if last < first:
            raise ValueError("Invalid flight interval")
        if first == last:
            continue
        if groups and first <= groups[-1].last:
            first, earlier = groups.pop()
            last = max(last, earlier)
        groups.append(Interval(first, last))
    return {
        span.first + ONE * offset: span
        for span in groups
        for offset in range((span.last - span.first).days + 1)
    }


def support(period, target, claims, accepted):
    """Count only supported days before the next different or disputed claim."""
    before = after = 0
    for day in sorted(claims):
        if day < period.first:
            if set(claims[day]) != {target}:
                before = 0
            elif accepted.get(day) == target:
                before += 1
        elif day > period.last:
            if set(claims[day]) != {target}:
                break
            if accepted.get(day) == target:
                after += 1
        elif set(claims[day]) != {target}:
            return None
    return before, after


def chronology(legs, anchors):
    """Screen each peer history for conflicts even at day boundaries."""
    if not legs or any(f.start >= f.end for f in legs):
        return "invalid_component"
    group = History(legs)
    if (
        not group.valid
        or group.stale_timing
        or not group.category
        or any(f.category not in ("", "A0", group.category) for f in legs)
    ):
        return "invalid_component"
    if any(
        _implausible_switch(x, y, (y.start - x.end) / _HOUR_MS, _MAX_SWITCH_KMH)
        for x, y in pairwise(legs)
    ):
        return "too_far"
    for other in anchors:
        if other.stale_timing or other.mixed_categories:
            return "unstable_anchor"
        if not compatible_histories(group, other):
            return "overlap_or_category"
        ordered = sorted(legs + other.flights, key=lambda f: f.start)
        for left, right in pairwise(ordered):
            if left.icao == right.icao:
                continue
            hours = (right.start - left.end) / _HOUR_MS
            if _implausible_switch(left, right, hours, _MAX_SWITCH_KMH):
                return "too_far"
    return None


def register_status(events, target, span):
    """Inspect the most recent available observation on this airframe.

    Observations give an order, never an exact effective interval. Keep a
    separate caution around changes of address and new certificate dates.
    """
    prior = [d for d, _, _ in events if d and d <= span.first]
    if not prior:
        return "no_earlier_record"
    since = max(prior)
    latest = [(i, cert) for d, i, cert in events if d == since]
    if {i for i, _ in latest} != {target}:
        return "different_registration"
    if any(not cert or cert > span.first for _, cert in latest):
        return "certificate_unknown"
    for day, code, issued in events:
        if code != target:
            if not day or span.first - MARGIN <= day <= span.last + MARGIN:
                return "near_change"
        elif issued and span.first - MARGIN <= issued <= span.last + MARGIN:
            return "near_certificate"
    return "supported"


def inconsistent_fields(plan):
    """A missing value is allowed. Disagreeing values cannot identify a flight."""
    return any(
        plan[field + "_n"] != int(bool(plan[field]))
        for field in ("reg", "address", "model")
    )


def plan_evidence(leg, target, plan, aliases):
    """The match must be unique on each side before comparing any addresses."""
    if not plan:
        return "unmatched"
    if (
        not plan["unique_route"]
        or not plan["reconstructed"]
        or plan["addresses"] != 1
        or plan["primary"] != leg.icao
        or not leg.origin
        or not leg.destination
        or (plan["callsign"], plan["origin"], plan["dest"])
        != (leg.callsign, leg.origin, leg.destination)
        or plan["dep"] is None
        or plan["arr"] is None
        or plan["arr"] <= plan["dep"]
    ):
        return "unconfirmed"
    if (
        inconsistent_fields(plan)
        or plan["address"] not in (None, target, leg.icao)
        or registration_target(plan["broadcast"] or "", aliases) not in (None, target)
    ):
        return "conflict"
    if not plan["reg"]:
        return "unconfirmed"
    if registration_target(plan["reg"], aliases) != target:
        return "conflict"
    error = max(abs(plan["dep"] - leg.start), abs(plan["arr"] - leg.end))
    if error > 900_000:
        return "unconfirmed"
    return "precise" if error <= 120_000 else "route"


def read_plans(path, aliases):
    if path is None:
        return {}
    data = (
        pl.scan_parquet(path)
        .filter("pia", "unique_route", C("icao").is_in(sorted(aliases)))
        .collect(engine="streaming")
    )
    fields = ["icao", "start", "end"]
    if (
        data.n_unique(fields) != len(data)
        or data["gufi"].n_unique() != len(data)
        or data.select(*fields, "gufi").drop_nulls().height != len(data)
    ):
        raise ValueError("Missing or repeated plan links")
    return {tuple(r[k] for k in fields): r for r in data.iter_rows(named=True)}


def plan_checks(plans, claims, excluded):
    """Additional reports can interrupt a run but cannot add support days."""
    models = defaultdict(set)
    for (alias, start, _), plan in plans.items():
        if (
            not plan["reconstructed"]
            or plan["primary"] != alias
            or plan["addresses"] != 1
        ):
            continue
        day = _day(start)
        for field in ("reg", "broadcast"):
            code = registration_target(plan[field] or "", excluded)
            if code:
                claims[alias][day][code].add("supplement")
        code = registration_target(plan["reg"] or "", excluded)
        if code and plan["model_n"] == 1 and plan["model"]:
            models[alias, code].add(plan["model"])
        # An equipment declaration on another leg can contradict an
        # otherwise clean component. It cannot supply a support day.
        if plan["address"] and plan["address"] != alias:
            claims[alias][day][plan["address"]].add("supplement_address")
        if inconsistent_fields(plan):
            claims[alias][day][None].add("multiple")
    return models


def inputs(study):
    prepared = study / "flight/prepared"
    rows = pl.read_parquet(study / "per-flight/flights.parquet").sort("prepared_row")
    pia = pl.read_parquet(prepared / "pia.parquet")
    keys = pia.with_row_index("prepared_row").rename({"icao": "pia_icao"}).select(KEY)
    if not keys.equals(rows.select(KEY)):
        raise ValueError("Expected the full matching flight export")
    if rows["radio_check"].has_nulls() or rows["direct_positions"].has_nulls():
        raise ValueError("Missing radio source check")
    return (
        prepared,
        pia,
        rows.with_columns(
            start=C("takeoff_time").dt.epoch("ms"),
            end=C("landing_time").dt.epoch("ms"),
            first=C("takeoff_time").dt.date(),
            last=C("landing_time").dt.date(),
            repeated=pl.len().over(KEY[1:]) > 1,
        ),
    )


def dated_targets(folder):
    reported = defaultdict(lambda: defaultdict(set))
    for alias, day, target in (
        pl.read_csv(folder / "unresolved_observations.csv", try_parse_dates=True)
        .select("pia_icao", "day", "observed_icao")
        .iter_rows()
    ):
        reported[alias][day].add(target)
    dated = defaultdict(dict)
    for alias, day, target in (
        pl.read_csv(folder / "registration_days.csv", try_parse_dates=True)
        .select("pia_icao", "day", "predicted_icao")
        .iter_rows()
    ):
        if day in dated[alias] or reported[alias][day] != {target}:
            raise ValueError("Inconsistent dated registration evidence")
        dated[alias][day] = target
    return reported, dated


def anchors(prepared, rows, by_icao, signals, wanted):
    """Include known assignments and directly reported competing claims."""
    grouped = defaultdict(list)
    if not wanted:
        return grouped
    peers = (
        pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
        .filter(C("icao").is_in(sorted(wanted)))
        .collect(engine="streaming")
    )
    for peer in histories(prepare_history(peers)):
        grouped[peer.icao].append(peer)
    selected = defaultdict(set)
    for alias, first, last, *links in rows.select(
        "pia_icao", "first", "last", *TARGETS
    ).iter_rows():
        tags = set(links)
        for off in range((last - first).days + 1):
            tags.update(signals.get(alias, {}).get(first + off * ONE, ()))
        for code in tags & wanted:
            selected[alias, code].add(first)
    for (alias, code), days in selected.items():
        if alias not in by_icao:
            continue
        flights = [f for f in by_icao[alias].flights if _day(f.start) in days]
        if flights:
            grouped[code].append(History(flights))
    return grouped


def events_by_airframe(register, wanted):
    keys = registered_airframes(register, wanted)
    observed = defaultdict(list)
    if keys:
        frames = pl.DataFrame(
            sorted(set(keys.values())), schema=list(_KEY), orient="row"
        )
        peers = register.join(frames, on=list(_KEY), how="semi")
        for day, code, issued, *key in peers.select(
            "day", "icao", "certificate_issue_date", *_KEY
        ).iter_rows():
            observed[tuple(key)].append((day, code, issued))
    return {target: observed[key] for target, key in keys.items()}


def decision(row):
    if not row["single"]:
        return "disputed_component"
    if not row["direct"]:
        return "source"
    if row["previous"] + row["following"] < 2:
        return "dates"
    if row["timing"]:
        return row["timing"]
    if row["registration"] != "supported":
        return row["registration"]
    if row["multiple_models"]:
        return "inconsistent_models"
    if row["callsign"] == "conflict" or row["plan"] == "conflict":
        return "conflicting_flight"
    if row["callsign"] == "same":
        return "callsign"
    if row["plan"] in ("precise", "route"):
        return row["plan"]
    return "missing_flight_evidence"


def audit(study, register, matched_plans=None):
    prepared, pia, rows = inputs(study)
    folder = study / "final"
    excluded = set(
        pl.read_csv(folder / "diagnostics.csv", columns=["pia_icao"])["pia_icao"]
    )
    reported, dated = dated_targets(folder)
    segments = {}
    for (alias,), data in (
        rows.filter(C("pia_icao").is_in(sorted(reported)))
        .partition_by("pia_icao", as_dict=True)
        .items()
    ):
        segments[alias] = components(data.select("first", "last").iter_rows())
    work = []
    wanted = set()
    for row in rows.filter(
        pl.all_horizontal(C(*TARGETS).is_null()), C("pia_icao").is_in(sorted(reported))
    ).iter_rows(named=True):
        i, day = row["pia_icao"], row["first"]
        if day not in reported[i] or day not in segments[i]:
            continue
        span = segments[i][day]
        for target in sorted(reported[i][day]):
            work.append((row, target, span))
            wanted.add(target)
    sources = study / "tracked-signals"
    claims = _observed_days(
        pia,
        excluded,
        excluded,
        pl.read_parquet(sources / "callsigns.parquet"),
        pl.read_parquet(sources / "combined_registrations.parquet"),
    )
    plans = read_plans(matched_plans, excluded)
    for alias in {r["pia_icao"] for r, _, _ in work}:
        if {k: set(v) for k, v in claims[alias].items()} != reported[alias]:
            raise ValueError("Different registration observations")
    models = plan_checks(plans, claims, excluded)
    by_icao = {h.icao: h for h in histories(prepare_history(pia))}
    registered = events_by_airframe(register, wanted)
    # A second allocation on the same serial can disprove a proposed
    # flight even if the requested registration was never transmitted.
    related = {
        code: {code} | {i for _, i, _ in registered.get(code, []) if i}
        for code in wanted
    }
    peers = anchors(prepared, rows, by_icao, claims, set().union(*related.values()))
    result = []
    for raw, target, span in work:
        alias, day = raw["pia_icao"], raw["first"]
        counts = support(span, target, claims[alias], dated[alias])
        h = by_icao[alias]
        legs = [f for f in h.flights if span.first <= _day(f.start) <= span.last]
        selected = [f for f in legs if f.start == raw["start"] and f.end == raw["end"]]
        timing = "coalesced_interval"
        call = plan = "unobserved"
        if len(selected) == 1 and not raw["repeated"]:
            leg = selected[0]
            reg = registration_target(leg.callsign, excluded)
            call = "same" if reg == target else "conflict" if reg else "unknown"
            plan = plan_evidence(
                leg, target, plans.get((alias, leg.start, leg.end)), excluded
            )
            timing = chronology(
                legs,
                [
                    a
                    for i in sorted(related[target])
                    for a in peers[i]
                    if a.icao != alias
                ],
            )
            if not h.valid or h.stale_timing or h.mixed_categories:
                timing = "invalid_history"
        before, after = counts or (0, 0)
        row = {
            **{k: raw[k] for k in KEY},
            "in_catalogue": raw["in_catalogue"],
            "observed_icao": target,
            "component_start": span.first,
            "component_end": span.last,
            "crosses_midnight": day != raw["last"],
            "single": counts is not None,
            "previous": before,
            "following": after,
            "bracketed": min(before, after) > 0,
            "direct": raw["radio_check"] == "direct"
            and (raw["direct_positions"] or 0) > 0,
            "timing": timing,
            "multiple_models": len(models[alias, target]) > 1,
            "registration": register_status(registered.get(target, []), target, span),
            "callsign": call,
            "plan": plan,
        }
        result.append({**row, "review": decision(row)})
    return pl.DataFrame(result, schema=SCHEMA).sort("prepared_row", "observed_icao")


SCHEMA = {
    "prepared_row": pl.UInt32,
    "pia_icao": pl.String,
    "takeoff_time": pl.Datetime("ms"),
    "landing_time": pl.Datetime("ms"),
    "in_catalogue": pl.Boolean,
    "observed_icao": pl.String,
    "component_start": pl.Date,
    "component_end": pl.Date,
    "crosses_midnight": pl.Boolean,
    "single": pl.Boolean,
    "previous": pl.UInt32,
    "following": pl.UInt32,
    "bracketed": pl.Boolean,
    "direct": pl.Boolean,
    "timing": pl.String,
    "multiple_models": pl.Boolean,
    "registration": pl.String,
    "callsign": pl.String,
    "plan": pl.String,
    "review": pl.String,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--aircraft-register", type=Path, required=True)
    parser.add_argument("--matched-plans", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(
        args.study, read_register(args.aircraft_register), args.matched_plans
    )
    args.output.mkdir(parents=True, exist_ok=False)
    report.write_csv(args.output / "review.csv")
    print(report.group_by("review").len().sort("review"))
