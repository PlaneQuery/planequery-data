"""Test both recovery and abstention by masking real local flight histories."""

import argparse
import hashlib
import json
import random
import re
import sys
from bisect import bisect_right
from collections import defaultdict
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from pia.airframes import read_register, registered_airframes
from pia.local import batches, prepared_parts
from pia.profile_samples import (
    profile_ids,
    profile_requests,
    sample_profiles,
    trace_dates,
)
from pia.signatures import split_days
from pia.solver import IdentitySolver, Policy, registration_target
from pia.study import load_model
from scripts.pia.calendar_masks import move_blocks
from scripts.pia.evaluate_local import (
    assignment_changes,
    lower_bound,
    model_digests,
    service_callsign,
)
from scripts.pia.pattern_masks import GROUPS as PATTERN_GROUPS
from scripts.pia.pattern_masks import move_patterns

POSITIONS = ("suffix", "prefix", "middle")
MODES = (*POSITIONS, "rotating", "missing")
SERIES = ("consecutive", "reused", "rapid", "rapid_missing")
SERVICE_SIZES = (
    "one_service_flight",
    "two_to_nine_service_flights",
    "ten_or_more_service_flights",
)
SPARSE_SIZES = {"one": (1, 1), "two_to_four": (2, 4), "five_to_nine": (5, 9)}
LOW_ACTIVITY = {
    "two_to_four_total": (2, 4),
    "five_to_nine_total": (5, 9),
    "ten_to_nineteen_total": (10, 19),
}


def _modes(sparse: bool, low_activity: bool, multiple: bool = False):
    if sum((sparse, low_activity, multiple)) > 1:
        raise ValueError("Choose either sparse, low-activity or multiple masks")
    if multiple:
        return SERIES
    if low_activity:
        return tuple(LOW_ACTIVITY)
    return tuple(SPARSE_SIZES) if sparse else MODES


def strip_identity(frame: pl.DataFrame, *, keep_services: bool = False) -> pl.DataFrame:
    """Remove information that would give away an artificially masked alias."""
    return frame.with_columns(
        (pl.col("ladd") & ~pl.col("pia")).alias("ladd"),
        *(
            pl.when("pia")
            .then(
                service_callsign() if keep_services and c == "callsign" else pl.lit("")
            )
            .otherwise(pl.col(c))
            .alias(c)
            for c in (
                "registration",
                "callsign",
                "aircraft_type",
                "owner",
                "aircraft_description",
            )
            if c in frame
        ),
    )


def _service_legs(designators: tuple[str, ...]) -> pl.Expr:
    if not designators or any(
        not re.fullmatch("[A-MO-Z][A-Z]{2}", s) for s in designators
    ):
        raise ValueError("Expected three-letter services without an N prefix")
    return service_callsign().str.slice(0, 3).is_in(designators)


def _restore_broadcasts(marked, stripped, blocks, answers, seed):
    """Sample days without inspecting whether any transmitted number is right."""
    if "broadcast_days" not in blocks:
        raise ValueError("Expected broadcast_days from calendar_masks.py --callsigns")
    limits = blocks.sort("icao")["broadcast_days"]
    if not limits.dtype.is_integer() or limits.null_count() or limits.min() < 0:
        raise ValueError("Expected nonnegative integer broadcast_days")
    signals = defaultdict(lambda: defaultdict(list))
    observations = (
        marked.select("icao", "pia", pl.col("takeoff_time").dt.date(), "callsign")
        .with_row_index()
        .filter("pia")
    )
    for index, alias, _, day, call in observations.iter_rows():
        if day is not None and call and registration_target(call, set()):
            signals[alias][day].append((index, call))
    restored = [None] * len(marked)
    visible = []
    rng = random.Random(f"callsign-days:{seed}")
    # move_blocks labels in sorted source order. Copy only the original
    # calls from those rows, retaining conflicts on any sampled day.
    for alias, limit in zip(answers["pia_icao"], limits, strict=True):
        days = signals[alias]
        n = min(len(days), limit)
        visible.append(n)
        for day in rng.sample(sorted(days), n):
            for index, call in days[day]:
                restored[index] = call
    selected = pl.Series("restored", restored, dtype=pl.String)
    return stripped.with_columns(
        callsign=pl.coalesce(selected, "callsign")
    ), answers.with_columns(requested_days=limits, visible_days=pl.Series(visible))


def split_calendar(
    flights,
    blocks,
    *,
    skip_neighbors=False,
    skip_one=False,
    keep_services=False,
    keep_broadcasts=False,
    seed=0,
):
    """Hide identity metadata and, by default, every interval callsign."""
    marked, answers = move_blocks(
        flights, blocks, skip_neighbors=skip_neighbors, skip_one=skip_one
    )
    stripped = strip_identity(marked, keep_services=keep_services)
    if keep_broadcasts:
        return _restore_broadcasts(marked, stripped, blocks, answers, seed)
    return stripped, answers


def split_services(frame: pl.DataFrame, designators: tuple[str, ...]):
    """Give all flights on the named services a single alias per aircraft.

    Split on real changes of callsign without using route, timing or LADD.
    The alias retains only a normalized service number as its callsign.
    Other flights stay under the ordinary address, including flights with
    no recorded callsign. No service flight remains in the ordinary history.
    """
    marked = frame.with_columns(pia=_service_legs(designators))
    counts = marked.group_by("icao").agg(pl.len(), pl.col("pia").sum()).sort("icao")
    if (
        counts.is_empty()
        or counts.filter((pl.col("pia") == 0) | (pl.col("pia") == pl.col("len"))).height
    ):
        raise ValueError("Each service split needs flights on both addresses")
    ids = {code: f"masked{i}" for i, code in enumerate(counts["icao"])}
    answers = counts.select(
        pl.col("icao").replace_strict(ids).alias("pia_icao"),
        pl.col("icao").alias("real"),
        pl.when(pl.col("pia") == 1)
        .then(pl.lit(SERVICE_SIZES[0]))
        .when(pl.col("pia") < 10)
        .then(pl.lit(SERVICE_SIZES[1]))
        .otherwise(pl.lit(SERVICE_SIZES[2]))
        .alias("mode"),
    )
    masked = strip_identity(marked, keep_services=True).with_columns(
        icao=pl.when("pia")
        .then(pl.col("icao").replace_strict(ids))
        .otherwise(pl.col("icao")),
    )
    return masked, answers


def _series(n: int, mode: str, rng: random.Random) -> list[int | None]:
    """Simulate successive aliases and returns to the ordinary address (0).

    Choose the schedule without inspecting routes or evidence. For rapid
    changes, reuse some aliases later in the same window. In the loss test
    a missing flight (None) is removed from both sides of the comparison.
    """
    if n < 20:
        raise ValueError("Multiple masks require at least 20 flights")
    rapid = mode.startswith("rapid")
    length = min(rng.randint(n // 2, 4 * n // 5), 180 if rapid else n)
    start = rng.randint(0, n - length)
    if rapid:
        slots = [1, 2]
        last = 2
        while len(slots) < length:
            if rng.random() < 0.4:
                address = rng.randint(0, last)
            else:
                last += 1
                address = last
            slots.extend([address] * rng.randint(1, 4))
        slots = slots[:length]
    else:
        k = rng.randint(2, min(6, (length - 1) // 2))
        order = list(range(1, k + 1))
        if mode == "reused":
            order += [0, *order]
        cuts = sorted(rng.sample(range(1, length), len(order) - 1))
        slots = [order[bisect_right(cuts, i)] for i in range(length)]
    result = [0] * start + slots + [0] * (n - start - length)
    if mode == "rapid_missing":
        keep = {start, start + 1, 0 if start else n - 1}
        return [
            v if i in keep or rng.random() >= 0.15 else None
            for i, v in enumerate(result)
        ]
    return result


def mask(
    frame: pl.DataFrame,
    count: int,
    seed: int = 31848,
    *,
    sparse: bool = False,
    low_activity: bool = False,
    multiple: bool = False,
):
    """Keep timing and location noise. Remove all explicit identity fields."""
    rng = random.Random(seed)
    modes = _modes(sparse, low_activity, multiple)
    answers = []
    groups = []
    for i, history in enumerate(
        frame.sort(["icao", "takeoff_time"]).partition_by("icao")
    ):
        n = len(history)
        mode = modes[i % len(modes)]
        if multiple:
            real = history["icao"][0]
            schedule = _series(n, mode, rng)
            ids = {v: f"masked{i}-{v}" for v in schedule if v}
            answers.extend((ids[v], real, mode) for v in sorted(ids))
            groups.append(
                history.with_columns(
                    pl.Series("icao", [ids.get(v, real) for v in schedule]),
                    pl.Series("pia", [bool(v) for v in schedule]),
                ).filter(pl.Series([v is not None for v in schedule]))
            )
            continue
        if low_activity:
            # Test sparse evidence on both sides. Split once at a random
            # interior boundary, retaining at least one flight per address.
            if not 2 <= n <= 19:
                raise ValueError("Low-activity histories need 2 to 19 flights")
            mode = next(k for k, (lo, hi) in LOW_ACTIVITY.items() if lo <= n <= hi)
            position = rng.choice(("prefix", "suffix"))
            length = rng.randrange(1, n)
        elif sparse:
            # Balance all three positions within each size group. These
            # small blocks model aliases with very few observed flights.
            position = POSITIONS[(i // len(modes)) % len(POSITIONS)]
            length = rng.randint(*SPARSE_SIZES[mode])
        else:
            position = mode
            length = max(2, int(n * rng.uniform(0.1, 0.85)))
        if position == "prefix":
            start = 0
        elif position == "suffix":
            start = n - length
        else:
            start = rng.randint(1, n - length - 1)
        flags = [start <= k < start + length for k in range(n)]
        if mode == "rotating":
            period = rng.randint(4, 16)
            flags = [(k // period) % 2 == 1 for k in range(n)]
        alias = f"masked{i}"
        real = history["icao"][0]
        history = history.with_columns(pl.Series("pia", flags))
        if mode == "missing":
            keep = [rng.random() > 0.15 for _ in range(n)]
            if not any(keep[start : start + length]):
                keep[start] = True
            if not any(keep[:start]) and not any(keep[start + length :]):
                keep[0] = True
            history = history.filter(pl.Series(keep))
        if not history["pia"].any():
            continue
        answers.append((alias, real, mode))
        groups.append(
            history.with_columns(
                pl.when("pia")
                .then(pl.lit(alias))
                .otherwise(pl.col("icao"))
                .alias("icao"),
            )
        )
    if len(groups) != count:
        raise ValueError(f"Expected {count} masked histories, got {len(groups)}")
    return strip_identity(pl.concat(groups)), pl.DataFrame(
        answers, schema=["pia_icao", "real", "mode"], orient="row"
    )


def masked_requests(
    masked: pl.DataFrame, truth: dict[str, str], ids: set[str], dates: set[date]
):
    """Choose independent traces on each side of the artificial switch.

    A trace contains a whole UTC day. Discard days containing observations
    of both identities before choosing the longest six days per address.
    """
    samples = masked.select(
        "icao",
        pl.col("icao").replace(truth).alias("physical"),
        pl.col("takeoff_time").dt.date().alias("day"),
        pl.col("landing_time").dt.date().alias("last_day"),
        (pl.col("landing_time") - pl.col("takeoff_time")).alias("duration"),
    )
    # A flight landing after midnight occupies more than its departure day.
    shared = (
        samples.select(
            "physical", "icao", pl.date_ranges("day", "last_day").alias("day")
        )
        .explode("day", empty_as_null=False)
        .group_by("physical", "day")
        .agg(pl.col("icao").n_unique())
        .filter(pl.col("icao") > 1)
    )
    return (
        samples.filter(pl.col("day").is_in(sorted(dates)))
        .join(shared, on=["physical", "day"], how="anti")
        .filter(pl.col("icao").is_in(sorted(ids)))
        .group_by("icao", "day", "physical")
        .agg(pl.col("duration").sum())
        .sort(["icao", "duration", "day"], descending=[False, True, False])
        .group_by("icao", maintain_order=True)
        .head(6)
        .select("day", "icao", "physical")
    )


def masked_profiles(solver, prepared, masked, truth, root, cache=None):
    ids = profile_ids(solver)
    dates = trace_dates(root, cache)
    controls = ids - truth.keys() - set(truth.values())
    ordinary = profile_requests(prepared, controls, dates).with_columns(
        pl.col("icao").alias("physical")
    )
    requests = pl.concat([ordinary, masked_requests(masked, truth, ids, dates)]).sort(
        "day", "physical"
    )
    return sample_profiles(requests, root, cache)


def masked_altitudes(
    path: Path, masked: pl.DataFrame, answers: pl.DataFrame
) -> pl.DataFrame:
    """Discard mixed and unobserved days, including intervening UTC midnights."""
    reports = pl.read_parquet(path, columns=["icao", "day", "offset_ft"])
    selected = pl.col("icao").is_in(answers["real"].implode())
    split = split_days(reports.filter(selected), masked, answers)
    return pl.concat([reports.filter(~selected), split.select(reports.columns)])


def selection_digest(ids: list[str]) -> str:
    """Link a report to its exact selection without listing aircraft in JSON."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def registration_evidence(flights: pl.DataFrame) -> pl.DataFrame:
    """Check the source-address labels *after* the masked evaluation.

    Sometimes one ordinary address repeatedly transmits the registration
    of a different aircraft. Keep the original address as the answer even
    then. Report which labels have corroboration on separate UTC dates.
    """
    observed = flights.select(
        "icao", pl.col("takeoff_time").dt.date(), "callsign"
    ).unique()
    targets = {
        call: registration_target(call, set())
        for call in observed["callsign"].drop_nulls().unique()
    }
    votes = defaultdict(lambda: defaultdict(set))
    for real, day, call in observed.iter_rows():
        if candidate := targets.get(call):
            votes[real][candidate].add(day)
    rows = []
    for real in sorted(set(flights["icao"])):
        target = None
        names = votes[real]
        if len(names) > 1:
            status = "mixed"
        elif names and len(next(iter(names.values()))) >= 2:
            target = next(iter(names))
            status = "repeated_self" if real == target else "repeated_other"
        else:
            status = "insufficient"
        rows.append((real, status, target))
    return pl.DataFrame(
        rows,
        schema={"real": pl.String, "support": pl.String, "reported": pl.String},
        orient="row",
    )


def recovery(cases: int, assigned: int, correct: int) -> dict:
    if not 0 <= correct <= assigned <= cases:
        raise ValueError("Invalid masked benchmark counts")
    return {
        "cases": cases,
        "correct": correct,
        "assigned": assigned,
        "wrong": assigned - correct,
        "precision": correct / assigned if assigned else None,
        "iid_lower_95": lower_bound(correct, assigned),
    }


def _withheld_count(cases: int, percent: int) -> int:
    # Round to the nearest whole aircraft, keeping both populations nonempty.
    count = (cases * percent + 50) // 100
    if not 0 < percent < 100 or not 0 < count < cases:
        raise ValueError(f"Cannot withhold {percent}% of {cases} aircraft")
    return count


def pool(reports: list[tuple[Path, Path]], excluded: set[str]) -> dict:
    """Sum counts from disjoint test cohorts and recompute the precision bound."""
    if not reports:
        raise ValueError("Expected at least one benchmark")
    seen = set(excluded)
    totals = []
    methods = defaultdict(list)
    evidence = defaultdict(list)
    broadcasts = defaultdict(list)
    modes = defaultdict(list)
    mixed = defaultdict(list)
    settings = None
    for selection, path in reports:
        report = json.loads(path.read_text())
        multiple = report.get("multiple", False)
        ids = pl.read_parquet(selection, columns=["icao"])["icao"].to_list()
        if (
            not ids
            or None in ids
            or len(set(ids)) != len(ids)
            or seen.intersection(ids)
        ):
            raise ValueError(f"Empty, invalid or overlapping selection in {selection}")
        seen.update(ids)
        counts = report["all"]
        units = counts["aircraft"] if multiple else counts
        if len(ids) != units["cases"] or report["selection_sha256"] != selection_digest(
            ids
        ):
            raise ValueError(f"Selection does not match {path}")
        config = {
            key: report[key]
            for key in (
                "prepared",
                "trace_root",
                "model_sha256",
                "signatures",
                "altitudes",
                "lower_altitudes",
            )
        }
        if (
            report.get("calendar")
            and report.get("blocks_sha256")
            != hashlib.sha256(selection.read_bytes()).hexdigest()
        ):
            raise ValueError("Calendar blocks do not match the benchmark")
        config["calendar"] = report.get("calendar")
        if report.get("patterns"):
            if (
                not multiple
                or report.get("patterns_sha256")
                != hashlib.sha256(selection.read_bytes()).hexdigest()
            ):
                raise ValueError("Schedule patterns do not match the benchmark")
            config["patterns"] = True
        config["keep_services"] = report.get("keep_services", False)
        config["keep_broadcasts"] = report.get("keep_broadcasts", False)
        config["use_register"] = report.get("use_register", False)
        config["conservative"] = report.get("conservative", False)
        config["reject_registration_conflicts"] = report.get(
            "reject_registration_conflicts", False
        )
        config["multiple"] = multiple
        config["service_split"] = report.get("service_split")
        config["aircraft_register"] = report.get("aircraft_register")
        config["missing_percent"] = sorted(map(int, report.get("mixed_absence", {})))
        if settings is not None and settings != config:
            raise ValueError("Cannot pool different measurement or model settings")
        settings = config
        for percent, trial in report.get("mixed_absence", {}).items():
            missing = trial["missing"]
            limit = _withheld_count(len(ids), int(percent))
            if (
                missing.get("aircraft", missing)["cases"] != limit
                or (missing["correct"] and not config["keep_broadcasts"])
                or trial["all"]["cases"] != counts["cases"]
                or any(
                    trial["present"][k] + missing[k] != trial["all"][k]
                    for k in ("cases", "assigned", "correct")
                )
            ):
                raise ValueError("Inconsistent partial absence counts")
            mixed[percent].append(trial)
        totals.append(counts)
        for name, values in report["by_method"].items():
            methods[name].append(values)
        for name, values in report.get("by_registration_evidence", {}).items():
            evidence[name].append(values)
        if config["keep_broadcasts"]:
            split = report["by_broadcast_days"]
            if any(
                sum(group[k] for group in split.values()) != counts[k]
                for k in (
                    "cases",
                    "assigned",
                    "correct",
                    "requested_days",
                    "visible_days",
                )
            ):
                raise ValueError("Broadcast groups must account for every case and day")
            for name, values in split.items():
                broadcasts[name].append(values)
        if multiple or config["service_split"] or config["calendar"]:
            if config.get("patterns"):
                categories = PATTERN_GROUPS
            elif multiple:
                categories = SERIES
            else:
                categories = POSITIONS if config["calendar"] else SERVICE_SIZES
            for mode in categories:
                modes[mode].append(report[mode])

    def combine(rows):
        combined = recovery(
            *(sum(row[k] for row in rows) for k in ("cases", "assigned", "correct"))
        )
        for field in (
            "wrong_if_absent",
            "wrong_without_histories",
            "correct_without_histories",
            "visible_days",
            "requested_days",
            "agreed_with_other",
            "wrong_with_airframe_records",
            "wrong_same_airframe",
            "with_records_if_absent",
            "same_airframe_if_absent",
            "with_records_without_histories",
            "same_airframe_without_histories",
        ):
            if any(field in row for row in rows):
                if not all(field in row for row in rows):
                    raise ValueError(f"Only some benchmarks measure {field}")
                combined[field] = sum(row[field] for row in rows)
        if "aircraft" in rows[0]:
            del combined["iid_lower_95"]
            combined["aircraft"] = combine([row["aircraft"] for row in rows])
            combined["max_wrong_per_aircraft"] = max(
                row["max_wrong_per_aircraft"] for row in rows
            )
        return combined

    result = combine(totals)
    if (
        evidence
        and sum(v["cases"] for rows in evidence.values() for v in rows)
        != result["cases"]
    ):
        raise ValueError("Registration evidence must account for every case")
    result["coverage"] = result["assigned"] / result["cases"]
    return {
        "cohorts": len(totals),
        "settings": settings,
        "all": result,
        "mixed_absence": {
            percent: {
                group: combine([trial[group] for trial in trials])
                for group in ("all", "present", "missing")
            }
            for percent, trials in mixed.items()
        },
        "by_method": {k: combine(v) for k, v in sorted(methods.items())},
        "by_registration_evidence": {
            k: combine(v) for k, v in sorted(evidence.items())
        },
        **(
            {"by_broadcast_days": {k: combine(v) for k, v in broadcasts.items()}}
            if broadcasts
            else {}
        ),
        **{k: combine(v) for k, v in modes.items()},
    }


def _population(parts, service_split, low_activity, ladd):
    """Check eligibility one partition at a time. Each contains whole histories."""
    if service_split:
        measures = (_service_legs(service_split).sum().alias("service"),)
        eligible = (pl.col("service") > 0) & (pl.col("service") < pl.col("len"))
    else:
        measures = (
            pl.col("ladd").any(),
            pl.col("category").mode().sort().first(),
            (pl.col("landing_time").max() - pl.col("takeoff_time").min())
            .dt.total_days()
            .alias("days"),
        )
        activity = (
            pl.col("len").is_between(2, 19)
            if low_activity
            else pl.col("len").is_between(20, 1400) & (pl.col("days") >= 120)
        )
        eligible = (
            activity
            & (pl.col("ladd") == ladd)
            & pl.col("category").is_in(["A1", "A2", "A3", "A7"])
        )
    return pl.concat(
        [
            pl.scan_parquet(part, hive_partitioning=False)
            .group_by("icao")
            .agg(pl.len(), *measures)
            .filter(eligible)
            .select("icao")
            .collect()
            for part in parts
        ]
    ).sort("icao")


def benchmark(
    prepared: Path,
    count: int | None = None,
    *,
    seed: int = 28374,
    excluded: set[str] | None = None,
    ladd: bool = True,
    sparse: bool = False,
    low_activity: bool = False,
    multiple: bool = False,
    patterns: bool = False,
    service_split: tuple[str, ...] = (),
    calendar: str | None = None,
    keep_services: bool = False,
    keep_broadcasts: bool = False,
    trace_root: Path | None = None,
    profile_cache: Path | None = None,
    selection: Path | None = None,
    save_selection: Path | None = None,
    history_model: Path | None = None,
    signatures: Path | None = None,
    altitudes: Path | None = None,
    lower_altitudes: Path | None = None,
    aircraft_register: Path | None = None,
    use_register: bool = False,
    conservative: bool = False,
    reject_registration_conflicts: bool = False,
    check_absence: bool = False,
    missing_percent: tuple[int, ...] = (),
) -> dict:
    # Replay an earlier study on exactly the same aircraft and masks. Apply
    # eligibility and exclusions even when using an explicit selection.
    if profile_cache and not trace_root:
        raise ValueError("A daily profile cache requires a local trace root")
    if lower_altitudes and not altitudes:
        raise ValueError("Lower-altitude comparisons require cruise measurements")
    if keep_services and calendar is None:
        raise ValueError("Keeping service callsigns requires calendar blocks")
    if keep_broadcasts and calendar is None:
        raise ValueError("Keeping broadcasts requires calendar blocks")
    if use_register and not aircraft_register:
        raise ValueError("Registration checks require an aircraft register")
    if patterns:
        if (
            not selection
            or save_selection
            or sparse
            or low_activity
            or service_split
            or multiple
            or not ladd
            or calendar
        ):
            raise ValueError("Schedule patterns need their own selection and mask")
        multiple = True
    chosen = (
        pl.read_parquet(selection, columns=["icao"])["icao"].to_list()
        if selection
        else None
    )
    if calendar is not None:
        if (
            calendar not in ("contiguous", "skip-one", "skip-neighbors")
            or not selection
        ):
            raise ValueError("A calendar benchmark needs a mode and a block selection")
        if (
            sparse
            or low_activity
            or multiple
            or service_split
            or not ladd
            or save_selection
        ):
            raise ValueError("Calendar blocks already specify the masks and selection")
    if service_split and (sparse or low_activity or multiple or not ladd):
        raise ValueError(
            "Service splits include both LADD groups and cannot be combined with other masks"
        )
    service_split = tuple(sorted(set(service_split)))
    modes = SERVICE_SIZES if service_split else _modes(sparse, low_activity, multiple)
    # Check completeness before drawing a cohort or writing its selection.
    parts = prepared_parts(prepared)
    ordinary = pl.scan_parquet(parts, hive_partitioning=False)
    # A calendar selection was drawn from both LADD groups. Validate every
    # interval against its original history before removing any flight.
    if patterns:
        population = pl.DataFrame({"icao": chosen})
        modes = PATTERN_GROUPS
    elif calendar:
        population = pl.DataFrame({"icao": chosen})
        modes = POSITIONS
    else:
        population = _population(parts, service_split, low_activity, ladd)
    if excluded:
        population = population.filter(~pl.col("icao").is_in(sorted(excluded)))
    if count is None:
        default = len(population) if service_split else 800
        count = len(chosen) if chosen is not None else default
    if count <= 0:
        raise ValueError("The benchmark needs at least one history")
    withheld = {
        percent: _withheld_count(count, percent)
        for percent in sorted(set(missing_percent), reverse=True)
    }
    if chosen is None and len(population) < count:
        raise ValueError(
            f"Only {len(population)} eligible histories for {count} requested masks"
        )
    if chosen is None:
        ids = population.sample(n=count, seed=seed)["icao"].to_list()
    else:
        if len(chosen) != count or len(set(chosen)) != count:
            raise ValueError(f"Expected {count} distinct aircraft in the selection")
        if set(chosen) - set(population["icao"]):
            raise ValueError("Selection contains ineligible or excluded aircraft")
        ids = sorted(chosen)
    if save_selection:
        save_selection.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        pl.DataFrame({"icao": sorted(ids)}).write_parquet(save_selection)
    flights = ordinary.filter(pl.col("icao").is_in(ids)).collect()
    if patterns:
        marked, answers = move_patterns(flights, pl.read_parquet(selection))
        masked = strip_identity(marked)
    elif calendar:
        masked, answers = split_calendar(
            flights,
            pl.read_parquet(selection),
            skip_neighbors=calendar == "skip-neighbors",
            skip_one=calendar == "skip-one",
            keep_services=keep_services,
            keep_broadcasts=keep_broadcasts,
            seed=seed,
        )
    elif service_split:
        masked, answers = split_services(flights, service_split)
    else:
        masked, answers = mask(
            flights,
            count,
            seed + 3474,
            sparse=sparse,
            low_activity=low_activity,
            multiple=multiple,
        )
    weights = model_digests(history_model, signatures)
    register = read_register(aircraft_register) if use_register else None
    solver = IdentitySolver(
        masked.filter("pia"),
        aircraft_register=register,
        history_model=load_model(
            history_model, signatures, masked=masked, labels=answers
        ),
        altitude_observations=(
            masked_altitudes(altitudes, masked, answers) if altitudes else None
        ),
        lower_altitude_observations=(
            masked_altitudes(lower_altitudes, masked, answers)
            if lower_altitudes
            else None
        ),
    )
    # No original copy of a masked flight may remain in the background.
    for batch in batches(prepared):
        solver.add_batch(batch.filter(~pl.col("icao").is_in(ids)))
    truth = dict(answers.select("pia_icao", "real").iter_rows())

    def sample():
        if trace_root is None:
            return {}
        return masked_profiles(
            solver, prepared, masked, truth, trace_root, profile_cache
        )

    # Resolve the whole cohort before introducing *any* true counterpart.
    # This reselects profile candidates in the reduced population and prevents
    # one aircraft from influencing even a different alias's ranking.
    policies = tuple(
        Policy(
            joint=joint,
            conservative=conservative,
            reject_registration_conflicts=reject_registration_conflicts,
        )
        for joint in (True, False)
    )
    absent = {}

    def substitutes(frame, condition):
        # A valid broadcast can still be right with the entire ordinary
        # history removed. Truth is consulted only after this solve.
        right = pl.lit(False)
        if keep_broadcasts and condition == "without_histories":
            right = pl.col("accepted") & (
                pl.col("predicted_icao") == pl.col("pia_icao").replace_strict(truth)
            ).fill_null(False)
        wrong = pl.col("accepted") & ~right
        return frame.select(
            "pia_icao",
            wrong.alias(f"wrong_{condition}"),
            right.alias(f"correct_{condition}"),
            pl.when(wrong).then("predicted_icao").alias(f"substitute_{condition}"),
        )

    if check_absence:
        if solver.seen.intersection(ids):
            raise ValueError("An absent history survived the control")
        background = sample()
        for policy in policies:
            absent[policy.joint] = substitutes(
                solver.resolve(policy, background), "without_histories"
            )

    def scored(predictions):
        rows = answers.join(predictions, on="pia_icao", validate="1:1")
        if rows.height != answers.height:
            raise ValueError("An address is missing from the benchmark results")
        return rows.with_columns(
            (pl.col("accepted") & (pl.col("real") == pl.col("predicted_icao"))).alias(
                "correct"
            )
        )

    # Withhold entire aircraft, so repeated aliases always lose their
    # counterpart together. Nested sets let us add each ordinary history
    # just once. Reselect profiles and rerank at every population size.
    remaining = sorted(ids)
    random.Random(f"absence:{seed}").shuffle(remaining)
    counterparts = masked.filter(~pl.col("pia"))
    mixed = {}
    for percent, n in withheld.items():
        solver.add_batch(counterparts.filter(pl.col("icao").is_in(remaining[n:])))
        remaining = remaining[:n]
        rows = scored(solver.resolve(policies[0], profiles=sample())).with_columns(
            pl.col("real").is_in(remaining).alias("missing")
        )
        if solver.seen.intersection(remaining) or (
            not keep_broadcasts
            and rows.filter(
                "accepted", pl.col("predicted_icao").is_in(remaining)
            ).height
        ):
            raise ValueError("An absent counterpart survived the control")
        mixed[str(percent)] = rows
    solver.add_batch(counterparts.filter(pl.col("icao").is_in(remaining)))
    profiles = sample()

    def evaluate_policy(policy):
        predictions = solver.resolve(policy, profiles)
        # Remove only the correct pairing for each alias. All distractors remain.
        negatives = substitutes(
            solver.resolve(policy, profiles, forbidden_mapping=truth), "if_absent"
        )
        result = predictions.join(negatives, on="pia_icao")
        if check_absence:
            result = result.join(absent[policy.joint], on="pia_icao")
        return scored(result)

    def compare_airframes(pairs):
        # Even a change of registration on the same aircraft counts as
        # an address error. Both codes need unique, complete records.
        checked = [
            airframes[i] == airframes[j]
            for i, j in pairs.iter_rows()
            if i in airframes and j in airframes
        ]
        return len(checked), sum(checked)

    def recovered(df):
        stats = recovery(df.height, df["accepted"].sum(), df["correct"].sum())
        if aircraft_register:
            pairs = df.filter("accepted", ~pl.col("correct")).select(
                "real", "predicted_icao"
            )
            checked, same = compare_airframes(pairs)
            stats["wrong_with_airframe_records"] = checked
            stats["wrong_same_airframe"] = same
        if multiple:
            # Errors on successive aliases of one aircraft are correlated.
            # Only give a binomial bound at the aircraft level.
            del stats["iid_lower_95"]
            by_real = df.group_by("real").agg(
                pl.col("accepted").any(),
                (pl.col("accepted") & ~pl.col("correct")).sum().alias("errors"),
            )
            n = by_real["accepted"].sum()
            stats["aircraft"] = recovery(
                len(by_real), n, n - (by_real["errors"] > 0).sum()
            )
            stats["max_wrong_per_aircraft"] = by_real["errors"].max() or 0
        return stats

    def summarize(df):
        stats = recovered(df)
        stats["coverage"] = stats["assigned"] / len(df) if len(df) else None
        if keep_broadcasts:
            stats["requested_days"] = df["requested_days"].sum()
            stats["visible_days"] = df["visible_days"].sum()
            if check_absence:
                stats["correct_without_histories"] = df[
                    "correct_without_histories"
                ].sum()
        for condition in controls:
            field = f"wrong_{condition}"
            stats[field] = df[field].sum()
            if multiple:
                stats["aircraft"][field] = df.filter(field)["real"].n_unique()
            if aircraft_register:
                pairs = df.filter(field).select("real", f"substitute_{condition}")
                checked, same = compare_airframes(pairs)
                stats[f"with_records_{condition}"] = checked
                stats[f"same_airframe_{condition}"] = same
        return stats

    result, independent = map(evaluate_policy, policies)
    controls = ["if_absent"]
    if check_absence:
        controls.append("without_histories")
    airframes = {}
    if aircraft_register:
        trials = pl.concat([result, independent])
        errors = pl.concat(
            [
                rows.filter("accepted", ~pl.col("correct")).select(
                    "real", "predicted_icao"
                )
                for rows in (trials, *mixed.values())
            ]
        )
        wanted = set(errors["real"]) | set(errors["predicted_icao"].drop_nulls())
        for condition in controls:
            replacements = trials.filter(f"wrong_{condition}")
            wanted.update(replacements["real"])
            wanted.update(replacements[f"substitute_{condition}"].drop_nulls())
        if wanted:
            if register is None:
                register = read_register(aircraft_register)
            airframes = registered_airframes(register, wanted)
    # These evidence strata are computed after scoring. Neither contrary
    # nor missing evidence removes a case from the denominator.
    checked = result.join(registration_evidence(flights), on="real", validate="m:1")
    by_evidence = {}
    for (status,), rows in checked.sort("support").group_by(
        "support", maintain_order=True
    ):
        by_evidence[status] = summarize(rows)
        if status == "repeated_other":
            by_evidence[status]["agreed_with_other"] = rows.filter(
                "accepted", pl.col("predicted_icao") == pl.col("reported")
            ).height
    by_broadcast = {}
    if keep_broadcasts:
        days = pl.col("visible_days")
        by_broadcast = {
            key: summarize(result.filter(condition))
            for key, condition in (
                ("none", days == 0),
                ("one", days == 1),
                ("repeated", days >= 2),
            )
        }
    return {
        "prepared": str(prepared),
        "selection_sha256": selection_digest(ids),
        "trace_root": str(trace_root) if trace_root else None,
        "model_sha256": weights,
        "seed": seed,
        "keep_services": keep_services,
        "keep_broadcasts": keep_broadcasts,
        "use_register": use_register,
        "conservative": conservative,
        "reject_registration_conflicts": reject_registration_conflicts,
        "ladd": None if service_split or calendar or patterns else ladd,
        **(
            {
                "patterns": True,
                "patterns_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
            }
            if patterns
            else {}
        ),
        **(
            {
                "calendar": calendar,
                "blocks_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
                "omitted_neighbors": len(flights) - len(masked),
            }
            if calendar
            else {}
        ),
        "service_split": list(service_split) or None,
        "sparse": sparse,
        "low_activity": low_activity,
        "multiple": multiple,
        "eligible": population.height,
        "profiles": len(profiles),
        "profile_cache": str(profile_cache) if profile_cache else None,
        "history_model": str(history_model) if history_model else None,
        "signatures": str(signatures) if signatures else None,
        "altitudes": str(altitudes) if altitudes else None,
        "lower_altitudes": str(lower_altitudes) if lower_altitudes else None,
        "aircraft_register": str(aircraft_register) if aircraft_register else None,
        "all": summarize(result),
        "mixed_absence": {
            percent: {
                "all": recovered(rows),
                "present": recovered(rows.filter(~pl.col("missing"))),
                "missing": recovered(rows.filter("missing")),
            }
            for percent, rows in mixed.items()
        },
        "independent": summarize(independent),
        "by_registration_evidence": by_evidence,
        **({"by_broadcast_days": by_broadcast} if keep_broadcasts else {}),
        "by_method": {
            method: recovered(subset)
            for (method,), subset in result.filter("accepted")
            .sort("reason")
            .group_by("reason", maintain_order=True)
        },
        "joint_assignment_changes": assignment_changes(independent, result, set(truth)),
        **{m: summarize(result.filter(pl.col("mode") == m)) for m in modes},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepared", type=Path)
    source.add_argument(
        "--pool",
        nargs=2,
        type=Path,
        action="append",
        metavar=("SELECTION", "REPORT"),
        help="Combine saved benchmarks. Repeat for each disjoint group and supply --exclude.",
    )
    parser.add_argument(
        "--count",
        type=int,
        help="Defaults to the selection size, all service splits, or 800",
    )
    parser.add_argument("--seed", type=int, default=28374)
    parser.add_argument(
        "--history-model",
        type=Path,
        help="Optional local masked-history model. Use --exclude for its training set.",
    )
    parser.add_argument(
        "--signatures",
        type=Path,
        help="Rebuild measurements for each side of a masked history from local days",
    )
    parser.add_argument(
        "--altitudes",
        type=Path,
        help="Split daily altitude offsets using the same masks as the flight histories",
    )
    parser.add_argument(
        "--lower-altitudes",
        type=Path,
        help="Optional lower altitude band, also split by mask and UTC day",
    )
    parser.add_argument(
        "--aircraft-register",
        type=Path,
        help="Check wrong predictions for a registration change after scoring",
    )
    parser.add_argument(
        "--use-register",
        action="store_true",
        help="Also give the solver the local register during inference",
    )
    parser.add_argument(
        "--conservative",
        action="store_true",
        help="Apply the conservative policy to every solve, including missing histories",
    )
    parser.add_argument(
        "--reject-registration-conflicts",
        action="store_true",
        help="Withhold predictions contradicted by a directly observed registration",
    )
    parser.add_argument(
        "--keep-broadcasts",
        action="store_true",
        help="Keep the masked aircraft's own registration broadcasts up to each calendar's day limit",
    )
    parser.add_argument(
        "--keep-services",
        action="store_true",
        help="Preserve normalized service numbers during calendar masks",
    )
    parser.add_argument(
        "--check-absence",
        action="store_true",
        help="Also run without any ordinary history from the selected aircraft",
    )
    parser.add_argument(
        "--missing-percent",
        type=int,
        nargs="+",
        default=(),
        help="Also run with these percentages of ordinary counterparts removed",
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        nargs="+",
        help="Parquet files with an icao column of aircraft to exclude",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        help="Replay a saved aircraft selection. Use the original seed to repeat masks.",
    )
    parser.add_argument(
        "--save-selection",
        type=Path,
        help="Save the selected addresses for exclusion from later tests",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--calendar",
        choices=("contiguous", "skip-one", "skip-neighbors"),
        help="Replay --selection from calendar_masks.py, optionally omitting adjacent legs",
    )
    scope.add_argument(
        "--sparse",
        action="store_true",
        help="Hide short blocks of one, two to four or five to nine flights",
    )
    scope.add_argument(
        "--low-activity",
        action="store_true",
        help="Split a history of 2 to 19 total flights at one random boundary",
    )
    scope.add_argument(
        "--multiple",
        action="store_true",
        help="Conceal several aliases per aircraft and count errors by aircraft and address",
    )
    scope.add_argument(
        "--patterns",
        action="store_true",
        help="Replay a selection of address changes from pattern_masks.py",
    )
    scope.add_argument(
        "--service-split",
        nargs="+",
        type=str.upper,
        default=(),
        help="Move all flights on these three-letter services to the alias. Defaults to every eligible aircraft in both LADD groups.",
    )
    parser.add_argument(
        "--non-ladd",
        action="store_true",
        help="Stress test on aircraft never flagged LADD",
    )
    parser.add_argument(
        "--trace-root",
        type=Path,
        help="Use independent local equipment observations on each side of the mask",
    )
    parser.add_argument(
        "--profile-cache",
        type=Path,
        help="Reuse daily samples in this Parquet file for an unchanged --trace-root",
    )
    args = parser.parse_args()
    excluded = (
        {
            i
            for path in args.exclude
            for i in pl.read_parquet(path, columns=["icao"])["icao"]
        }
        if args.exclude
        else None
    )
    if args.pool:
        if excluded is None:
            parser.error("Use --exclude to check for development aircraft")
        print(json.dumps(pool(args.pool, excluded), indent=2))
        sys.exit(0)
    print(
        json.dumps(
            benchmark(
                args.prepared,
                args.count,
                seed=args.seed,
                excluded=excluded,
                ladd=not args.non_ladd,
                sparse=args.sparse,
                low_activity=args.low_activity,
                multiple=args.multiple,
                patterns=args.patterns,
                service_split=tuple(args.service_split),
                calendar=args.calendar,
                keep_services=args.keep_services,
                keep_broadcasts=args.keep_broadcasts,
                trace_root=args.trace_root,
                profile_cache=args.profile_cache,
                selection=args.selection,
                save_selection=args.save_selection,
                history_model=args.history_model,
                signatures=args.signatures,
                altitudes=args.altitudes,
                lower_altitudes=args.lower_altitudes,
                aircraft_register=args.aircraft_register,
                use_register=args.use_register,
                conservative=args.conservative,
                reject_registration_conflicts=args.reject_registration_conflicts,
                check_absence=args.check_absence,
                missing_percent=tuple(args.missing_percent),
            ),
            indent=2,
        )
    )
