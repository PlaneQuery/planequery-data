"""Check assignments and their reference labels against contemporaneous positions.

An aircraft may transmit while parked or for too short a time to generate
a flight. Inspect the underlying reports independently of the flight table.
The audit never changes a prediction or removes a disagreement from the score.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from itertools import chain, combinations, pairwise
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from data_engineering.adsb.partitions import icao_bucket
from pia.local import CATALOGUE
from pia.overlaps import identity_matches
from pia.study import read_observations
from scripts.pia.evaluate_local import (
    _reference_groups,
    _transmitted_registrations,
    agreement,
    reference_targets,
)


def distance_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    a, b = radians(lat_a), radians(lat_b)
    dx = radians(lon_b - lon_a)
    h = sin((b - a) / 2) ** 2 + cos(a) * cos(b) * sin(dx / 2) ** 2
    return 12_742 * asin(sqrt(min(1, h)))


class PositionAudit:
    """Screen same-day near-simultaneous reports and travel between reports."""

    def __init__(self, mapping: dict[str, str], scopes=None):
        self.mapping = dict(mapping)
        self.aliases = set(mapping)
        self.scopes = scopes or {}
        if any(
            not isinstance(first, date) or not isinstance(last, date) or first > last
            for first, last in self.scopes.values()
        ):
            raise ValueError("Invalid assignment scope")
        self.groups = defaultdict(set)
        for alias, target in mapping.items():
            self.groups[target].update((alias, target))
        self.changes = self.close_in_time = self.conflicts = 0
        self.checks = Counter()
        self.disputes = Counter()
        self.seen = set()
        self.addresses = set(chain.from_iterable(self.groups.values()))
        self.previous = {}
        self.transfers = self.overnight = 0
        self.compared = set()
        self.direct = set()
        self.direct_within_30s = set()
        self.improbable = Counter()

    def _travel(self, left, right, *, overnight=False):
        t, i, lat, lon = left
        u, j, a, b = right
        elapsed = u - t
        if i == j or elapsed > 86_400_000:
            return
        if elapsed < 0:
            raise ValueError("Positions must be supplied in chronological order")
        self.transfers += 1
        self.overnight += int(overnight)
        self.compared.update((i, j))
        if (i in self.aliases) != (j in self.aliases):
            # Each group has one ordinary address. A transition between two
            # aliases checks their compatibility without testing that address.
            alias = i if i in self.aliases else j
            self.direct.add(alias)
            if elapsed <= 30_000:
                self.direct_within_30s.add(alias)
        # A conservative plausibility screen. Leave a fixed allowance for
        # position errors even if two time stamps are exactly equal.
        if distance_km(lat, lon, a, b) > 50 + 1500 * elapsed / 3_600_000:
            self.improbable[tuple(sorted((i, j)))] += 1

    def travel_summary(self):
        disputed = set(chain.from_iterable(self.improbable)) & self.aliases
        return {
            "aliases_with_comparisons": len(self.compared & self.aliases),
            "changes_within_24h": self.transfers,
            "including_across_midnight": self.overnight,
            "changes_over_1500kmh_plus_50km": self.improbable.total(),
            "disputed_pairs": len(self.improbable),
            "aliases_in_disputes": len(disputed),
        }

    def travel_coverage(self, population: set[str]) -> dict[str, int]:
        """Count each assigned alias once, including untested addresses.

        Select the population after testing every pair. An alias outside the
        catalogue can still conflict with a catalogue assignment. A direct
        comparison takes precedence when both types of comparison exist.
        """
        aliases = self.aliases & population
        compared = aliases & self.compared
        disputed = set(chain.from_iterable(self.improbable))
        return {
            "assigned": len(aliases),
            "with_target": len(aliases & self.direct),
            "with_target_within_30s": len(aliases & self.direct_within_30s),
            "only_with_other_aliases": len(compared - self.direct),
            "without_comparisons": len(aliases - compared),
            "in_disputes": len(aliases & disputed),
        }

    def across_midnight(self, day, tracks):
        """Test only the last-to-first transition for each pair across UTC dates."""
        today = {
            i: points
            for i, points in tracks.items()
            if i in self.addresses and self._in_scope(i, day)
        }
        starts = {i: min(points) for i, points in today.items()}
        for group in self.groups.values():
            for i in group & self.previous.keys():
                for j in group & starts.keys():
                    if i == j:
                        continue
                    if j in self.previous and self.previous[j] > self.previous[i]:
                        continue
                    if i in starts and starts[i] < starts[j]:
                        continue
                    self._travel(self.previous[i], starts[j], overnight=True)
        self.previous = {i: max(points) for i, points in today.items()}

    def _in_scope(self, i, day):
        return i not in self.scopes or self.scopes[i][0] <= day <= self.scopes[i][1]

    def pairs(self, day: date, active: set[str]):
        for group in self.groups.values():
            members = [i for i in group & active if self._in_scope(i, day)]
            # Check two aliases of one target even when the ordinary
            # address is absent, including groups of three or more.
            yield from combinations(sorted(members), 2)

    def check(self, pair, tracks):
        i, j = pair
        if i not in tracks or j not in tracks:
            return
        self.checks[pair] += 1
        self.seen.update(pair)
        conflict = False
        points = sorted(tracks[i] + tracks[j])
        for left, right in pairwise(points):
            t, x, lat, lon = left
            u, y, a, b = right
            if x == y:
                continue
            self.changes += 1
            self._travel(left, right)
            if u - t > 30_000:
                continue
            self.close_in_time += 1
            if distance_km(lat, lon, a, b) > 50:
                self.conflicts += 1
                conflict = True
        if conflict:
            self.disputes[pair] += 1

    def summary(self):
        disputed = {i for pair in self.disputes for i in pair} & self.aliases
        return {
            "assignments": len(self.aliases),
            "aliases_with_comparisons": len(self.seen & self.aliases),
            "pairs": len(self.checks),
            "pair_days": self.checks.total(),
            "address_changes": self.changes,
            "changes_within_30s": self.close_in_time,
            "changes_over_50km_within_30s": self.conflicts,
            "disputed_pair_days": self.disputes.total(),
            "disputed_pairs": len(self.disputes),
            "aliases_in_disputes": len(disputed),
        }


def check_day(source: pl.LazyFrame, day: date, audits: list[PositionAudit]):
    codes = set().union(*(audit.addresses for audit in audits))
    data = (
        source.filter(
            pl.col("icao").is_in(sorted(codes)),
            pl.col("time").dt.date() == day,
            pl.col("lat").is_between(-90, 90),
            pl.col("lon").is_between(-180, 180),
        )
        .select(pl.col("time").dt.epoch("ms"), "icao", "lat", "lon")
        .collect(engine="streaming")
    )
    active = set(data["icao"].unique())
    queries = [(audit, pair) for audit in audits for pair in audit.pairs(day, active)]
    # A lone address needs only its two endpoints for the overnight test.
    complete = {i for _, pair in queries for i in pair}
    t = pl.col("time")
    data = data.filter(
        pl.col("icao").is_in(sorted(complete))
        | (t == t.min().over("icao"))
        | (t == t.max().over("icao"))
    ).unique()
    tracks = defaultdict(list)
    for row in data.iter_rows():
        tracks[row[1]].append(row)
    for audit in audits:
        audit.across_midnight(day, tracks)
    for audit, pair in queries:
        audit.check(pair, tracks)


def _score(mapping, references, audit):
    pairs = {
        tuple(sorted((i, j)))
        for i, j in references.items()
        if i in mapping and mapping[i] != j
    }
    return {
        "agreement": agreement(mapping, references),
        "disagreements_with_direct_reference_check": sum(
            i in audit.direct and references[i] != j
            for i, j in mapping.items()
            if i in references
        ),
        "disagreements_with_position_conflict_in_reference_pair": len(
            pairs & audit.disputes.keys()
        ),
        "disagreements_with_travel_conflict_in_reference_pair": len(
            pairs & audit.improbable.keys()
        ),
    }


def _comparison(mapping, references, rejected, audit):
    return {
        "references": audit.summary(),
        "excluded_conflicting_or_invalid": rejected,
        **_score(mapping, references, audit),
    }


def _alternative_checks(
    rejected: dict[str, set[str]], excluded: set[str]
) -> dict[tuple[str, str], PositionAudit]:
    """Check each contradictory report on its own, without inferring siblings."""
    checks = {}
    for alias, targets in rejected.items():
        ordinary = targets - excluded
        if len(ordinary) >= 2:
            for target in ordinary:
                checks[alias, target] = PositionAudit({alias: target})
    return checks


def _alternative_summary(
    mapping: dict[str, str], checks: dict[tuple[str, str], PositionAudit]
) -> dict:
    """Report direct checks on disputed references without scoring any of them.

    A single alias may have several competing reports. Count each ordinary
    address once, even if more than one source reported it.
    """
    matching, other = [], []
    for (alias, target), audit in checks.items():
        if alias in mapping:
            group = matching if target == mapping[alias] else other
            group.append(audit)

    def counts(group):
        return {
            "pairs": len(group),
            "with_travel_check": sum(bool(a.direct) for a in group),
            "with_travel_conflict": sum(bool(a.improbable) for a in group),
            "with_position_conflict": sum(bool(a.disputes) for a in group),
        }

    return {
        "assigned_with_multiple_ordinary_reports": len(
            mapping.keys() & {alias for alias, _ in checks}
        ),
        "supporting_prediction": counts(matching),
        "other_reported_targets": counts(other),
    }


def run(
    canonical_root: Path,
    diagnostics: Path,
    registrations: Path,
    output: Path,
    as_of: date | None = None,
    *,
    prepared: Path | None = None,
    callsigns: Path | None = None,
    overlap_links: Path | None = None,
    uncontested: Path | None = None,
):
    if uncontested is not None and overlap_links is None:
        raise ValueError("Supply the overlap links to check uncontested identities")
    if (prepared is None) != (callsigns is None):
        raise ValueError(
            "Supply both prepared flights and callsigns for broadcast checks"
        )
    rows = pl.read_csv(diagnostics, infer_schema_length=None, try_parse_dates=True)
    accepted = rows.filter("accepted")
    mapping = dict(accepted.select("pia_icao", "predicted_icao").iter_rows())
    if (
        len(mapping) != len(accepted)
        or None in mapping.values()
        or set(mapping.values()) & set(rows["pia_icao"])
    ):
        raise ValueError("Expected one ordinary target per accepted alias")
    scopes = {
        i: (a, b)
        for i, a, b in accepted.select(
            "pia_icao", "scope_start", "scope_end"
        ).iter_rows()
        if a is not None or b is not None
    }
    catalogue = set(pl.read_csv(CATALOGUE)["icao"])
    plans = read_observations(registrations, as_of)
    if "via_route" in plans:
        plans = plans.filter(~pl.col("via_route").fill_null(False))
    flown = set(rows.filter(pl.col("flight_count") > 0)["pia_icao"])
    excluded = set(rows["pia_icao"]) | catalogue
    references, rejected = reference_targets(rows, catalogue, plans, flown, excluded)
    proposed, baseline = PositionAudit(mapping, scopes), PositionAudit(references)
    audits = [proposed, baseline]
    selections = {}
    if overlap_links is not None:
        links = pl.read_csv(overlap_links, infer_schema_length=None)
        identities = identity_matches(rows, links)
        identity_map = dict(identities.select("pia_icao", "predicted_icao").iter_rows())
        # Also check sibling aliases sharing any of the new targets.
        selections["conservative_identities"] = PositionAudit(identity_map)
        selections["overlap_links"] = PositionAudit(
            dict(links.select("pia_icao", "registered_icao").iter_rows())
        )
        if uncontested is not None:
            fields = ["pia_icao", "predicted_icao", "timeline_compatible"]
            strict = pl.read_csv(
                uncontested,
                columns=fields,
                schema_overrides=identities.select(fields).schema,
            )
            if (
                strict["pia_icao"].n_unique() != len(strict)
                or strict.join(identities, on=fields, how="anti").height
            ):
                raise ValueError("Expected a subset of the conservative identities")
            for name, rows_to_check in (
                ("uncontested_identities", strict),
                ("uncontested_timelines", strict.filter("timeline_compatible")),
            ):
                selections[name] = PositionAudit(
                    dict(rows_to_check.select("pia_icao", "predicted_icao").iter_rows())
                )
    audits.extend(selections.values())
    if prepared is not None:
        flights = pl.read_parquet(prepared / "pia.parquet")
        if as_of:
            flights = flights.filter(pl.col("landing_time").dt.date() <= as_of)
        if set(flights["icao"]) != flown:
            raise ValueError("Prepared flights disagree with the diagnostic population")
        transmissions = _transmitted_registrations(
            flights, read_observations(callsigns, as_of), catalogue, excluded
        )
        expanded, rejected_groups = _reference_groups(
            rows, catalogue, plans, flown, excluded, transmissions=transmissions
        )
        broader = PositionAudit(expanded)
        audits.append(broader)
        alternatives = _alternative_checks(rejected_groups, excluded)
        audits.extend(alternatives.values())
    bucket = icao_bucket("a00000")
    days = set()
    for path in sorted(
        canonical_root.glob(f"year=*/month=*/day=*/icao_bucket={bucket}/data.parquet")
    ):
        day = date(*(int(part.split("=")[1]) for part in path.parts[-5:-2]))
        if as_of and day > as_of:
            continue
        if day in days:
            raise ValueError(f"Duplicate canonical partition for {day}")
        days.add(day)
        source = pl.scan_parquet(path, hive_partitioning=False)
        check_day(source, day, audits)
        if len(days) % 25 == 0:
            print(f"Checked {len(days)} partitions through {day}", flush=True)
    if not days:
        raise ValueError("No local US position reports")
    summary = {
        "days": len(days),
        "first": str(min(days)),
        "last": str(max(days)),
        "predictions": proposed.summary(),
        **_comparison(mapping, references, rejected, baseline),
        "travel": {
            "predictions": proposed.travel_summary(),
            "references": baseline.travel_summary(),
        },
    }
    for name, audit in selections.items():
        coverage = {
            "catalogue": audit.travel_coverage(catalogue),
            "outside": audit.travel_coverage(audit.aliases - catalogue),
        }
        if prepared is not None:
            coverage["with_expanded_reference"] = audit.travel_coverage(
                catalogue & expanded.keys()
            )
            coverage["without_expanded_reference"] = audit.travel_coverage(
                catalogue - expanded.keys()
            )
        summary[name] = {
            **audit.summary(),
            "travel": audit.travel_summary(),
            "travel_coverage": coverage,
            "reference_comparison": _score(audit.mapping, references, baseline),
        }
        if prepared is not None:
            summary[name]["including_broadcasts"] = {
                **_score(audit.mapping, expanded, broader),
                "conflicting_reports": _alternative_summary(
                    audit.mapping, alternatives
                ),
            }
    if prepared is not None:
        summary["including_broadcasts"] = {
            **_comparison(mapping, expanded, len(rejected_groups), broader),
            "travel": broader.travel_summary(),
            "conflicting_reports": _alternative_summary(mapping, alternatives),
        }
    output.parent.mkdir(exist_ok=True, mode=0o700, parents=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-root", required=True, type=Path)
    parser.add_argument("--diagnostics", required=True, type=Path)
    parser.add_argument(
        "--registrations", required=True, type=Path, help="Direct filings"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--as-of", type=date.fromisoformat)
    parser.add_argument("--prepared", type=Path, help="Prepared flight directory")
    parser.add_argument(
        "--overlap-links",
        type=Path,
        help="Check the same run's overlap_links.csv and conservative identities",
    )
    parser.add_argument(
        "--uncontested",
        type=Path,
        help="Check identities and timelines in the same run's uncontested.csv",
    )
    parser.add_argument(
        "--callsigns", type=Path, help="Local daily callsign observations"
    )
    print(json.dumps(run(**vars(parser.parse_args()))))
