# Privacy ICAO Address resolution

The resolver matches a Privacy ICAO Address (PIA) to the ordinary address
of an aircraft over an observation window. An aircraft can use several
aliases. The match says nothing about who was on board.

## Results from the local cache

The full retrospective run assigned **530 of 741 catalogue addresses
(71.52%)** without seeding the solver with earlier answers. The previous
version assigned 368 (49.66%) on the same flight window. The gain was
162 addresses, or 21.86 percentage points. The two versions agreed on
359 addresses and assigned different aircraft to two others. The full
run withheld seven earlier answers and resolved 169 more addresses.

For uses where a wrong match is expensive, start with `conservative.csv`.
It keeps 520 catalogue assignments (70.18%) covering 329 distinct ordinary
addresses. Each of those assignments spans the observed flight history. Both
output files also contain addresses outside the catalogue. Filter on
`in_catalogue` to reproduce the counts below.

| Population | Previous solver | Full run | Conservative selection |
|---|---:|---:|---:|
| 741 catalogue addresses | 368 (49.66%) | 530 (71.52%) | 520 (70.18%) |
| 664 catalogue addresses with flights | 365 (54.97%) | 528 (79.52%) | 520 (78.31%) |
| 45,156 flights under catalogue addresses | 30,760 (68.12%) | 38,046 (84.25%) | 37,433 (82.90%) |

Of the addresses with flights, the full run assigned 33/49 with one
flight, 125/172 with two to nine flights and 370/443 with ten or more.
The 530 assignments point to 337 distinct ordinary addresses. Just 54 of
those addresses account for 247 of the assignments. An error on one
aircraft can therefore affect many PIA addresses.

The denominator is fixed by
`resources/pia/all_pias_observed_2024-01-01_2026-08-26.csv`.
The flight cache has 67,426,444 rows after filtering, with 205,866 ordinary
addresses over 1,024 UTC departure dates from January 1, 2024 through October 23, 2026.
October 14–16, 2025 are missing. The run uses local flight plan updates
through December 10, 2026. An additional 36 PIA addresses appear in flights.
They participate in inference and conflict checks. Twenty received an
assignment outside the table.

### What limits coverage

Of 77 addresses without any recorded flight, two were assigned from other
observations. Of the 211 unresolved addresses, **61 have no usable input**.
Even a perfect match for every address with some usable input could reach
only 680/741 (91.77%) with these sources. Additional months help when the
aircraft appears again under an ordinary address, files an identifiable
plan or makes an observable change. Some radio artifacts, reused addresses
and conflicting histories cannot support one reliable answer.

### What counts as a match

* `accepted.csv` contains the full set of accepted assignments. Three
  catalogue rows have `scope_start` and `scope_end`. Each covers all
  observed flights in that interval. There is conflicting evidence
  outside it. Never extend a dated assignment to another period.
  Keeping only unscoped assignments gives **527/741 (71.12%)**.
* `conservative.csv` excludes the dated rows. It also drops a registration
  established only by a callsign on fewer than two days unless the original
  ordinary timeline and the PIA flights show a matching airport change.
  The filter removes assignments dependent on a withheld supporting alias.
  It never promotes a runner-up.
* `diagnostics.csv` records every catalogue address, including
  abstentions, competing evidence and conservative exclusions. Rejected
  rows may still show a candidate. Check `accepted` before using it.
* `overlap_links.csv` contains nine additional single-target links. Raw
  observations support a change in transmission, but the extracted flights
  overlap. `registration_changes.csv` separately links four more aliases to
  aircraft that changed registration. Including both files gives evidence
  about 543 aliases (73.28%). All 13 stay outside the assignment count.
* `registration_days.csv`, `handoff_days.csv` and
  `unresolved_observations.csv` record dated evidence. The last file
  includes unverified claims and conflicts. Never use a day as a label
  for an entire history.
* `metrics.json` records denominators, comparison results, model hashes
  and policy settings. The interval audit compares original flight rows,
  including fragments merged during inference. In the full local run
  none of the 550 accepted assignments, including those outside the
  catalogue, resulted in overlapping flights under different addresses.
  This check covered 109,218 flight rows.
* With sensitivity checks enabled, `change_audit` examines adjacent
  flights under different addresses in the combined history. Of 2,247
  such changes, 171 were between two aliases and 2,064 involved the
  same airport. All changes had positions, and none exceeded the speed
  limit described below. This does not rule out a wrong match.
* `first_choices_blocked` repeats the search with every preferred pair
  forbidden at once. In this separate run the solver abstained on 547
  addresses and chose three substitutes. The change in the set of
  available supporting aliases can affect other decisions.

### How to interpret accuracy

Precision is the share of accepted assignments that are correct. Coverage
is the share of the catalogue receiving an assignment. Achieving 99%
precision on 530 assignments would allow at most five errors. There is no
representative answer key for the entire catalogue. The tests below
measure different risks and reuse some of the same aircraft.

| Evidence used for comparison | Eligible | Assigned | Agreed |
|---|---:|---:|---:|
| Full run against historical non-graph labels and direct filings | 214 | 194 | 192 |
| Full run with broadcast registrations added to the comparison | 234 | 215 | 212 |
| Conservative selection against the expanded comparison | 234 | 210 | 207 |
| Registrations hidden for a fifth of addresses at a time | 234 | 135 | 134 |
| Filings and registration callsigns hidden, service callsigns retained | 234 | 135 | 134 |
| Direct filings, with all filings withheld | 81 | 57 | 57 |
| Historical labels and direct filings, with all PIA callsigns and filings withheld | 214 | 116 | 116 |
| Same blind run, also checking hidden registration broadcasts | 234 | 126 | 125 |

Some historical labels and filings are related to evidence used by the
full run. Its agreement is descriptive. The expanded comparison has
another 12 conflicts or invalid references, eight of them assigned.
The remaining 307 full assignments have no direct comparison. The
references cover 190 of 233 `registration` assignments, 17 of 149
`history` assignments and only one of 50 `sequence` assignments.
The blind run with the expanded comparison set agreed on 99.21% of the tested assignments. Its one-sided
95% lower limit is 96.29% under independent binomial sampling. The script
counts disagreements even where the original reference conflicts with
raw positions. Several aliases can identify the same aircraft and fail
together. Repeated observations of a registration can repeat an error.

Read the [validation guide](../../scripts/pia/validation.md) for controls
with known answers, removal of true counterparts, selection criteria and
historical cutoffs. No individual check establishes precision across the
whole catalogue.

## Run locally

Run from the repository root. Keep generated reports private. These scripts
only read local source data and leave gaps unfilled. The settings below
match this machine. For a fresh study, choose a new `out` directory and run
the preparation steps first.

```bash
umask 077
export POLARS_MAX_THREADS=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
local_data=/mnt/storage2/planequery-data/data
plan_data=/mnt/storage1/planequery-data/data
out=outputs/pia/extended-study
prepared="$out/flight/prepared"
signals="$out/tracked-signals"
measurements="$out/measurements"
canonical="$local_data/processed/adsb/parquet_output/source=adsblol/version=6"
traces="$local_data/raw/adsblol/extract"
register="$local_data/raw/openairframes/openairframes_faa_2023-08-16_2026-09-29.csv"
```

### Replay an existing study

```bash
solve_pia_study() {
    .venv/bin/python scripts/pia/evaluate_local.py \
        --study "$out" \
        --aircraft-register "$register" --trace-root "$traces" \
        --profile-cache "$out/daily_profiles.parquet" "$@"
}
solve_pia_study --output "$out/replay"
```

`--study` selects the prepared flights, tracked signals, two altitude
tables, handoff checks on the supplied trace root and the bundled
`models/pia/history.txt` and `history.signatures.txt`. The profile cache
holds individual daily equipment samples for an unchanged trace tree.
Use a new cache if the underlying traces change. Write it from one process at a time. `--skip-sensitivity` omits
the policy sweeps, the check with preferred pairs blocked and the
combined travel report. It retains the interval audit and the comparisons
against reference labels.

```python
import polars as pl

data = pl.read_csv(
    "outputs/pia/extended-study/final/diagnostics.csv", infer_schema_length=None
).filter("in_catalogue")
flown = data.filter(pl.col("flight_count") > 0)
for group in (data, flown):
    print(group["accepted"].sum(), group.height, group["accepted"].mean())
```

### Which inputs matter

The model can rank candidates from the flights alone, but it also
screens out some tentative matches. Without daily measurements it made
fewer assignments than the flight heuristic. The following runs all use
the same 741 catalogue addresses and carry no prior mappings.

| Inputs available to the resolver | Assigned | Agree with the full run |
|---|---:|---:|
| Flight rows, including their callsigns | 346 | 343 |
| Flight rows and the history model alone | 299 | 299 |
| Prepared study, without profiles, raw traces or register | 413 | 413 |
| Prepared study with saved profiles, without raw traces or register | 518 | 518 |
| Prepared study with saved profiles and register, without raw traces | 524 | 524 |
| All local inputs | 530 | 530 |

Agreement with the full run measures stability. It provides no independent
evidence of correctness. The flight-only run agreed with 54/54 assigned
addresses in the 81 direct filing references. Two other flight-only
assignments became abstentions with the additional inputs, and one
changed target after a change in registration.

```bash
.venv/bin/python scripts/pia/evaluate_local.py \
    --prepared "$prepared" --check-plans "$signals/registrations.parquet" \
    --skip-sensitivity --output "$out/ablation/flights"
.venv/bin/python scripts/pia/evaluate_local.py \
    --prepared "$prepared" --check-plans "$signals/registrations.parquet" \
    --history-model models/pia/history.txt \
    --skip-sensitivity --output "$out/ablation/history"
```

### Replay without the raw archives

If the original prepared inputs and profiles are still available, an
offline replay can omit access to the raw traces and the register.

```bash
.venv/bin/python scripts/pia/evaluate_local.py \
    --study "$out" --profiles "$out/final/profiles.parquet" \
    --skip-sensitivity --output "$out/ablation/portable-profiles"
```

For the `with-register` comparison, add `--aircraft-register "$register"`
and change the output directory to `"$out/ablation/with-register"`.
Omit `--profiles` to replay without the equipment samples. The saved
profiles are specific to the aircraft and time
window selected in the full run. Use the raw traces when changing the
date range or reconstructing the profiles. These replays cannot rule out
simultaneous broadcasts beyond the extracted flight boundaries.

### Build a new study

```bash
.venv/bin/python scripts/pia/evaluate_local.py \
    --flight-root "$local_data/flights/source=algorithm-nn/adsb_source=adsblol" \
    --skip-sensitivity --output "$out/flight"

.venv/bin/python scripts/pia/scan_callsigns.py \
    --canonical-root "$canonical" --prepared "$prepared" --output "$signals"

.venv/bin/python scripts/pia/scan_signatures.py \
    --prepared "$prepared" --canonical-root "$canonical" \
    --output "$measurements" --resume --lower-altitudes

scan_pia_filings() {
    .venv/bin/python scripts/pia/scan_plans.py \
        --prepared "$prepared" --raw-root "$plan_data/raw/sfdps-logs" \
        --track-traces "$traces" --aircraft-register "$register" --resume "$@"
}
scan_pia_filings --output "$signals"
solve_pia_study --output "$out/final"
```

The first command also gives a flight-only result. It chooses the highest
numeric version available per day and partitions complete histories by
address. The extra scans can take hours. Reuse complete checkpoints only
with unchanged inputs and extraction code. Read the manifests for dates
and failures. In `plans.json`, `files` and `days` count paths on disk.
`readable_files` excludes empty and unreadable files. A readable day
can have partial coverage. An interrupted gzip file contributes no
evidence even if the prefix is readable.

### Sources of registration evidence

* `registrations.parquet` requires an address and registration in the
  same aircraft description. This is the direct filing check.
* `route_registrations.parquet` matches a specific flight ID, both airports
  and both actual runway times within 15 minutes of a unique flight. A
  different explicit address disqualifies an ordinary route match unless
  it is the allocation corresponding to the registration. Repeated flight
  updates count as one flight. Require two distinct departure dates and
  no competing registration.
* `corroborated_registrations.parquet` stores additional matches requiring
  supporting evidence from the history or track. This includes sparse
  filings, verified equipment codes and changes to a filing under one
  unique flight identifier (GUFI). A planned route alone is insufficient.
  Track checks compare time-stamped SFDPS reports with the local ADS-B
  trace. When the reported departure is revised, the two observed
  legs must establish the name change and agree with the track. A stale
  registration from the same airframe needs a dated certificate change
  and compatible flights to support its successor. Conflicts can still
  cause abstention.
* `combined_registrations.parquet` contains direct and corroborated
  observations. Indirect observations have `via_route=true` and appear
  as `matched_plan`. They depend on the flights and the date window.
  `filing_links.parquet` supplies candidate links across addresses for
  a separate history check. Neither source can serve as an independent
  label for that same run.

### Historical cutoffs and independent checks

Use `--as-of` to limit landings, dated observations and profile samples
through a UTC day. The catalogue and address partition stay fixed.
Combined route matches must be regenerated for each cutoff, since a later
report can either corroborate or contradict an earlier one. Share only
the compatible daily checkpoints. The scanner fingerprints files, parser,
aliases and callsign queries. Incomplete days are retried.
These two replays use the full-window weights. For a comparison against
future records, use the earlier fit in the validation guide.

```bash
for through in 2026-08-26 2026-10-24; do
    scan_pia_filings --as-of "$through" --output "$signals/$through" \
        --checkpoint-dir "$signals/plan-days"
    solve_pia_study --as-of "$through" --output "$out/$through" --skip-sensitivity
done

solve_pia_study --check-plans "$signals/registrations.parquet" \
    --skip-sensitivity --output "$out/withheld"
solve_pia_study --hide-callsigns --check-absence --skip-sensitivity \
    --output "$out/blind"

solve_pia_study --service-callsigns-only --check-absence --skip-sensitivity \
    --output "$out/service-only"

.venv/bin/python scripts/pia/audit_positions.py \
    --canonical-root "$canonical" --diagnostics "$out/final/diagnostics.csv" \
    --registrations "$signals/registrations.parquet" \
    --prepared "$prepared" --callsigns "$signals/callsigns.parquet" \
    --output "$out/final/positions.json"

.venv/bin/python scripts/pia/audit_rebroadcasts.py \
    --prepared "$prepared" --canonical-root "$canonical" --output "$out/radio"

.venv/bin/python scripts/pia/audit_scheduled.py \
    --prepared "$prepared" --results "$out/final" --bts-root "$local_data/raw/bts" \
    --airports "$local_data/raw/ourairports/repository/airports.csv" \
    --output "$out/airline"

.venv/bin/python scripts/pia/local_inventory.py \
    --prepared "$prepared" --results "$out/final" --output "$out/final"
```

`--check-plans` keeps all filing evidence out of the solve. The blind run
also removes the PIA callsigns before selecting any profile candidates. It
can use ordinary callsigns and the timing, positions and equipment of PIA
flights. It compares the results with archived non-graph records and direct
filings only after inference. Conflicting labels and aliases without
flights are ineligible. `withheld_callsigns` reports a separate comparison
with registrations hidden in flights and broadcasts.

With `--service-callsigns-only`, the third run keeps service flight IDs.
It withholds registrations, removes filing inputs and disables raw handoff
checks that can expose the registration.

`blind_controls` repeats inference with each reference pair forbidden.
The aircraft remains an alternative for other aliases. `--check-absence`
also removes the complete ordinary histories of all reference targets,
repeats the search and selects profiles again. Any substitute for one of
the missing targets counts as an error.

`audit_positions.py` checks both the assignments and the reference table
for observations over 50 km apart within 30 seconds, including comparisons
between aliases. It also checks consecutive cross-address positions within
24 hours, allowing 1,500 km/h and a 50 km error allowance. Missing
comparisons and silence provide no confirmation. `audit_rebroadcasts.py`
flags likely radio artifacts separately. `audit_scheduled.py` uses
local BTS reports to check airline movements. These audits leave
predictions unchanged.

The optional inventory uses archived broadcast and ground-control records
only after scoring. It skips prior graph solutions, conflicting registrations
and incompatible flight histories. A disagreement with an existing answer
is flagged in `record_conflict`. Keep `inventory.csv` and `inventory.json`
separate from the solver score.

### Registration and timing conflicts on different dates

Supply `--aircraft-register` or use `--dated-registrations` to produce `registration_days.csv` and
`registration_days.json` alongside the main results. The `conflict` field
records why the whole-address result was withheld. The report considers
only conflicting registrations and registrations rejected for overlapping
flights. Read the CSV by **both** `pia_icao` and `day`. The day is in UTC.
Never carry an observation to another date or use it as a whole-history
mapping.

- Every competing registration must appear in a dated broadcast or a
  filing with both the address and registration in one aircraft tag.
  A route match has a confirmation date that may differ from the flight
  date, so it cannot supply day-level evidence.
- A date needs exactly one directly observed target and at least one flight.
  The same target must qualify on at least two flight days without any
  intervening contradictory observation. `support_days` counts distinct
  qualifying dates, even if a log repeats the same message many times.
  A new target or multiple targets on a single day break the sequence.
- Days touched by overnight records are skipped. Flight times and aircraft
  categories must be compatible with the ordinary aircraft, its accepted
  aliases and other date-specific claims. Gaps never receive a prediction.
- When a single registration failed the timing check, the entire span
  from the first supporting day through the last must be free of flights
  under the ordinary address or any accepted alias of that aircraft. Even
  a flight earlier on the same UTC day breaks the sequence. A direct
  claim on that registration from another unresolved registration or timing
  conflict also breaks it, even if that claim lacks a second supporting day.

The report associates a registration with a day. A filing can be logged
on a different day from its departure. Agreement on a day cannot verify
each individual flight. Repeated observations may also repeat an error.

## Solver interfaces

### Resolve a prepared study from Python

`pia.study.load_study` reads the prepared observations and fitted models.
It has no dependency on earlier predictions or evaluation labels. Use the
same register and trace directory as the CLI to include all local sources.
Loading once allows multiple solves with different policies.

```python
from pathlib import Path

import polars as pl

from pia.local import CATALOGUE
from pia.solver import Policy
from pia.study import load_study

root = Path("outputs/pia/extended-study")
raw = Path("/mnt/storage2/planequery-data/data/raw")
solver, profiles = load_study(
    root,
    trace_root=raw / "adsblol/extract",
    profile_cache=root / "daily_profiles.parquet",
    aircraft_register=raw / "openairframes/openairframes_faa_2023-08-16_2026-09-29.csv",
)
decisions = solver.resolve(Policy(conservative=True), profiles=profiles)
catalogue = pl.read_csv(CATALOGUE)["icao"]
chosen = decisions.filter("accepted", pl.col("pia_icao").is_in(catalogue.implode()))
print(len(chosen), len(catalogue))
```

The solver returns one decision for each observed address. The evaluator
also inserts rows for catalogue addresses with no observations. Passing
`as_of` selects the dated inputs described above. With `since` it uses direct
filings only. Supply `history_model` to use earlier weights. Neither argument
changes the training cutoff of an existing model.

### Supply flight histories directly

The example below uses flights alone. The library also accepts the model,
observations and profiles explicitly.

- `pia.resolver.resolve_pia_mappings(flights)` returns the mapping keyed by the
  original Flight objects, all decisions, and statistics for accepted aliases.
  It leaves the input list unchanged. The caller can supply trusted
  `known_pia_mappings`, optional observations, equipment profiles or a policy.
- `pia.main.run_pia_algorithm(frame)` accepts an in-memory Polars flight frame.
  `pia.main.main(start_date, end_date, flight_root=...)` reads local caches in
  the half-open interval starting on `start_date` and ending before `end_date`.
  Pass the same flight root as the CLI or set `OUTPUT_DIR` to the parent
  directory of `data`.
- `pia.solver.IdentitySolver` supports larger inputs. Supply all PIA flights
  up front, then add complete ordinary histories in batches. A split history
  could hide an overlap, so resubmitting an address raises an error. Use
  `excluded_icaos` for known aliases even when they have no flights. Additional
  observations use `pia_icao` with `callsign` or `registration`. A `day` column
  allows dated callsign comparisons.

```python
from pia.solver import IdentitySolver, Policy

solver = IdentitySolver(pia_flights, excluded_icaos=catalogue)
for batch in ordinary_flight_batches:
    solver.add_batch(batch)
decisions = solver.resolve()
accepted = decisions.filter("accepted")
strict = solver.resolve(Policy(conservative=True)).filter("accepted")
```

Pass the same keyword `policy=Policy(conservative=True)` to
`resolve_pia_mappings` to filter the returned mapping too. Both modes
preserve the diagnostic columns. To examine both decisions after a
single solve, use `solver.conservative_selection(decisions)`. This adds
`conservative` and `conservative_exclusion` without replacing `accepted`.

### How the history solver decides

1. Nominate time-compatible airport changes within 90 days, repeated
   routes and shared specific flight IDs. Keep all ordinary aircraft in
   the search, including those without a LADD flag. The history model
   can also consider a pair sharing at least three routes without a
   qualifying airport change.
2. Merge the two chronologies. Check for overlapping flights, changes of
   identity that would require implausible travel, emitter category
   conflicts and unusually long flight records. The solver can combine
   compatible fragments of one address. Every original interval remains
   in the independent audit. At each change of address, allow 10 km of
   position error plus travel at up to 1,500 km/h. When each address has
   at least two usable legs over 150 km, use 2.5 times the largest
   straight-line average speed on either side, with a floor of 500 km/h
   and a ceiling of 1,500 km/h. An implausible jump can veto a history
   match even if both airport estimates name the same place.
3. Score matching changes, repairs to broken trips, gaps, route diversity
   and equipment. A single route is less persuasive when many alternatives
   also use it. The `competition_adjustment` column records the discount
   for a busy route or the bonus for scarce alternatives to a long history
   with a single common airport. A flight number regularly reassigned
   inside a fleet can lose all of its callsign weight. If at least three
   ordinary aircraft share a flight number, one distant airport contact
   with that number cannot earn the callsign bonus on its own.
4. For ordinary history matches the default `Policy` requires a score of
   13 and a lead of 4 over the next candidate or abstention. Local readsb
   profiles summarize up to six available trace days. A positive equipment
   adjustment is worth at most 2.5 points at the default weight. Missing
   profiles contribute zero. A single shared field and one change of
   address without a shared callsign need a clear lead in the model
   review, even after a quick turn.
   Without a model, an isolated history has a separate check. If there
   are fewer than three shared routes and no equipment support, repeated
   switches with a missed connection must repair more gaps than they add.
   If all contacts are at a base and no gap is repaired, require triple
   the usual margin. With at most two flights on either side, also require
   a score one margin above the usual threshold. A rapid connection
   supported by scarce alternatives can still qualify. Registrations,
   shared flight IDs and matches supported by a second alias follow
   their own rules.
5. If two simultaneous aliases compete for the same aircraft, optimize
   the contested histories together. Their scores are measured relative
   to abstention (9 with the default cutoffs). For each winner, forbid
   its pairing and optimize again. The loss in total score is the joint
   margin. A tie is insufficient. `Policy(joint=False)` retains separate
   rankings with the final overlap check. Four or more changes with no
   misses at a competing aircraft, the same base and three shared routes
   can block a single distant contact. The solver also screens those
   competitors before fitting a group schedule.
6. Check extra evidence in stages. A trusted assignment takes precedence,
   followed by a supported registration. A supporting alias that loses
   a competition cannot establish the next match. Inspect `reason`,
   `supporting_alias` and `joint` in the diagnostics. The joint flag can
   also mark a group of assignments that depend on one another.

A direct registration can identify an ordinary allocation without a
flight under that address. If the address does appear, a conflicting
flight interval blocks the registration. A reported registration can be
mistyped, stale, reassigned to another aircraft, or the number allocated
to the PIA address itself. The solver checks for competing explanations
and can leave the result unresolved. A score on a registration row
describes the available history evidence. Some registrations have none.

### Evidence from several addresses

An ordinary aircraft can change addresses repeatedly. The resolver uses
several checks to avoid making one weak assignment the basis for another.

* **Shared flight IDs.** Repeated service calls, exclusive use, visits to
  the same outstation, matched changes and equipment can connect successive
  aliases. A shared route or a single recurring number is weak evidence at
  a busy base. `corroboration.py` collects proposals before applying them.
  Conflicting proposals cause abstention. Dependent groups must survive
  the overlap check together.
* **Sequences.** `sequences.py` and `sequence_fit.py` reconstruct a
  chronology when numerous short aliases fill gaps in the same schedule.
  A mixed-integer optimization prices a change only between adjacent
  flights. It checks the loss when a winning assignment is forbidden.
  Acceptance requires repeated contacts with a supported ordinary history
  and evidence away from frequent airports. `excursions.py` can then
  check short missing trips against the settled sequence.
* **Fleets.** Aircraft sharing an operator may use the same routes and
  equipment. `fleet.py` checks whether the competing schedules can coexist.
  `altimetry.py` compares dated offsets of geometric and barometric
  altitude relative to nearby aircraft. It can reject persistent differences
  and disambiguate some otherwise similar pairs. Weather, maintenance
  and sensor changes limit how far this evidence can be extrapolated.
* **Physical transitions.** `handoffs.py` verifies short changes in flight
  against position, elapsed time, track, speed, altitude and transponder
  settings. Shared parking requires corroboration. `overlaps.py` also
  checks intersecting extracted flights. These links are reported outside
  the ordinary assignment list.
* **Simultaneous transmissions.** Aircraft can keep reporting a position
  while taxiing after the extractor has ended a flight. On UTC days with
  flight endpoints under both addresses, `track_conflicts.py` checks direct
  ADS-B tracks. It compares positions at most two seconds apart and requires
  separation above 5 km three times at least 15 seconds apart. This check
  includes pairs of aliases assigned to one ordinary address. An assignment
  rejected this way receives `conflicting_tracks`. An explicit dependent
  assignment receives `conflicting_support`. The check leaves trusted inputs
  intact and never promotes another candidate. It needs `handoff_traces`,
  which the local study sets from `--trace-root` for the full run.
* **Registration history.** `airframes.py` uses dated aircraft fields in
  the local register. A certificate event needs supporting chronology,
  actual flights and equipment checks in `renewals.py`. A change in
  registration on one airframe is a different problem from choosing
  one ordinary address. `transfers.py` reports those links separately.

### History and equipment models

The optional LightGBM models are trained by concealing portions of ordinary
flight histories. The fitting inputs contain measurements of histories,
switches, competitors, routes and equipment. No aircraft identifier or
prior mapping is a model feature. `history_model.py` adds candidate pairs
with at least three shared routes to the search. `signature_model.py`
compares daily summaries of navigation reporting, speed, altitude and
climb performance. Both models score candidates before acceptance rules
are applied. Missing days are common.

A model can screen an isolated history match or support an additional
match. Registrations, the history heuristic, the model and sequence
optimization have different evidence requirements. Interpret `score` and
`margin` with `reason`. None is a calibrated confidence percentage.

### Exact candidate graphs

`build_candidates` and `solve_links` are available for bounded flight graphs.
The CP-SAT model enforces chronological paths, single predecessors and
successors, and one ordinary identity for every flight of a resolved alias.
It prunes impossible assignments using reachability between consecutive
observations. It maximizes the number of resolved PIA flights, then link
count, then total link score. An unanchored PIA path has no inferred identity.

`resolve_links_with_margin(..., use_margin_solve=True)` instead optimizes
raw link score, forbids each inferred identity in turn, and measures the loss
after reoptimization. Its mapping omits identities below the margin threshold
(default 1,000 link-score units). The returned links still describe the best
graph before filtering. Known assignments are fixed and have no inferred
margin. Graph margins and history scores use different scales.
