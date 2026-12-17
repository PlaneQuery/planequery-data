# Privacy ICAO Address resolution

An assignment maps one observed PIA address to one ordinary aircraft address
over the selected window. Several aliases can belong to the same aircraft.
An accepted assignment is a hypothesis about the aircraft, never an owner or
passenger identification. Conflicting or insufficient evidence is a reason
to leave an address unresolved.

## Results from the local cache

**The solver assigned 368 of 741 PIA addresses (49.7%) without prior
mappings.** It assigned 365 of the 664 catalogue addresses with flights
(55.0%). Those assignments cover 30,760 of 45,156 catalogue flight rows
(68.1%). A frequent flier contributes more to the last percentage. These
figures measure coverage. The accuracy of the full set is unknown.

The denominator is the fixed catalogue in
`resources/pia/all_pias_observed_2024-01-01_2026-08-26.csv`. The local
flight cache covers 1,024 dates from January 1, 2024 through October 23,
2026, with October 14–16, 2025 missing. The study used 67,426,444 flight
rows after filtering and 205,866 ordinary addresses. Local filings extend
through December 10, 2026. Of 118,254 log files, 11 were empty and one
was unreadable. No gaps were filled from S3. With all sources limited to
the catalogue date, 366 addresses were assigned (49.4%).

| Evidence available | Catalogue assignments | Coverage |
|---|---:|---:|
| Flight history with PIA callsigns hidden | 246 | 33.2% |
| Same, with equipment | 272 | 36.7% |
| Flight files including callsigns | 312 | 42.1% |
| Flight files and additional ADS-B callsigns | 326 | 44.0% |
| Previous inputs and equipment | 338 | 45.6% |
| Previous inputs and direct filings | 357 | 48.2% |
| Previous inputs and filings matched on multiple days | 366 | 49.4% |
| All inputs including corroborated sparse filings | 368 | 49.7% |

Of the 368 assignments, 216 came from registrations and 152 from history.
The archived mapping table had no answer for 204 of them. Another 36
addresses appeared in flights outside the catalogue. Including those gives
381 assignments among all 700 addresses with flights (54.4%). A sweep of
the original flight rows found no simultaneous flights under different
addresses assigned to the same aircraft.

The **separate inventory** filled 14 gaps from archived records, bringing
the total to 382 of 741 (51.6%). It also flagged three predictions that
disagree with at least one archived record. It leaves them unchanged.

The **dated registration report** found partial evidence for 12 unresolved
addresses on 159 address-days covering 271 flight rows. These observations
contribute zero whole-address matches to either total above.

| Reason the full history was rejected | Addresses with dated evidence | Address-days | Flight rows |
|---|---:|---:|---:|
| Conflicting registrations | 8 of 9 | 131 | 210 |
| Registration contradicted by simultaneous flights | 4 of 9 | 28 | 61 |

Three addresses had different supported targets on different dates. These
observations do not establish why the registration changed.

### How often did a checkable assignment agree?

| Check | Cases | Assigned | Agreed |
|---|---:|---:|---:|
| All filings withheld, checked against unique direct filings | 81 | 57 | 57 |
| PIA callsigns and filings hidden, checked against unambiguous references | 214 | 120 | 119 |
| Earliest prediction before a later registration, across six cutoffs | 70 | 39 | 38 |
| Masked active aircraft, with equipment | 1,200 | 920 | 917 |
| One to nine flights hidden, with equipment | 1,200 | 622 | 600 |
| Aircraft with only two to nineteen total flights, with equipment | 1,282 | 297 | 269 |

The real reference sets overlap and are selective. The last three checks
simulate address changes on ordinary aircraft. Short histories are harder
and more prone to false matches. In a separate stress test with the correct
target forbidden for each of the 214 unambiguous references, the solver
chose an alternative in 16 cases. A missing ordinary history is a real risk.

Of 373 unresolved addresses, 233 fell below the score cutoff, 61 had no
usable input, 34 had no viable candidate, 21 were ambiguous and 24 failed
conflict or reliability checks. Removing the score and lead thresholds
raised coverage to 527 of 741 (71.1%). In the callsign-hidden check above,
disagreements rose from 1 of 120 assignments to 31 of 175. We kept the
default score of 13 and lead of 4.

For a direct comparison with the original solver at `2c63d53f`, four
one-week windows used the same 360 masked ordinary aircraft and distractors.
The original made 80 correct and 249 incorrect assignments. The history
solver made 160 correct and 12 incorrect assignments, abstaining on the
other 188. These short windows test a different problem from the full
multi-year catalogue.

## Reproduce a local run

Use a fresh output directory for each evaluation. Optional reports belong
to the run that wrote them. The reader selects the
highest available numeric flight version per UTC day. It leaves missing
dates alone. The following commands read local files only and do not invoke
the project's cache population code.

```bash
export POLARS_MAX_THREADS=4
local_data=/mnt/storage2/planequery-data/data
plan_data=/mnt/storage1/planequery-data/data
out=outputs/pia/my-run
umask 077

.venv/bin/python scripts/pia/evaluate_local.py \
    --flight-root "$local_data/flights/source=algorithm-nn/adsb_source=adsblol" \
    --output "$out/flight"
prepared="$out/flight/prepared"
signals="$out/signals"

.venv/bin/python scripts/pia/scan_callsigns.py \
    --canonical-root "$local_data/processed/adsb/parquet_output/source=adsblol/version=6" \
    --prepared "$prepared" --output "$signals"

.venv/bin/python scripts/pia/scan_plans.py \
    --raw-root "$plan_data/raw/sfdps-logs" --output "$signals" \
    --prepared "$prepared" --resume

.venv/bin/python scripts/pia/evaluate_local.py \
    --prepared "$prepared" --callsigns "$signals/callsigns.parquet" \
    --trace-root "$local_data/raw/adsblol/extract" \
    --check-plans "$signals/registrations.parquet" --output "$out/withheld"

.venv/bin/python scripts/pia/evaluate_local.py \
    --prepared "$prepared" --callsigns "$signals/callsigns.parquet" \
    --profiles "$out/withheld/profiles.parquet" \
    --plans "$signals/combined_registrations.parquet" --dated-registrations \
    --output "$out/final"

.venv/bin/python scripts/pia/evaluate_local.py \
    --prepared "$prepared" --hide-callsigns \
    --trace-root "$local_data/raw/adsblol/extract" \
    --check-plans "$signals/registrations.parquet" --output "$out/blind-equipment"

.venv/bin/python scripts/pia/local_inventory.py \
    --prepared "$prepared" --results "$out/final" --output "$out/final"
```

The first command is sufficient for a flight-only analysis. The subsequent
sources are optional. Set the two roots to the relevant local caches. A
single copy of each SFDPS log is sufficient. Scanning the compressed logs
takes hours on a single disk. With `--resume`, unchanged days without read
errors can be reused. The callsign and plan manifests record any unreadable
files. In `plans.json`, `files` and `days` describe the paths found on disk.
`readable_files` excludes zero-byte files and failed reads. `readable_days`
counts dates with at least one readable file. A date can have partial coverage.
An interrupted gzip file contributes no evidence even if its prefix is readable.

If the prepared files and signals from the study are already on disk, a
full solve needs only the following command. It writes to a separate
directory and skips all raw log and trace scans.

```bash
study=outputs/pia/local-study
umask 077
POLARS_MAX_THREADS=2 .venv/bin/python scripts/pia/evaluate_local.py \
    --prepared "$study/flight/prepared" --callsigns "$study/signals/callsigns.parquet" \
    --profiles "$study/signals/profiles.parquet" \
    --plans "$study/signals/combined_registrations.parquet" --dated-registrations \
    --output "$study/replay"
```

The `withheld` run selects equipment samples without seeing the filings.
The `final` run reuses those samples. The separate `blind-equipment` run
reselects them after removing PIA callsigns. This avoids choosing which
profiles to collect using evidence that is supposed to be hidden.

The scanner keeps direct and indirect observations separate.

- `registrations.parquet` requires the PIA address and registration in the
  same aircraft description tag. Use this file for a withheld check.
- Passing `--prepared` also produces `route_registrations.parquet`. The
  scanner groups updates by flight identifier (GUFI) and requires a specific
  callsign, both airports and both **actual** runway times within 15 minutes
  of one observed flight. A different explicit address rules out the match
  unless it is the ordinary allocation of the filed registration. The same
  registration must match on two distinct takeoff days with no competing
  registration. This signal depends on the same flights used in inference.
- `corroborated_registrations.parquet` contains additional matches when
  there are too few complete reports to meet the two-day rule. The callsign
  and both airports must still match. When only one actual runway time is
  available, it must be within two minutes and unique within 15 minutes.
  Invalid or contradictory times disqualify the report. Even a complete
  single-day match requires an ordinary flight history and at least three
  weeks of PIA observations. There must be two or more address changes,
  every transition must agree on the airport, and at least one must occur
  within 90 days. Both histories must have reliable timing, no overlap,
  at least three shared airports and two shared routes. Incomplete reports
  cannot change an existing two-day match.
- `combined_registrations.parquet` combines these sources. Both kinds of
  indirect observations have `via_route=true` and appear as `matched_plan`
  in the solver diagnostics. The date includes the last observation used
  for corroboration. These joins depend on the supplied flights. Use the
  same prepared inputs for the scan and the solver.

Each evaluation writes `accepted.csv`, `diagnostics.csv`, and `metrics.json`.
Only rows with `accepted=true` are predictions. A proposed address in a rejected
row is available for debugging, including the reason for abstention. Filter
by `in_catalogue` to reproduce the fixed denominator. The audit sweeps the
original flight intervals, including duplicates, and fails if two different
addresses assigned to the same aircraft have simultaneous flights.

The saved study has 384 rows in `final/accepted.csv`. This includes 16
addresses outside the catalogue. Use the diagnostics for coverage so that
the denominator also includes every unresolved address.

```python
import polars as pl

all_rows = pl.read_csv(
    "outputs/pia/local-study/final/diagnostics.csv", infer_schema_length=None
)
catalogue = all_rows.filter("in_catalogue")
flown = catalogue.filter(pl.col("flight_count") > 0)
for population in (catalogue, flown):
    claimed = population.filter("accepted").height
    print(f"{claimed}/{population.height} ({claimed / population.height:.1%})")
```

### Registration and timing conflicts on different dates

Use `--dated-registrations` to produce `registration_days.csv` and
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

### Archived records and validation

The optional last command builds a **separate inventory** after scoring.
It keeps each solver decision and fills remaining gaps from the archived
broadcast and ground-control CSVs only when the records are unambiguous,
the solver has no conflicting registration, and the available flight
histories are compatible. A conflict with an existing prediction appears
in `record_conflict`. It skips prior graph solutions. The resulting
`inventory.csv` and `inventory.json` include previously supplied answers
and should never be used to measure the solver's recovery rate.

Use `--hide-callsigns` on the prepared input to measure flight history without
PIA callsigns. The `blind_controls` check combines the non-graph references,
original ground-control records and optional withheld plans, excluding
ambiguous targets and aliases with no flights. It reports agreement and
then reruns inference with the reference pairs forbidden. This estimates
how often another answer would be accepted if the reference were unavailable.
Forbidding a pair leaves that ordinary address available to other aliases.

Use `--as-of YYYY-MM-DD` to limit landings, dated observations
and trace samples to that UTC day. That replay retains the fixed catalogue
and address partition. Undated profile files cannot be used with a cutoff.
Use `--check-plans` to score against registrations after inference. The CLI
prevents using the same source as both evidence and a withheld check.

For a historical replay, apply the cutoff to **both** the scanner and the
evaluator. Later reports can confirm or contradict earlier filings. Filtering
the finished route table by date would lose these earlier states. The scanner
can rebuild the table from daily checkpoints without decompressing the logs
again. The input log paths, sizes, modification times, parser, aliases and
callsign search terms must match the original scan.

```bash
through=2026-08-26
bounded="$out/$through"
.venv/bin/python scripts/pia/scan_plans.py \
    --raw-root "$plan_data/raw/sfdps-logs" --prepared "$prepared" \
    --as-of "$through" --resume --checkpoint-dir "$signals/plan-days" \
    --output "$bounded/signals"
.venv/bin/python scripts/pia/evaluate_local.py \
    --prepared "$prepared" --callsigns "$signals/callsigns.parquet" \
    --trace-root "$local_data/raw/adsblol/extract" --as-of "$through" \
    --plans "$bounded/signals/combined_registrations.parquet" --output "$bounded"
```

## Solver interfaces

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
from pia.solver import IdentitySolver

solver = IdentitySolver(pia_flights, excluded_icaos=catalogue)
for batch in ordinary_flight_batches:
    solver.add_batch(batch)
decisions = solver.resolve()
accepted = decisions.filter("accepted")
```

The history solver nominates time-compatible airport switches within 90 days
and pairs that share a specific callsign or registration. It merges both
timelines to count actual changes of address, repaired discontinuities,
unexplained airport changes, shared routes, and time gaps. An intervening
block can repair one break in the other timeline. Each unmatched end
reduces the number of repairs by one. A block with one matched end out of
two pays half the additional mismatch penalty. A recurring
callsign can support a missing boundary only under additional exclusivity
and route checks. LADD status contributes evidence while other ordinary US
aircraft remain competitors.

Flight numbers can move between aircraft. A history has changing numbers
when at least four distinct specific callsigns have the same two- to
four-letter prefix before a digit and either of these conditions holds.

- There is at least one distinct number with that prefix per two flights.
- The number changes under that prefix on at least half of the transitions
  between consecutive flights.

If both histories show that pattern for the same prefix, a shared number
under it earns no callsign points. A lone change of address with a gap of
24 hours or more cannot establish a match. When comparing two aliases,
an additional matched switch on the combined timeline can corroborate the
change. A combined history keeps the changing prefixes of each contributor.

The `competition_adjustment` column shows how the other plausible histories
affect this score. The solver counts them after all batches arrive. It counts
only supported histories with nonnegative raw scores and reliable timing.
There are two adjustments when the histories share no specific callsign.

- For one shared route, subtract half the natural logarithm of the number
  of plausible histories that share any of the alias's routes. A count of
  zero or one has no effect. Multiple distinct shared routes are stronger
  evidence and keep their full score.
- A single switch with only one shared airport already costs four points.
  If the alias spans at least three weeks, remove the additional penalty
  for fewer than ten ordinary flights. Give up to `log(10)` extra points
  when few alternatives remain. With at least ten ordinary histories in
  the input, one plausible history receives the full bonus and ten or more
  receive none. For a smaller input the bonus is capped at the logarithm of
  the number of ordinary histories examined. Brief aliases retain the
  ordinary length penalty and receive no scarcity bonus.

A unique, usable US registration can identify an allocation even when the
ordinary aircraft never appears in the flight cache. The resolver excludes
known aliases and example registrations, checks observed intervals, and
withholds contradictory evidence. Multiple broadcast registrations need a
separate strong history result, at least two matching address changes and
at least three shared airports. Every usable filed registration must agree
with the chosen target. A registration may be stale or mistyped. It does
not prove who operated the aircraft.

A second alias can change directly to or from a strongly supported first
alias. The solver needs an observed ordinary history and evidence connecting
it to the first alias. At the default settings it accepts either of these
sources.

- A direct filing suffices. A broadcast registration needs at least two
  matching changes of address, two shared routes, a score of 17 and a lead
  of 4. A route-based filing alone cannot support a second alias.
- When no registered history is available for that aircraft, an independent
  match needs a raw score of at least 17, an adjusted score of 21, a lead of
  8, a matching change of address, three shared airports and a shared route.
  A negative equipment adjustment rules it out.

The second alias must share two routes with the first and have a matching
transition within 90 days, with no intervening ordinary flight. Every
boundary must match both in the pairwise comparison and on the combined
timeline. The weaker score plus any equipment adjustment must reach 17
for a registration or 21 for an independent history match. A negative
adjustment blocks the link. An independent history match cannot displace
an accepted ordinary match scoring at least 17. Proposals compete with the
ordinary candidates. Every alias that contributed to a combined history
must retain the same identity and have no supporting alias of its own.
If a contributor is displaced, the solver rebuilds the timeline without
it and recomputes the scores and margins, including those of runners-up.

The `supporting_alias` column identifies these matches. To measure their
contribution, disable either or both sources with
`Policy(use_registered_histories=False, use_history_anchors=False)`.
The `registered_history_changes` and `history_anchor_changes` metrics each
disable one source and count added, removed and changed answers.

Daily files occasionally contain overlapping portions of the same observation
across midnight. The history calculation preserves the union of those
intervals for a given address. It requires matching categories and either
a day-long record or compatible positions and the same nonempty callsign.
This operation never combines different addresses.
Day-long cache extensions can also create spurious sequences of airport
changes. When at least three records and a strict majority of a history
last 20 hours or more while their endpoints are less than 250 km apart,
that history cannot establish a match. Its score still counts against
competing candidates. Removing it altogether could make the next candidate
look conclusive. The intervals still count in checks against registrations.

History decisions require a score of at least 13 and a lead of at least 4
over the runner-up or abstention. `Policy` exposes both cutoffs and the
equipment weight. Scores measure evidence and have no probability calibration.
Local readsb profiles summarize up to six trace days for each plausible address.
The default half weight limits the bonus for matching equipment to 2.5
points. Missing profiles contribute zero.

If two simultaneous aliases compete for the same aircraft, the solver
optimizes all affected choices together. A compatible trusted assignment
or direct registration takes priority. Each contested history contributes
its score above the abstention value (9 with the default cutoffs). For
each winning pair, the solver forbids that pair and optimizes again. Its
margin is the loss in total score. A tie is insufficient for acceptance.
The `joint` column marks decisions affected by competition. Use
`Policy(joint=False)` to compare independent rankings with the same
final overlap check. For a registration decision, a recorded score describes
the available history evidence. A direct registration can also be accepted
when there is no history score.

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

### Validation

```bash
OUTPUT_DIR="$out/test-env" .venv/bin/python -m pytest -q tests/pia --ignore=tests/pia/test_pia.py \
    tests/aircraft tests/data_engineering/flights/test_flight_type.py \
    tests/flights/test_grouped_adsb_match.py

.venv/bin/python scripts/pia/masked_benchmark.py --prepared "$prepared" \
    --save-selection "$out/development.parquet"
.venv/bin/python scripts/pia/masked_benchmark.py --prepared "$prepared" \
    --exclude "$out/development.parquet" --seed 67351 --count 1600 \
    --save-selection "$out/holdout.parquet"
.venv/bin/python scripts/pia/validate_rotations.py --prepared "$prepared" \
    --selection "$out/holdout.parquet"
.venv/bin/python scripts/pia/validate_rotations.py --prepared "$prepared" \
    --selection "$out/holdout.parquet" --hide-filing
```

The offline tests include exhaustive enumeration of small graph optima.
The older `test_pia.py` integration harness uses the project's cache loaders
and may request missing data. The local evaluator is the reproducible
offline path for the real dataset.

The local study includes the exclusion lists used to keep the two final
1,200-aircraft checks separate from development and each other. To replay
those exact checks on the same cache, use the following commands. The
trace samples are selected separately for each mask.

```bash
study=outputs/pia/local-study
traces=/mnt/storage2/planequery-data/data/raw/adsblol/extract
export POLARS_MAX_THREADS=2
umask 077

.venv/bin/python scripts/pia/masked_benchmark.py \
    --prepared "$study/flight/prepared" --trace-root "$traces" \
    --count 1200 --seed 819703 --exclude "$study/mask_before_validation.parquet"

.venv/bin/python scripts/pia/masked_benchmark.py \
    --prepared "$study/flight/prepared" --trace-root "$traces" --sparse \
    --count 1200 --seed 227119 --exclude "$study/mask_before_validation_sparse.parquet"
```

The masked benchmark selects ordinary histories with 20 to 1,400 flights
over at least 120 days. It hides a prefix, suffix, interior block, rotating
blocks, or a block with randomly missing flights. It removes identity fields
and all original copies of masked flights while retaining the other aircraft
as alternatives. The second solve forbids each correct pair. Every remaining
assignment in that run is a false match. Use `--non-ladd` for a different
population. With `--trace-root`, the benchmark excludes UTC dates touched
by both identities before sampling equipment. That exclusion also applies
to overnight flights.

Two options measure the effect of limited data.

- `--sparse` hides one to nine flights from the same active population.
  The size groups describe the **hidden** flights.
- `--low-activity` selects histories with two to nineteen **total** flights
  and no minimum timespan. It splits each history once at a random boundary
  and masks either the prefix or the suffix. Each side retains at least
  one observation.

The rotation test divides each eligible schedule into thirds. One end keeps
the ordinary address, the middle gets a synthetic filing, and the other end
is completely masked. It uses only registrations actually broadcast in
the ordinary block and strips identifying fields from both aliases. The
reported outcome pertains only to the completely masked end. The test
repeats the comparison after forbidding the true target of each masked
alias so that an incorrect backup assignment is visible. With
`--hide-filing`, the same schedules have both aliases fully masked.
This isolates the value of independent history matches. The script
also reports results for the middle aliases separately.
