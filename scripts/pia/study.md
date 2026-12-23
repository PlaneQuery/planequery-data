# Preparing and checking a local PIA study

Start with the paths and Bash function in [Run locally](../../src/pia/pia.md#run-locally).
The examples use local files only. Choose an empty directory for a new
study. Keep the original prepared data and earlier validation samples
when reproducing the [local results](../../src/pia/pia.md#results-from-the-local-cache).

The original extended run remains in `final`. Use `current` for
the revised lookup list. The dated, masked and reduced-input
replays for that list are under `current/replay/results`. For a
fresh study on the same layout, follow the commands below. The
longer historical controls use their own frozen `final` and
control files.

## Build a new study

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

.venv/bin/python scripts/pia/scan_types.py \
    --prepared "$prepared" --logs "$plan_data/raw/sfdps-logs" \
    --plan-days "$signals/plan-days" --output "$signals/aircraft_types.parquet"

solve_pia_study --output "$out/current"
```

The first command also gives a flight-only result. It chooses the highest
numeric version available per day and partitions complete histories by
address. The extra scans can take hours. Reuse complete checkpoints only
with unchanged inputs and extraction code. Read the manifests for dates
and failures. In `plans.json`, `files` and `days` count paths on disk.
`readable_files` excludes empty and unreadable files. A readable day
can have partial coverage. An interrupted gzip file contributes no
evidence even if the prefix is readable.

## Sources of registration evidence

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
* `aircraft_types.parquet` records aircraft types for a separate check.
  A short trip returning to its starting airport must use the aircraft's
  own registration and carry a LADD flag on every leg. It must be within
  21 days and 5 km of a history with at least 60 flights over 180 days
  under one service ID. Require a common base, compatible speeds, a
  unique pairing, one registered serial number and the same designator
  on every ordinary flight and in filings on at least three departure
  dates spanning 60 days. At least two dates must have both runway
  times, with a precise match on one. The pair must already be the top
  history proposal. The rule cannot displace an accepted match.

  `scan_types.py` compares original flight rows with the local XML logs.
  It can reuse the plan index to narrow the dates requiring a scan.
  Missing or stale checkpoints cause a full scan of relevant dates.
  `--study` loads this optional file with `--aircraft-register` in a
  full-window run. Time-limited replays and tests withholding plans
  exclude it.

## Which inputs matter

Each row uses the same 741 catalogue addresses, with no prior mappings.
The first pair of columns describes `accepted.csv` before extra checks.
The second pair describes `uncontested.csv`, the recommended lookup
list. “Same” counts matches with the same target as in the corresponding
file from the run with all local inputs. This measures stability.
Agreement between runs does not establish accuracy.

| Inputs | Accepted | Same | Lookups | Same |
|---|---:|---:|---:|---:|
| Flight rows, including their callsigns | 345 | 342 | 336 | 329 |
| Flight rows and the history model alone | 297 | 297 | 282 | 279 |
| Prepared study without profiles, traces or register | 414 | 414 | 406 | 405 |
| Prepared study with profiles, without traces or register | 520 | 520 | 507 | 506 |
| Prepared study with profiles and register, without traces | 527 | 527 | 516 | 516 |
| All local inputs | 535 | 535 | 533 | 533 |

The flight-only comparison uses the same flight counts per alias
as the previous solver. The new version accepted 345 of 741 (46.56%)
using just the flight rows, up from 312 (42.11%). It retained 302
with the same ordinary address, added 43 and withheld ten. The
additional matches accounted for 216 flight rows, while the ten
withheld ones accounted for 314. Flight coverage therefore fell
slightly from 28,091 rows to 27,993. All 43 additions appear in the
full study's recommended lookup list. These runs share flights and
can repeat an error.

Applying the stricter lookup criteria to the new flight-only run
leaves 336 addresses (45.34%). The 71.93% result needs the additional
observations. Using the full study's profiles, with the register
and without other trace checks, gives 516 (69.64%). The raw checks
add 17 lookups with no disagreements between these two runs.
The [comparison table](../../outputs/pia/extended-study/current/replay/comparisons.csv)
also reports flight counts. The examples below use separate paths
for new runs. The original reduced-input reports in `ablation1148`
predate the registration period check.

The flight-only run agreed on 54/54 accepted assignments with
a direct filing reference. There were 81 such references. Among
the accepted assignments from flight rows alone, 1 changed target
and 2 were withheld when all inputs were supplied.

```bash
.venv/bin/python scripts/pia/evaluate_local.py \
    --prepared "$prepared" --check-plans "$signals/registrations.parquet" \
    --skip-sensitivity --output "$out/ablation/flights"
.venv/bin/python scripts/pia/evaluate_local.py \
    --prepared "$prepared" --check-plans "$signals/registrations.parquet" \
    --history-model models/pia/history.txt \
    --skip-sensitivity --output "$out/ablation/history"
```

## Replay without the raw archives

If the original prepared inputs and profiles are still available, an
offline replay can omit access to the raw traces and the register.

```bash
.venv/bin/python scripts/pia/evaluate_local.py \
    --study "$out" --profiles "$out/current/profiles.parquet" \
    --skip-sensitivity --output "$out/ablation/portable-profiles"
```

For the `with-register` comparison, add `--aircraft-register "$register"`
and change the output directory to `"$out/ablation/with-register"`.
Omit `--profiles` to replay without the equipment samples. The saved
profiles are specific to the aircraft and time
window selected in the full run. Use the raw traces when changing the
date range or reconstructing the profiles. These replays cannot rule out
simultaneous broadcasts beyond the extracted flight boundaries.

## Historical cutoffs and independent checks

Use `--as-of` to limit landings, dated observations and profile samples
through a UTC day. The catalogue and address partition stay fixed.
Combined route matches must be regenerated for each cutoff, since a later
report can either corroborate or contradict an earlier one. Share only
the compatible daily checkpoints. The scanner fingerprints files, parser,
aliases and callsign queries. Incomplete days are retried.
On an unchanged study with both cutoff-specific plan tables
already available, reuse those tables and run just the solves.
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
    --canonical-root "$canonical" --diagnostics "$out/current/diagnostics.csv" \
    --registrations "$signals/registrations.parquet" \
    --overlap-links "$out/current/overlap_links.csv" \
    --uncontested "$out/current/uncontested.csv" \
    --prepared "$prepared" --callsigns "$signals/callsigns.parquet" \
    --output "$out/current/positions.json"

.venv/bin/python scripts/pia/audit_rebroadcasts.py \
    --prepared "$prepared" --canonical-root "$canonical" --output "$out/radio"

.venv/bin/python scripts/pia/audit_scheduled.py \
    --prepared "$prepared" --results "$out/current" --bts-root "$local_data/raw/bts" \
    --airports "$local_data/raw/ourairports/repository/airports.csv" \
    --output "$out/airline"

.venv/bin/python scripts/pia/local_inventory.py \
    --prepared "$prepared" --results "$out/current" --output "$out/current"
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
comparisons and silence provide no confirmation. With `--overlap-links`
it checks the identity export and all the overlap links separately.
`audit_rebroadcasts.py`
flags likely radio artifacts separately. `audit_scheduled.py` uses
local BTS reports to check airline movements. These audits leave
predictions unchanged.

The optional inventory uses archived broadcast and ground-control records
only after scoring. It skips prior graph solutions, conflicting registrations
and incompatible flight histories. A disagreement with an existing answer
is flagged in `record_conflict`. Keep `inventory.csv` and `inventory.json`
separate from the solver score.

## Repeat the ten comparisons

The [archived replays](../../outputs/pia/extended-study/current/replay/README.md)
include all ten solves and their comparison with the current run.
The wrapper restores the earlier solver and its model weights,
checks their digests before and after inference, then compares
the reports. The later [check of consecutive aliases](../../outputs/pia/extended-study/review/registration-periods/neighbours/implementation/README.md)
reproduces the full evaluation on the same inputs.
Use the [earlier source](../../outputs/pia/extended-study/current/replay/README.md#restore-the-earlier-solver)
for follow-up studies that require the original checksums.

```bash
umask 077
work=$(mktemp -d)
script="$out/current/replay/replay.sh"
SUMMARY_ONLY=1 bash "$script" "$out" "$register" "$traces" "$work/summary"
bash "$script" "$out" "$register" "$traces" "$work/full"
```

The first command recomputes the comparison from the saved reports.
The second reruns inference. Both read previous predictions only
for scoring. Use separate destinations.

## Registration and timing conflicts on different dates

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

## Checking the inputs and the references

These optional reports use the earlier local study at `$out` with
534 catalogue lookups in `final`. They preserve the earlier decision
list, weights and dates. The [current study](../../outputs/pia/extended-study/current/README.md)
has 533 lookups. Neither exercise reads the independent review sample.
Use a new output directory with the [local source paths](../../src/pia/pia.md#run-locally).
The dated runs, supplemental ledger and other comparison inputs
below are present in the local study. Building an evaluation with
`evaluate_local.py` alone does not create them.

| Script | What to check |
|---|---|
| [audit_references.py](audit_references.py) | [Reference sources](../../outputs/pia/extended-study/review/references/README.md) distinguish a broadcast registration from an association based on a shared flight ID. The original historical list agrees on 156 of 158 comparisons. |
| [audit_declarations.py](audit_declarations.py) | [Additional declarations](../../outputs/pia/extended-study/review/surveillance/declarations/README.md) on the earlier 207 unresolved addresses give 24 proposed pairs on 18 aliases. Claims can conflict. No new address was accepted from this check. |
| [audit_supplemental.py](audit_supplemental.py) | Compare predictions made [before the first identifying clue](../../outputs/pia/extended-study/review/surveillance/future/README.md) to later observations. The main test had 65 eligible addresses, 30 predictions and 30 agreements. Accepting a single equipment declaration gave 8 agreements on 10 predictions. |
| [audit_maturity.py](audit_maturity.py) | Compare [coverage by age](../../outputs/pia/extended-study/review/maturity/README.md) using the same 191 addresses at each cutoff. The first observed month produced 35 answers and the twelfth subsequent month 141. |
| [audit_overnight.py](audit_overnight.py) | Inspect [41 flights](../../outputs/pia/extended-study/review/overnight/README.md) affected by a UTC midnight boundary. A proposed registration applies only to the individual flight under review. |
| [audit_performance.py](audit_performance.py) | Flag [unusual speeds and altitudes](../../outputs/pia/extended-study/review/performance/README.md) relative to other transmitters. Different routes and changes of equipment can trigger warnings. |
| [audit_speed_units.py](audit_speed_units.py) | Use [timed positions](speed_units.py) to check speed units in multilateration reports. Recomputing 3,652 daily measurements [left the earlier lookup file unchanged](../../outputs/pia/extended-study/review/turnover/README.md#effect-on-the-measurements-and-the-solver). |

```bash
umask 077
work=$(mktemp -d)
review="$out/review"
surveillance="$review/surveillance"
ledger="$surveillance/ledger/declarations.parquet"

.venv/bin/python scripts/pia/audit_references.py \
  --study "$out" --output "$work/references"
.venv/bin/python scripts/pia/audit_declarations.py \
  --study "$out" --ledger "$ledger" --aircraft-register "$register" \
  --comparisons "$surveillance/comparisons/evidence.parquet" \
  --output "$work/declarations"
.venv/bin/python scripts/pia/audit_supplemental.py \
  --study "$out" --ledger "$ledger" --runs "$out/horizons1148" \
  --prefix temporal1148 --output "$work/future"
.venv/bin/python scripts/pia/audit_maturity.py \
  --study "$out" --runs "$out/horizons1148" \
  --direct-runs "$review/maturity/runs" --output "$work/age"
.venv/bin/python scripts/pia/audit_overnight.py \
  --study "$out" --aircraft-register "$register" --output "$work/overnight"
.venv/bin/python scripts/pia/audit_performance.py \
  --study "$out" --aircraft-register "$register" --output "$work/performance"
.venv/bin/python scripts/pia/audit_speed_units.py \
  --measurements "$out/measurements" --traces "$traces" \
  --since 2026-07-15 --through 2026-10-27 --output "$work/speed"
```

The speed check compares movement to the reported speed on each
segment. A source name or date alone cannot justify a conversion.
Use `--build` with a new output path to also generate revised
signatures. The original files stay intact. The solver's separate
[equipment sampling test](replays.md#which-dates-should-supply-equipment-measurements)
holds those signatures fixed while changing which dates determine
the profile.
