# PIA validation

Use the paths and Bash functions in the [local replay guide](../../src/pia/pia.md#run-locally).
Run from the repository root. Each report contains aggregate counts.

## Validation on ordinary aircraft

A useful test needs both a correct answer and a way to measure false
substitutes. The control scripts never give the solver the pair list, the
registered airframe key or any earlier PIA answer. They compare with the
known addresses only after choosing the predictions. Each experiment uses
the same pool of ordinary distractors as the catalogue run, except for the
addresses explicitly removed by that test.

The local study stores selections in `$out/controls`. They are private
local data. The saved training and calibration sets contain 18,193 and
5,020 ordinary addresses. `development.parquet` contains both. The
cohorts below exclude them. The active and short-history cohorts reuse
the previous study's test sets, which allows comparison across versions.
The other three test sets were reserved for the new evaluation.

### Hidden histories

Choose a selection with one `icao` per row. The benchmark verifies
eligibility, rejects duplicates, removes original copies of the hidden
flights and suppresses identifying fields and LADD on each artificial alias.
Daily measurements are split by the actual dates covered by each address.
Dates touched by flights under both addresses are excluded.

```bash
ctl="$out/controls"
benchmark_pia_histories() {
    local name="$1" seed="$2"
    shift 2
    .venv/bin/python scripts/pia/masked_benchmark.py \
        --prepared "$prepared" --trace-root "$traces" \
        --profile-cache "$out/daily_profiles.parquet" \
        --history-model models/pia/history.txt --signatures "$measurements" \
        --altitudes "$measurements/altitudes.parquet" \
        --lower-altitudes "$measurements/lower_altitudes.parquet" \
        --aircraft-register "$register" --check-absence \
        --missing-percent 10 25 50 \
        --selection "$ctl/$name.parquet" --seed "$seed" \
        --exclude "$ctl/development.parquet" "$@" > "$ctl/$name.json"
}
benchmark_pia_histories test_active 819703
benchmark_pia_histories test_short 227119 --sparse
benchmark_pia_histories test_low 914050 --low-activity
benchmark_pia_histories test_free 105019 --non-ladd
benchmark_pia_histories test_free_low 934199 --low-activity --non-ladd

pool_pia_histories() {
    local name
    local -a reports=()
    for name in "$@"; do
        reports+=(--pool "$ctl/$name.parquet" "$ctl/$name.json")
    done
    .venv/bin/python scripts/pia/masked_benchmark.py \
        --exclude "$ctl/development.parquet" "${reports[@]}"
}
pool_pia_histories test_active test_short test_low test_free test_free_low
pool_pia_histories test_low test_free test_free_low
```

* Active histories have 20 to 1,400 flights over at least 120 days.
  Masks hide an initial block, a final block, an interior block, rotating
  blocks or a block with missing flights. The sparse variant hides one
  to nine flights. Low-activity histories have two to nineteen flights
  **in total** and no minimum duration. A random cut leaves observations
  under both addresses.
* `wrong_if_absent` counts substitutes when the true pair is forbidden.
  `wrong_without_histories` counts substitutes when all correct ordinary
  histories are physically absent. The second run starts before any
  true counterpart enters the solver and samples equipment from scratch.
  For both controls, the denominator is all eligible cases. An abstention
  cannot be counted as a recovered identity.
* `--missing-percent` removes a random subset of entire aircraft histories,
  keeping all synthetic aliases. Each percentage uses a nested subset and
  a fresh solve. The `mixed_absence` section reports counts for all aliases,
  those with a visible counterpart and those without one. These are stress
  tests. The percentage of PIA cases missing a counterpart is unknown.
* An address can consistently broadcast a different registration or change
  registration during the study. `by_registration_evidence` reports these
  cases separately. With the register, the report also counts incorrect
  addresses associated with the same airframe. All still count as errors.
  Pooling checks the selection digests, disjointness and common settings,
  then sums counts before computing the precision and interval.

### Measured recovery and precision

Each of the 5,740 selected aircraft supplied one hidden address with a
known counterpart. All original histories were present in this comparison.
The last column shows errors in a separate run with **all** counterparts
removed. Each row uses the same aircraft for both tests.

| Selection | Aircraft | Assigned | Right | Precision | Substitutes if absent |
|---|---:|---:|---:|---:|---:|
| Active, LADD | 1,200 | 975 | 973 | 99.79% | 13 |
| Short mask, LADD | 1,200 | 371 | 370 | 99.73% | 4 |
| Low activity, LADD | 440 | 68 | 67 | 98.53% | 3 |
| Active, no LADD | 1,700 | 1,188 | 1,185 | 99.75% | 19 |
| Low activity, no LADD | 1,200 | 77 | 74 | 96.10% | 6 |
| Last three groups, reserved | 3,340 | 1,333 | 1,326 | 99.47% | 28 |
| All groups | 5,740 | 2,679 | 2,669 | 99.63% | 45 |

The reserved groups had 39.91% coverage. They deliberately include
1,640 aircraft with very few flights. The one-sided 95% lower confidence
limit on 1,326/1,333 under independent binomial sampling is 99.02%.
The mixture of activity levels and operators matters. This bound applies
only under that sampling model. Two of the seven mistakes involved another
address registered to the same airframe.

| Fraction removed | Reserved, right / assigned | Precision | Wrong on removed cases | All, right / assigned | Precision |
|---|---:|---:|---:|---:|---:|
| 10% | 1,198 / 1,210 | 99.01% | 5 / 334 | 2,411 / 2,427 | 99.34% |
| 25% | 993 / 1,009 | 98.41% | 11 / 835 | 2,013 / 2,036 | 98.87% |
| 50% | 639 / 660 | 96.82% | 17 / 1,670 | 1,316 / 1,347 | 97.70% |

In the real catalogue, only ten conservative assignments have fewer than
20 observed flights across the paired addresses. Six relied on a registration
and four used evidence from other aliases. A false match to a busier aircraft
could still escape this count. None of the synthetic aliases in this table
has a registration signal. The tests measure vulnerability to a false
flight history match and cannot establish the actual PIA error rate.

### Reproducing real flight counts and dates

The catalogue supplies 642 flight histories whose most frequent category
is A1, A2, A3 or A7. The remaining 22 flown addresses are outside this
test. The five earlier test sets supply candidate aircraft after removing
the 21 addresses also present in `study-targets.parquet`. This exclusion
uses predictions. Keep the results separate from the original test sets.

For each PIA history, select four different ordinary aircraft of the same
category. Hide a single consecutive run with exactly as many departures.
Use an initial or final block when a PIA was seen in the first or last
30 days of the observed window. Choose the nearer edge when both apply.
Otherwise use an interior block. Within each category, minimize the total
difference in timing across all blocks without reusing an aircraft.
The cost adds absolute log differences in active days and elapsed days
plus one, and the absolute shifts of the first and last day in years.
All dates are UTC departure dates. No airport, route, equipment or callsign
is used for selection.

The 2,568 blocks comprise 332 prefixes, 1,468 interior windows and 768
suffixes. The median absolute discrepancies were four days at the start,
three at the end and zero in the number of active days. Each group of 642
uses the same templates on a separate set of aircraft. These are still
artificial changes. The choice of a contiguous block can create an easy
connection. The second test removes the adjacent ordinary departure on
each available side whenever at least one other ordinary flight will remain.

```bash
cal="$ctl/calendar"
.venv/bin/python scripts/pia/calendar_masks.py \
    --prepared "$prepared" --pool "$ctl"/test_*.parquet \
    --exclude "$ctl/development.parquet" "$ctl/study-targets.parquet" \
    --repeats 4 --seed 694173 --output "$cal"

for mode in contiguous skip-neighbors; do
    reports=()
    for i in 0 1 2 3; do
        selection="$cal/calendar_0$i.parquet"
        report="$cal/${mode}_$i.json"
        .venv/bin/python scripts/pia/masked_benchmark.py \
            --prepared "$prepared" --selection "$selection" \
            --seed "$((76618+i))" --calendar "$mode" \
            --exclude "$ctl/development.parquet" \
            --trace-root "$traces" --profile-cache "$out/daily_profiles.parquet" \
            --history-model models/pia/history.txt --signatures "$measurements" \
            --altitudes "$measurements/altitudes.parquet" \
            --lower-altitudes "$measurements/lower_altitudes.parquet" \
            --aircraft-register "$register" \
            --check-absence --missing-percent 10 25 50 > "$report"
        reports+=(--pool "$selection" "$report")
    done
    .venv/bin/python scripts/pia/masked_benchmark.py \
        --exclude "$ctl/development.parquet" "${reports[@]}" > "$cal/$mode.json"
done
```

### Several aliases per aircraft

This test uses a subset of the same active aircraft. Keep its results
separate. A source schedule is split into a series of short anonymous
aliases. The solver must also contend with one alias fitting inside the
gap left by a different alias. The report counts both individual errors
and the number of source aircraft with at least one incorrect match.

```bash
for k in {0..14}; do
    printf -v name 'repeat_%02d' "$k"
    flags=(--multiple)
    if (( k >= 10 )); then flags+=(--non-ladd); fi
    benchmark_pia_histories "$name" "$((813149 + k))" "${flags[@]}"
done
pool_pia_histories repeat_{00..14}
```

### Real registration changes

`validate_transfers.py` finds aircraft with exactly two successive
registrations in the local aircraft register. Both addresses must
correspond to their registered N numbers. Manufacturer, model, serial
number and aircraft identifier must all be present and identical.
Each address must identify just one airframe throughout the register.
Both must have flights. No check of schedule compatibility, category,
speed or callsign goes into the selection.

One test masks the entire newer history. The reverse test masks the older
one. Each test first runs with **both** addresses absent from the ordinary
flight pool, then introduces the counterpart. The two tests reuse the same
aircraft. A permanent registration change can also coincide with a change
of base or equipment, and most aircraft in this test are outside LADD.

```bash
validate_pia_transfers() {
    local name="$1"
    shift
    .venv/bin/python scripts/pia/validate_transfers.py \
        --prepared "$prepared" --aircraft-register "$register" \
        --exclude "$ctl/development.parquet" "$ctl"/test_*.parquet "$ctl"/fleet-*.parquet \
        --history-model models/pia/history.txt --measurements "$measurements" \
        --trace-root "$traces" --profile-cache "$out/daily_profiles.parquet" \
        --output "$ctl/transfers-$name.json" "$@"
}
validate_pia_transfers later --save-selection "$ctl/transfers.parquet"
validate_pia_transfers earlier --reverse
```

| Hidden address | Cases | Assigned | Right | Precision | Wrong if counterpart absent |
|---|---:|---:|---:|---:|---:|
| Later | 1,246 | 232 | 230 | 99.14% | 5 |
| Earlier | 1,246 | 220 | 214 | 97.27% | 10 |

The reverse experiment was harder. All eight errors across both directions
involved a visible counterpart without a LADD flag. Only 13 counterparts
in the first test and nine in the reverse test had that flag. Most cases
in both directions resulted in abstentions. The results describe
permanent registration changes and cannot be extrapolated directly to
temporary PIA assignments.

### Real changes of flight ID

In the local flight files the most common flight ID prefixes on PIA
flights are FFL, XAA, DCM and FWR. This control gives each ordinary
aircraft one artificial alias for **every** flight on those four services.
All its other flights remain under the original address. The alias retains
the service and flight number. Aircraft need at least one flight in each
group. The selection allows both LADD groups, any category and any length
of history. No check for matching routes or dates is applied.

```bash
.venv/bin/python scripts/pia/masked_benchmark.py \
    --prepared "$prepared" --trace-root "$traces" \
    --profile-cache "$out/daily_profiles.parquet" \
    --history-model models/pia/history.txt --signatures "$measurements" \
    --altitudes "$measurements/altitudes.parquet" \
    --lower-altitudes "$measurements/lower_altitudes.parquet" \
    --aircraft-register "$register" --check-absence \
    --exclude "$ctl/development.parquet" "$ctl"/test_*.parquet \
              "$ctl"/fleet-*.parquet "$ctl/transfers.parquet" \
    --service-split FFL XAA DCM FWR \
    --save-selection "$ctl/services.parquet" > "$ctl/services.json"
```

The solver assigned 89 of 261 service histories (34.10%) and got 83
right (93.26%). It was correct on four of four with a single service
flight and 65 of 65 with at least ten. **All six errors came from the
20 assignments with two to nine service flights.** Two incorrect
addresses belonged to the same airframe as the expected address.
Removing all 261 counterparts produced seven substitutes.

The service split and the tests on actual registration changes have
different inputs and selection criteria. Report them separately from
the tests with random masks.

## Checking individual matching rules

These experiments isolate individual decisions. They supply some of the
context the resolver normally has to infer, such as which ordinary aircraft
are eligible or which earlier aliases are correct. A single pair can yield
many similar trials. The selections can also overlap other experiments.
Keep these counts separate from the end-to-end controls.

The sequence test puts two aircraft with the same base and category
in competition. The excursion test gives a rival the same equipment
and service callsign, then hides a trip between known assignments.

```bash
.venv/bin/python scripts/pia/validate_sequences.py \
    --prepared "$prepared" --selection "$ctl/sequence-unflagged.parquet" \
    --seed 117331 --skip 15000 --limit 12000 \
    --output "$ctl/sequence-replay.json"

exclude=()
for selection in "$ctl"/test_*.parquet; do
    exclude+=(--exclude "$selection")
done
.venv/bin/python scripts/pia/validate_excursions.py \
    --prepared "$prepared" --seed 912055 --limit 10000 --repeats 18 \
    "${exclude[@]}" --output "$ctl/excursions-replay.json"
```

The fleet checks give the solver groups of aircraft with similar equipment
and a common base. The selection has one `icao` and `group` per row.
The altitude checks use the same groups. They try both permutations of
two aircraft at a change of address and can also substitute another
member of the group.

```bash
fleet="$ctl/fleet-final.parquet"
offsets="$measurements/altitudes.parquet"
validate_pia_fleet() {
    local name="$1" seed="$2"
    shift 2
    .venv/bin/python scripts/pia/validate_fleets.py \
        --prepared "$prepared" --selection "$fleet" --seed "$seed" \
        "$@" > "$ctl/$name-replay.json"
}
validate_pia_fleet fleet 933751 --altitudes "$offsets"
validate_pia_fleet bracket 911981 --altitudes "$offsets" --bracketed
validate_pia_fleet callpair 769943 --paired-calls
validate_pia_fleet filingpair 488639 --filed-pairs
validate_pia_fleet connected 71843 --altitudes "$offsets" --connected-stops

.venv/bin/python scripts/pia/validate_altimetry.py \
    --selection "$fleet" --altitudes "$offsets" \
    --lower-altitudes "$measurements/lower_altitudes.parquet" \
    > "$ctl/changes-replay.json"
```

Among the 11,932 sampled pairs, 10,371 had usable sequence tests.
The solver assigned only 920 of 369,372 artificial aliases, concentrated
in 51 pairs. It got 917 right. Two pairs accounted for all three errors.
Removing one underlying aircraft led to three assignments on 208,936
aliases missing that counterpart. This experiment gives little information
about new operators, even with so many generated aliases.

The separate gap test used 985 pairs with usable trials. Each new trip
could come from the established aircraft or the same-base rival. Both
were given the same service and equipment. Of 267,788 candidate aliases,
the solver accepted 1,927 and got 1,919 right. Only 140 pairs yielded
any assignment and four had errors.

The fleet experiments reuse 20,458 aircraft from 6,537 groups. The
following counts isolate specific matching rules. Each trial assumes
the other information supplied to that rule is available.

| Rule | Correct / assigned with intact evidence | Result after changing the evidence |
|---|---:|---|
| Fleet schedule | 1,346 / 1,346 | 251 of 261 correct with a wrong anchor, five substitutes in 45,448 absent cases |
| Trips between two known flights | 250 / 250 | One substitute in 58,849 absent cases |
| Paired service IDs | 1,456 / 1,456 | Two false matches in 17,105 replacements |
| Paired filings | 16 / 16 | Three false matches in 12,925 wrong successors |
| Connected stops | 3 / 3 | None accepted after changing the first, last or reference aircraft |

For the altitude comparison, the experiment tries many cut points on
the same histories. It selected the right order 215,125 times and the
reverse order 29 times, all in three groups. Looking only at the first
test in each of 517 groups gave 52 correct orders and no reversals.
These rules are selective. Their success when earlier links are correct
gives little assurance when those links are wrong.

## Hiding registrations one group at a time

The global blind run removes all PIA flight IDs. The service-only run
keeps service designators and flight numbers but hides registrations across
all aliases. A third check leaves some other aliases' registrations visible,
as they would be during normal resolution.

```bash
.venv/bin/python scripts/pia/validate_registrations.py \
    --study "$out" --trace-root "$traces" --aircraft-register "$register" \
    --profile-cache "$out/daily_profiles.parquet" --folds 5 \
    --output "$out/registration-folds.json"
```

The program sorts aliases by the SHA-256 digest of their address and assigns
them to five groups in rotation. Each address with flights is scored once,
in the group where its registrations are hidden. The solver may use service
flight IDs. It gets direct filings and other callsigns only for addresses in
the other groups. It never gets route-derived filings or raw handoff checks.
It verifies that no held registration survived in any flight or radio input.
The final comparison uses unambiguous non-graph references, direct filings
and the hidden registration broadcasts.

Several aliases may correspond to one ordinary address. The report counts
agreement by alias and by distinct reference address. It also reports on
aliases sharing a reference address with a member of another group. Some
references come only from archived labels, which the solver never sees.
There is no single output mapping for this experiment. Each run has a
different set of observations, and its answers are discarded for every
address outside the held group.

The five runs yielded a prediction for 395/664 flown catalogue addresses.
Of the 234 with an unambiguous comparison, the solver assigned 135 and
agreed on **134/135 (99.26%)**. The one-sided 95% lower confidence limit
under independent binomial sampling was 96.53%. On 118/119 tested
ordinary addresses, every assigned alias agreed. All 25 assignments
with a labelled peer in another group agreed. The test with only direct
filings as the reference gave 56/56 agreements among 81 eligible
addresses. These comparisons overlap.

## Training and checks against later evidence

### How to read the historical checks

Each historical run excludes filing inputs and earlier PIA answers.
It uses the same model trained through December 31, 2024. The catalogue,
the set of ordinary addresses used to train the model and some underlying
flight metadata were assembled retrospectively. These are replays of a
fixed experiment, with the flight rows and daily measurements limited to
each cutoff.

For the check against later labels, a PIA must have a flight by the
cutoff, with no usable registration to date from any flight callsign,
broadcast or direct filing. The program requires a unique later registration.
It scores the **first** assignment to each eligible address, even if a later
assignment improves it. The number of predictions repeated across months
does not increase the sample size. `minimum_lead_days` counts opportunities
and decisions made at least 7, 30 and 90 days before the first usable label.
The `later_on_same_cohort` table holds the set of flown addresses fixed
as new months arrive. `follow_up` checks for later concurrent flights.
Such overlaps warrant investigation. They can also indicate a later change
in registration or a problem in the extracted flight intervals.

The same alias can participate in the blind checks and the retrospective
test. Do not add their results together.

```bash
.venv/bin/python scripts/pia/train_history.py \
    --prepared "$prepared" --selection "$ctl/train.parquet" \
    --rounds 1 --seed 429871 --cohort-size 1400 --include-mixed-categories \
    --signatures "$measurements" --output "$ctl/refit.txt"
```

This writes two LightGBM weight files and fit metadata. Both models
were reproduced byte for byte from the local training selection.
`--include-mixed-categories` reproduces the full fit. Its synthetic
histories included some masks where two different aircraft categories
recurred. Those masks still have a known source. The flag applies only
during training. At inference, recurring conflicting categories cause
abstention. The earlier time-bounded fit excluded these masks.

### Removing evaluation aircraft from training

The bundled model never trains on a synthetic alias from the five
evaluation cohorts. An unselected aircraft can still enter a training
pair as a wrong alternative. To test whether that matters, fit again with
`--exclude`. This removes whole aircraft before creating masks, generating
competing histories or comparing measurements. It also checks the address
set after each training scan.

The study sets aside all five test cohorts, both sides of the registration
changes and the service split. It also sets aside the 346 ordinary addresses
chosen by the frozen full run and the 210 distinct reference targets.
Together those last two sets give 363 addresses in `study-targets.parquet`.
These exclusions use results from the evaluation, so the refit is a
sensitivity check. Keep the original model and candidate pool for scoring.

```bash
.venv/bin/python scripts/pia/train_history.py \
    --prepared "$prepared" --selection "$ctl/train.parquet" \
    --rounds 1 --include-mixed-categories --signatures "$measurements" \
    --exclude "$ctl"/test_*.parquet "$ctl/transfers.parquet" \
        "$ctl/services.parquet" "$ctl/study-targets.parquet" \
    --output "$ctl/disjoint.txt"
solve_pia_study --history-model "$ctl/disjoint.txt" \
    --skip-sensitivity --output "$out/ablation/disjoint"
```

The combined list has 8,761 distinct addresses. Ten supplied masks in the
original 18,193-aircraft fit. Nine of the ten were predicted for catalogue
addresses and one was predicted outside the catalogue. None of the ten was
a reference target or a validation aircraft from those control groups.
The refit uses 18,183 source histories. The change can affect which
histories are masked together, so scores can change even for aircraft that
had never appeared in the training examples.

For the five benchmarks, pass `--history-model "$ctl/disjoint.txt"` in
`benchmark_pia_histories`, use the same selection files, keep the seeds and
mask types unchanged, and save the new reports under `$ctl/disjoint`.
The scoring runs restore the full candidate population before applying each
benchmark's own missing-history controls.

### Date-limited replays

To study a historical cutoff, train on data available before the first cutoff. A full-window model
may contain information about later flights even if its input rows are
date-filtered at prediction time. The following commands omit all filings
from inference. The post-run check uses subsequent observations of the same
alias, including direct filings and registrations broadcast after prediction.

```bash
.venv/bin/python scripts/pia/train_history.py \
    --prepared "$prepared" --selection "$ctl/train.parquet" \
    --rounds 1 --signatures "$measurements" --as-of 2024-12-31 \
    --output "$ctl/fit2024.txt"

for through in 2024-12-31 2025-01-31 2025-02-28 2025-03-31 2025-04-30 2025-05-31 2025-06-30 2025-07-31 2025-08-31 2025-09-30 2025-10-31 2025-11-30 2025-12-31 2026-01-31 2026-02-28 2026-03-31 2026-04-30 2026-05-31 2026-06-30 2026-07-31 2026-08-26 2026-08-31 2026-09-30 2026-10-23; do
    solve_pia_study --as-of "$through" --skip-sensitivity \
        --history-model "$ctl/fit2024.txt" --check-plans "$signals/registrations.parquet" \
        --output "$out/horizons/$through"
done
.venv/bin/python scripts/pia/validate_temporal.py \
    --prepared "$prepared" --callsigns "$signals/callsigns.parquet" \
    --direct-plans "$signals/registrations.parquet" --training "$ctl/train.parquet" \
    --fit-metadata "$ctl/fit2024.txt.json" --runs "$out"/horizons/20* \
    --output "$out/temporal.json"
```

## Holding the last day fixed

A longer window adds ordinary aircraft and competitors as well as evidence.
Keep the model and end date fixed to compare the value of earlier months.
In each replay, require departure on or after `--since` and landing by
`--as-of`. Recompute equipment summaries from eligible daily records,
filter observations, withhold all flight plans and use the earlier trained
weights. The resulting flight counts describe the selected interval.
`flight_cache` describes the entire prepared input.

```bash
for window in 03m=2026-07-24 06m=2026-04-24 12m=2025-10-24 \
              18m=2025-04-24 24m=2024-10-24 30m=2024-04-24
do
    solve_pia_study --since "${window#*=}" --as-of 2026-10-23 \
        --history-model "$ctl/fit2024.txt" \
        --check-plans "$signals/registrations.parquet" --skip-sensitivity \
        --output "$out/lookback/${window%=*}"
done
```

When `--since` is used without a mask or `--check-plans`, the study
uses only direct registrations. It rejects precomputed route matches and
filing links because they can depend on observations before the start date.

## Independent audit of the accepted list

The 99% target permits five mistakes among 520 conservative assignments.
The prediction set is small enough to plan a random audit without making
assumptions about independence between aliases.

Choose a single frozen export before opening any labels. The command
below draws 204 catalogue addresses uniformly without replacement from a
population of 520. It creates a new directory and will refuse to overwrite
one. The study already has this sample in `$out/precision-audit`.

```bash
.venv/bin/python scripts/pia/audit_precision.py \
    --assignments "$out/final/conservative.csv" --audit "$out/precision-audit"
```

The sample omits the predictions. Record an independently verified ordinary
address for the applicable scope in `verified_icao` on a copy of `sample.csv`.
Use one row for every sampled address. Leave missing or disputed answers
blank. A reviewer who sees the prediction or uses the same broadcast to
construct the answer could repeat the solver's error.

```bash
.venv/bin/python scripts/pia/audit_precision.py \
    --assignments "$out/final/conservative.csv" --audit "$out/precision-audit" \
    --answers verified.csv
```

The check requires every answer to be verified and correct. If six of
the 520 mappings are wrong, the chance of seeing none of those errors
is `C(514, 204) / C(520, 204)`, below 5%. More errors lower that chance.
This gives a one-sided test at the 5% level for the frozen population.
The conclusion does not generalize to future flights or to a different
export. Retrying the draw, skipping difficult cases or stopping early
invalidates the test. The supplied sample has **no independent answers yet**.

## Offline tests

```bash
OUTPUT_DIR="$out/test-env" .venv/bin/python -m pytest -q \
    tests/pia --ignore=tests/pia/test_pia.py tests/aircraft \
    tests/data_engineering/flights/test_flight_type.py \
    tests/flights/test_grouped_adsb_match.py \
    tests/data_engineering/bts/test_read_bts_ontime_to_flights.py
```

These tests include enumeration of small graph optima, data leakage
checks and rejection of contradictory observations. The older
`tests/pia/test_pia.py` integration harness uses the project's general
cache loaders and may request missing data. Keep it out of offline runs.
