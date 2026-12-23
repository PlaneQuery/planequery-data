# Controls on ordinary aircraft

[PIA validation](validation.md) · [Checks on individual rules](rule_checks.md) · [Replays](replays.md)

Use the setup in [Run locally](../../src/pia/pia.md#run-locally).
Use a fresh location for new results to preserve the original reports.

A useful test needs both a correct answer and a way to measure false
substitutes. The controls keep the answer key separate from the predictions.
No earlier PIA solution or correspondence between a masked alias and
its original flights is supplied. With `--use-register`, the solver
also sees the ordinary aircraft register. Synthetic aliases have no
entry in it. Without that flag the benchmark uses the register only
to examine errors after resolving. Each experiment uses
the catalogue run's ordinary histories, except for the addresses
explicitly removed by that test.

The local study stores selections in `$out/controls`. They are private
local data. The saved training and calibration sets contain 18,193 and
5,020 ordinary addresses. `development.parquet` contains both. The
cohorts below exclude them. The active and short-history cohorts reuse
the previous study's test sets, which allows comparison across versions.
The other three sets were originally reserved for evaluation.
Results on these groups informed subsequent adjustments. Treat the
numbers as development benchmarks.

The existing controls use the earlier extended solver and the 534
catalogue answers in `final`. The current [registration checks](rule_checks.md#when-a-registration-is-reused)
withhold one of those answers. The [complete service tests](rule_checks.md#service-tests-including-flights-without-a-proposed-registration)
use the revised check with and without ordinary histories. For a
comparison on groups of aliases across unobserved days, see
[the calendar test](replays.md#when-the-whole-feed-is-missing).

## Hidden histories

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
        --aircraft-register "$register" --use-register --check-absence \
        --conservative --reject-registration-conflicts \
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

## Recovery and precision with hidden flight IDs

The five selections supply 5,740 hidden histories with known answers.
They test the conservative policy with registration conflicts withheld.
All original counterparts are present for the precision and coverage
columns. The last column counts incorrect answers in a separate run
after removing **every** counterpart.

| Selection | Aircraft | Assigned | Correct | Coverage | Precision | Wrong with all absent |
|---|---:|---:|---:|---:|---:|---:|
| Active, LADD | 1,200 | 947 | 947 | 78.92% | 100.00% | 5 |
| Short mask, LADD | 1,200 | 343 | 342 | 28.58% | 99.71% | 1 |
| Low activity, LADD | 440 | 53 | 53 | 12.05% | 100.00% | 2 |
| Active, no LADD | 1,700 | 1,164 | 1,164 | 68.47% | 100.00% | 3 |
| Low activity, no LADD | 1,200 | 59 | 59 | 4.92% | 100.00% | 0 |
| Last three groups | 3,340 | 1,276 | 1,276 | 38.20% | 100.00% | 5 |
| All groups | 5,740 | 2,566 | 2,565 | 44.70% | 99.96% | 11 |

The last three groups include 1,640 aircraft with fewer than 20 flights.
Assuming independent binomial sampling, the one-sided 95% lower limit on
precision is 99.77% for these three groups and 99.82% for all
five. These checks use ordinary aircraft with artificial address changes.
The groups differ greatly in case mix, and error analysis on them has
informed development. Neither limit applies to the PIA list.

We also removed a fraction of the true ordinary histories before solving.
Each table entry under a selection gives correct over assigned and precision.
The other columns count incorrect assignments among cases with a missing
counterpart.

| Fraction removed | Last three groups | Wrong on removed cases | All groups | Wrong on removed cases |
|---|---:|---:|---:|---:|
| 10% | 1,152 / 1,152 (100.00%) | 0 / 334 | 2,316 / 2,317 (99.96%) | 0 / 574 |
| 25% | 955 / 956 (99.90%) | 1 / 835 | 1,936 / 1,938 (99.90%) | 1 / 1,435 |
| 50% | 618 / 621 (99.52%) | 3 / 1,670 | 1,273 / 1,279 (99.53%) | 5 / 2,870 |

Across all five groups, the one error with a visible counterpart and
the eleven errors with all counterparts removed involved no known
alternative registration of the same airframe.

## Test outside the training address range

We froze the solver, model files, selections, mask seeds and test settings
before evaluating a separate population. The original study used ordinary
addresses starting with hex A. For this test we kept those competitors
and added all 4,886,395 eligible flight rows from the same dates for
12,634 ordinary addresses starting with C. This range supplied no aircraft
for training or threshold selection. The same airports, measurement
methods and operators can recur across populations.

The test masks all 5,324 C addresses meeting the following conditions.

* The most frequent category is A1, A2, A3 or A7.
* The history has 20 to 1,400 flights spanning at least 120 days.
* At least ten flights start or end at an airport where two A addresses
  in the same category have their most frequent departure airport.
  Both resident addresses must have at least ten flights. Their category
  can differ from the subject's.

We split the 4,671 aircraft without LADD into four batches by a seeded
hash and used one batch of 653 with LADD. We used the same active masks
and withheld all flight IDs on the artificial aliases. The ordinary
histories remained available unless removed in an absence test.
Altitude offsets for C use other C traffic for comparison. The US register
has limited relevance for the added population. These results measure
transfer to a different set of ordinary aircraft. The mix of operators,
activity and missing histories differs from the PIA catalogue.

With all histories present, the solver found **3,699 correct matches in
3,705 attempts** out of 5,324 trials. The last column counts wrong
answers in a separate run removing every true ordinary history. Leaving
the histories present and forbidding only the correct pairing for each
alias produced 28 substitutes.

| Group | Cases | Correct / assigned | Coverage | Precision | Wrong if all absent |
|---|---:|---:|---:|---:|---:|
| LADD | 653 | 542 / 543 | 83.15% | 99.82% | 3 |
| Other group 1 | 1,168 | 784 / 784 | 67.12% | 100.00% | 3 |
| Other group 2 | 1,168 | 777 / 780 | 66.78% | 99.62% | 4 |
| Other group 3 | 1,168 | 812 / 812 | 69.52% | 100.00% | 7 |
| Other group 4 | 1,167 | 784 / 786 | 67.35% | 99.75% | 4 |
| Total | 5,324 | 3,699 / 3,705 | 69.59% | 99.84% | 21 |

The one-sided 95% binomial lower bound on precision is
99.68% if these trials are independent and representative of
the population of interest. That assumption is especially doubtful for
PIAs. Removing a fraction of the counterparts changes the precision.

| Histories removed | Correct / assigned | Precision | Wrong among removed |
|---|---:|---:|---:|
| 10% | 3,317 / 3,323 | 99.82% | 0 / 533 |
| 25% | 2,764 / 2,773 | 99.68% | 4 / 1,331 |
| 50% | 1,841 / 1,851 | 99.46% | 5 / 2,663 |

For the recorded study, `controls/range-test/freeze.json` stores
the settings and digests. `controls/range-test/independent` contains the
aggregate reports. To repeat the test in an empty directory, use the
original manifest and the same local canonical data. Keep the source study
available because the new directory links to its flight partitions.

```bash
range="$out/range-replay"
.venv/bin/python scripts/pia/prepare_range_control.py \
    --study "$out" --output "$range"
params=(
    --prepared "$range/flight/prepared"
    --trace-root "$traces" --profile-cache "$range/profiles.parquet"
    --history-model models/pia/history.txt
    --signatures "$range/measurements"
    --altitudes "$range/measurements/altitudes.parquet"
    --lower-altitudes "$range/measurements/lower_altitudes.parquet"
    --aircraft-register "$register" --use-register
    --conservative --reject-registration-conflicts
    --check-absence --missing-percent 10 25 50
)
seed=147121
reports=()
for group in ladd regular0 regular1 regular2 regular3; do
    selection="$range/selections/$group.parquet"
    report="$range/$group.json"
    flags=()
    if [[ "$group" != ladd ]]; then flags=(--non-ladd); fi
    .venv/bin/python scripts/pia/masked_benchmark.py \
        "${params[@]}" "${flags[@]}" --selection "$selection" \
        --exclude "$ctl/development.parquet" --seed "$seed" > "$report"
    reports+=(--pool "$selection" "$report")
    seed=$((seed+1))
done
.venv/bin/python scripts/pia/masked_benchmark.py \
    --exclude "$ctl/development.parquet" "${reports[@]}" > "$range/pooled.json"
```

## Full solver on the largest sequence

After the first test, we reused a subset of the same population for a
different question. Can the full solver recover a large group of related
aliases with all the other aircraft competing? The [individual rule
tests](rule_checks.md#repeating-the-largest-group) have just two candidates.

The largest group has 54 PIAs. Its complete schedule has 512 flight rows,
or 511 after combining adjacent fragments. We used the original rows
because the full solver needs to process them. We took **all 51** aircraft
from the five selections in the same category (A3) with 342–768 rows and
at least 540 days of observations. We kept their earlier batch membership.
Each aircraft received the same pattern of alias runs. Ordinary runs were
resized to fill the history. The hidden flights retained no identifiers.

The first column of counts reports correct over assigned aliases.
The aircraft columns count distinct original histories with any answer
and with at least one incorrect answer.

| Ordinary histories removed | Correct / assigned | Coverage | Aircraft with any answer | Aircraft with any error |
|---|---:|---:|---:|---:|
| None | 241 / 244 | 8.86% | 36 | 3 |
| 10% | 226 / 229 | 8.32% | 33 | 3 |
| 25% | 161 / 163 | 5.92% | 27 | 2 |
| 50% | 137 / 139 | 5.05% | 19 | 2 |

Removing all 51 ordinary histories at the same time left
0 incorrect answers across 0 aircraft. Forbidding just
the correct pair for each alias produced 2 substitutes.

With every ordinary history present, precision was 98.77%. The
individual history heuristic made all three errors, with 147 of 150
correct. The history model made seven assignments, all correct.
The sequence rule recovered 87 aliases on just six aircraft with
no errors. Most aliases in the test received no answer.

The 2,754 aliases have only 51 underlying aircraft and reuse a pattern
chosen after inspecting the PIA results. This supplementary test can
expose false substitutions and dependence on group membership. It cannot
supply the unknown answers for the real group.

Use the prepared test data and `params` from the preceding block.
The local results are in `controls/range-test/repeated/checks`.

```bash
rep="$range/repeated"
PYTHONPATH=.:src .venv/bin/python - "$out" "$range/flight/prepared" \
    "$range/selections" "$rep" <<'PY'
from pathlib import Path
import sys
import polars as pl

from pia.local import prepared_parts
from scripts.pia.pattern_masks import patterns, resize_pattern

study, prepared, cohorts, directory = map(Path, sys.argv[1:])
ordinary = pl.scan_parquet(prepared_parts(prepared), hive_partitioning=False)
source = study / "final"
roster = pl.read_csv(source / "uncontested.csv")
templates = patterns(
    ordinary, pl.read_parquet(prepared / "pia.parquet"), roster,
    pl.read_csv(source / "diagnostics.csv", infer_schema_length=None),
)
ref = templates.sort(pl.col("groups").list.len(), descending=True).row(0, named=True)
size = ref["n"]
names = ["ladd", "regular0", "regular1", "regular2", "regular3"]
pool = pl.concat([
    pl.read_parquet(cohorts / (name + ".parquet"), columns=["icao"])
    .with_columns(group=pl.lit(name)) for name in names
])
assert pool["icao"].n_unique() == len(pool)
stats = (
    ordinary.filter(pl.col("icao").is_in([*pool["icao"], ref["icao"]]))
    .group_by("icao")
    .agg(
        pl.len(),
        pl.col("category").mode().sort().first(),
        (pl.col("landing_time").max() - pl.col("takeoff_time").min())
        .dt.total_days().alias("days"),
    )
    .collect(engine="streaming")
)
category = stats.filter(pl.col("icao") == ref["icao"])["category"].item()
chosen = pool.join(stats, on="icao").filter(
    pl.col("category") == category, pl.col("days") >= 540,
    3 * pl.col("len") >= 2 * size, 2 * pl.col("len") <= 3 * size,
).sort("icao")
print(len(ref["groups"])-1, size, category, len(chosen))
directory.mkdir(mode=0o700, exist_ok=False)
for name in names:
    rows = [
        {"icao": i, "pattern": resize_pattern(ref["pattern"], n), "groups": ref["groups"]}
        for i, n in chosen.filter(pl.col("group") == name).select("icao", "len").rows()
    ]
    assert rows and all(r["pattern"] for r in rows)
    pl.DataFrame(rows).write_parquet(directory / (name + ".parquet"))
    print(name, len(rows))
PY
seed=638421
reports=()
for group in ladd regular0 regular1 regular2 regular3; do
    selection="$rep/$group.parquet"
    report="$rep/$group.json"
    .venv/bin/python scripts/pia/masked_benchmark.py \
        "${params[@]}" --selection "$selection" --patterns \
        --exclude "$ctl/development.parquet" --seed "$seed" > "$report"
    reports+=(--pool "$selection" "$report")
    seed=$((seed+1))
done
.venv/bin/python scripts/pia/masked_benchmark.py \
    --exclude "$ctl/development.parquet" "${reports[@]}" > "$rep/pooled.json"
```

## Reproducing real flight counts and dates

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
connection. We also omit the closest ordinary departure on one or both sides.
When choosing just one, alternate sides in sorted aircraft order where
both are available. At least one ordinary flight must remain.

The artificial PIA keeps the service callsigns actually transmitted in
the hidden flights. For each block the number of UTC dates with a
registration in its real PIA template caps the visible registration days.
Use up to that many randomly selected eligible dates in the block. Keep
the observations on those dates, including contradictory callsigns. The
template supplies only the count. It cannot provide the answer.
Of the 2,568 artificial aliases, 2,104 have no such broadcasts, 115 have
them on one day and 349 on several days.

```bash
cal="$ctl/calendar-combined"
.venv/bin/python scripts/pia/calendar_masks.py \
    --prepared "$prepared" --pool "$ctl"/test_*.parquet \
    --exclude "$ctl/development.parquet" "$ctl/study-targets.parquet" \
    --repeats 4 --seed 694173 --callsigns "$signals/callsigns.parquet" \
    --output "$cal"

for mode in contiguous skip-one skip-neighbors; do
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
            --aircraft-register "$register" --use-register \
            --conservative --reject-registration-conflicts \
            --keep-services --keep-broadcasts \
            --check-absence --missing-percent 10 25 50 > "$report"
        reports+=(--pool "$selection" "$report")
    done
    .venv/bin/python scripts/pia/masked_benchmark.py \
        --exclude "$ctl/development.parquet" "${reports[@]}" > "$cal/$mode.json"
done
```

The second and fourth through sixth columns give correct over assigned
and precision. The coverage column uses intact ordinary histories
apart from the departures omitted by the corresponding test. The last
column counts correct and incorrect matches separately after removing
all ordinary counterparts.

| Adjacent departures | All present | Coverage | 10% removed | 25% removed | 50% removed | All removed, right / wrong |
|---|---:|---:|---:|---:|---:|---:|
| Intact | 1,755 / 1,755 (100.00%) | 68.34% | 1,611 / 1,611 (100.00%) | 1,403 / 1,404 (99.93%) | 1,022 / 1,024 (99.80%) | 316 / 3 |
| One neighbor omitted | 1,186 / 1,186 (100.00%) | 46.18% | 1,106 / 1,106 (100.00%) | 985 / 986 (99.90%) | 738 / 740 (99.73%) | 315 / 3 |
| Both neighbors omitted | 786 / 786 (100.00%) | 30.61% | 745 / 745 (100.00%) | 679 / 680 (99.85%) | 545 / 547 (99.63%) | 315 / 3 |

With intact neighbors, coverage was 68.34% at
100.00% precision. A contiguous block leaves the flights on
either side in the correct order. Omitting adjacent departures removes much
of this advantage. A name transmitted under the hidden address can still
identify a target when the history has been removed.

The three rows reuse all 2,568 aircraft. This experiment approximates the
timing, activity and amount of visible registration evidence in the
catalogue. It cannot reproduce the operators' choices of when to change
addresses or which names to transmit.

## More calendar tests for A1 and A7

A second pool of 19,358 aircraft supplied 12 matches for each of the
278 templates in categories A1 and A7. There were 3,336 distinct
ordinary addresses. The median absolute differences from the template
were seven days for the first departure, five for the last and one for
the number of active days. Of the templates, 59 had registration broadcasts.

| Adjacent departures | All present | Coverage | 10% removed | 25% removed | 50% removed | All removed, right / wrong |
|---|---:|---:|---:|---:|---:|---:|
| Intact | 1,535 / 1,540 (99.68%) | 46.16% | 1,427 / 1,433 (99.58%) | 1,274 / 1,281 (99.45%) | 1,025 / 1,035 (99.03%) | 522 / 15 |
| One neighbor omitted | 1,186 / 1,194 (99.33%) | 35.79% | 1,109 / 1,118 (99.19%) | 1,015 / 1,024 (99.12%) | 856 / 866 (98.85%) | 522 / 15 |
| Both neighbors omitted | 1,038 / 1,045 (99.33%) | 31.32% | 979 / 987 (99.19%) | 911 / 919 (99.13%) | 777 / 787 (98.73%) | 522 / 15 |

All three conditions kept precision above 99% with intact ordinary
histories. At 50% removal only the first did. Removing the neighboring
departures made it harder to locate the change of address. The extra
calendar selections share no aircraft with the 2,568 above. They reuse
3,150 from the active and 151 from the low-activity challenge groups,
so keep these results separate from those groups.

Reproduce these selections with the following command.

```bash
cal="$ctl/calendar-a1-a7"
.venv/bin/python scripts/pia/calendar_masks.py \
    --prepared "$prepared" --pool "$ctl/challenge/pool.parquet" \
    --exclude "$ctl/challenge/exclusions.parquet" --categories A1 A7 \
    --repeats 12 --seed 431007 --callsigns "$signals/callsigns.parquet" \
    --output "$cal"
```

In the earlier loop use indices 0 through 11, the selection
`"$cal/calendar_$(printf '%02d' "$i").parquet"`, seed `$((721998+i))`
and `--exclude "$ctl/challenge/exclusions.parquet"` in both commands.

## Can a second model rescue weak proposals?

In all 48 calendar replays we saved the proposed ordinary address
even if the solver withheld it. The original metrics reproduced exactly.
We then tested a second model on the weak proposals. It used 132
measurements of the two histories and the proposed match, excluding
addresses and reference labels. We fitted it on the first 2,568
aircraft before scoring the additional 3,336. The original aggregate
solver results on both groups were already known.

With all ordinary addresses present and both neighboring departures
intact, 1,150 additional cases had a weak proposal. Only **423**
were correct. The table compares rankings, taking the same fractions
as accepting 5, 22 or 59 of the 93 real weak proposals. The last column
repeats the exercise after removing every training row that shared an
aircraft with a test source or its proposed target.

| Fraction | Correct by original score | Second model | Second model with overlap excluded |
|---|---:|---:|---:|
| 5/93 | 36 / 62 | 58 / 62 | 59 / 62 |
| 22/93 | 142 / 273 | 246 / 273 | 242 / 273 |
| 59/93 | 338 / 730 | 411 / 730 | 412 / 730 |

Hiding half the ordinary histories reduced the first row to 29, 76
and 73 correct of 89. None of the 93 catalogue proposals scored 0.95
or higher with either second model. The scores have no probability
calibration on real addresses. No decisions changed. See the local
study's `controls/calendar-detail` for the measurements and replay
instructions.

## Could searching the full list help?

A further replay trained two models to rank all eligible candidates
and a third to decide whether to keep the best one. The additional
1,150 contiguous cases above included a correct candidate 841 times.
Taking the highest score raised correct choices from 423 to 624.
A stricter cutoff accepted **44 correct out of 45**. Removing half
the counterpart histories gave 23 correct out of 24 among 1,647
weak cases. For the 398 unassigned interleaved schedule cases,
the corresponding counts were 72 of 72 and 41 of 42.

Of the 93 real weak cases, one scored above this cutoff. Three
helicopters operating from the same base had indistinguishable
categorical equipment settings. Only one met both time limits.
A repeat that excluded evaluation targets from training and
calibration kept none. The main cutoff also reproduced 133 of
the 534 original answers without disagreeing with any it covered.
This is a consistency check using many of the same flights.

Expanding the list to every compatible pair with a common route
added 7,984 possibilities across 111 unresolved addresses. None
of the 1,038 additional pairs for ten addresses with usable
references agreed with those references. The local study's
`controls/calendar-detail/search` contains the training, counts,
comparison with references and instructions. We kept the original
decisions.

## Several aliases per aircraft

This test uses a subset of the same active aircraft. Keep its results
separate. A source schedule is split into a series of short anonymous
aliases. The solver must also contend with one alias fitting inside the
gap left by a different alias. The report counts both individual errors
and the number of source aircraft with at least one incorrect match.

We divided 1,800 aircraft equally among four patterns. Each pattern
changed addresses within a window covering half to four fifths of
the flight history. Windows for the rapid changes were capped at
180 flights. The second pattern restores the ordinary address before
reusing the same aliases. The rapid patterns use one to four flights
per run after the first two flights and sometimes reuse an address.
The last pattern also drops about 15% of flights, keeping the first
two aliases and one ordinary flight.

| Pattern | Aliases | Correct / assigned | Coverage | Precision |
|---|---:|---:|---:|---:|
| Two to six consecutive aliases | 1,785 | 267 / 274 | 15.35% | 97.45% |
| Same aliases used again | 1,839 | 394 / 394 | 21.42% | 100.00% |
| Rapid changes | 13,659 | 220 / 223 | 1.63% | 98.65% |
| Rapid changes with missing flights | 12,545 | 172 / 179 | 1.43% | 96.09% |
| **All patterns** | **29,828** | **1,053 / 1,070** | **3.59%** | **98.41%** |

The solver assigned at least one alias for 746 aircraft. Seventeen
aircraft had one error each. Fourteen errors came from the history
rule and three from the history model. The history bridge made 50
assignments with no errors. Removing 10%, 25% or 50% of the ordinary
histories gave 960 / 977, 818 / 835 and 542 / 559 correct respectively.
Removing all the ordinary counterparts left 21 wrong assignments
across 21 aircraft. This test illustrates how much the result depends
on the frequency and pattern of address changes.

```bash
for k in {0..14}; do
    printf -v name 'repeat_%02d' "$k"
    flags=(--multiple)
    if (( k >= 10 )); then flags+=(--non-ladd); fi
    benchmark_pia_histories "$name" "$((813149 + k))" "${flags[@]}"
done
pool_pia_histories repeat_{00..14}
```

## Replaying the 525 assigned timelines on other aircraft

How often could we recover an address if aircraft with known addresses
changed their identifiers the way the solver thinks real PIAs did?
We took all 525 catalogue matches without overlapping flights. The 334
proposed ordinary addresses can each have several aliases. We kept the
order and number of flights in every alias run. Eleven aliases outside
the catalogue shared those targets and took part in the replays.

We matched each timeline to two to eight other aircraft by category,
LADD status and activity. We adjusted the lengths of ordinary runs to
fit. The 2,494 aircraft were outside the training and calibration sets
and the original lookup targets. Other tests can have used the same
aircraft. Each condition contributed 3,767 catalogue cases and 73
additional aliases. We report only the catalogue cases. The patterns
come from **successful matches**. The original assignments can also
be wrong. The results illustrate performance under those patterns and
cannot predict overall PIA coverage or precision.

The first run kept the service callsigns from the new aircraft and
up to the observed number of days with US registration broadcasts
per alias. It kept any errors on those days. No condition supplied
filings. We repeated the test without any alias callsigns. In two more
runs we restored the first run's callsigns and removed a quarter, then
all, of the ordinary histories before the search.

| Evidence available | Answers | Correct | Coverage | Precision |
|---|---:|---:|---:|---:|
| Observed callsign pattern | 2,473 | 2,472 | 65.65% | 99.96% |
| No alias callsigns | 2,106 | 2,103 | 55.91% | 99.86% |
| Quarter of ordinary histories removed | 1,983 | 1,981 | 52.64% | 99.90% |
| All ordinary histories of the sources removed | 576 | 567 | 15.29% | 98.44% |

The blind run returned one answer among the 249 aliases representing
a whole history and it was wrong. Another wrong answer linked a
272-flight alias to an address used later on the same recorded
airframe. The test counts this as an error against the original
address. The remaining error involved a pair of aliases with 43 flights
each. The solver split them between two aircraft with the same base.

Of the 2,922 cases in the first run without a visible registration,
1,691 of 1,692 answers were correct. There were 1,645 cases with more
than one catalogue alias per source. The solver gave 908 answers and
907 were correct. Giving each original alias equal weight instead of
one vote per trial gives 65.40% coverage and 99.96% precision.

Hiding all alias callsigns preserved 2,090 answers and withheld 383.
It added 16 and two of those were wrong. No address changed when both
versions returned an answer. The original mistake survived.

Removing a quarter of the source histories affected 950 aliases
that previously had ordinary flights. Of the 120 answers among these,
118 were correct. Removing all source histories left 558 answers
unchanged and switched four correct answers to errors. It added 14
answers, four of which were wrong. A visible registration supported
all 567 correct answers. Among 2,922 aliases without one the solver
made **nine mistakes and 2,913 abstentions**.

The four tests produced 11 distinct incorrect pairs. The local register
associated both addresses with the same airframe at different times
for three of the 11. All three still count as mistakes.

The local folder `outputs/pia/extended-study/controls/schedules`
contains the code, selections, masks, results by group and a replay
guide. The summary compares conditions on the same aliases and also
reports results giving each original alias the same weight.

### Could a whole group belong to another aircraft?

Of the 534 catalogue matches, 246 are in 53 groups of two or more
aliases per ordinary address. Thirteen groups have at least six
members each. A single wrong target affecting all the aliases of any
of these groups would be enough to miss 99% precision. The largest
has 54 aliases. The 13 groups account for 140 answers, including
89 new ones. Only 18 answers have a usable reference.

The [group comparison](../../outputs/pia/extended-study/review/groups/README.md)
combined histories before scoring them against the complete ordinary
pool. It assumes each group is correct and ignores callsigns and LADD
flags. The existing history score ranked the original target first
in 48 of 53 groups, including all 13 large ones. The score and margin
requirements retained 33, including eight large ones. This measures
consistency. An incorrect group can eliminate the true target.

Among 372 groups of known source in the schedule tests, the same
score and margin correctly selected 328 of 330 proposals. The two
errors affected nine aliases. With the source removed, nine groups
still passed. These represent 36 aliases. On those same 36 missing
cases the full solver returned one correct result and withheld 35.
We therefore keep the group scores for review only.

### Repeated connections at one airport

Seventeen of the 18 changes in the first run's incorrect match
connected at one airport. It was the home base of both aircraft.
Among 157 catalogue matches by the two history rules, 16 had at
least four connections all at the common base. These were also in
the previous solver's results. None had a usable reference.

For ten of the 16 we could move the complete alias history by one
or more whole weeks and still see at least four connections, all
at the base, with no extra missed connections. This tests flight
times and airports alone. It does not rerun the solver at the new
dates.

We found nine other possible pairs for five of the 16 aliases with at
least four connections at the same base, a compatible category and no
additional missed connections. Four overlapped flights by another alias
already assigned to the proposed alternative. Of the five left, three
shared a route with the alias. All three concerned the same alias and
triggered the [motion check](validation.md#comparing-reported-movement).
The selected match for that alias did not. One of the other 15 selected
matches did. These are reasons for review. They do not establish which
aircraft flew under the alias.

### Switching after a whole trip

We tested the 16 patterns on 4,570 other aircraft with known
addresses. Each change started with a departure from the home base.
All flight identifiers on the aliases were hidden. We used the same
masks three times, removing none, half or all of the sources' ordinary
histories from the search. We compared keeping the answers with
withholding those from the two history rules with at least four
connections all at home. Another check withheld only those that
also had an unmatched change. No replacement was allowed.

| Ordinary histories | Usual rules | Withhold incomplete cases | Withhold all such cases |
|---|---:|---:|---:|
| All present | 1,820 / 1,828 (99.56%) | 1,573 / 1,580 (99.56%) | 343 / 348 (98.56%) |
| 2,282 removed | 916 / 928 (98.71%) | 797 / 807 (98.76%) | 168 / 176 (95.45%) |
| All removed | 0 / 18 | 0 / 14 | 0 / 13 |

Each entry gives correct over assigned. With all histories present
only three of the 1,480 assignments based on connections at home
were wrong. With about half missing, ten of the 12 errors lacked
a counterpart. Removing every assignment with only home connections
reduced precision when correct histories were available. We kept
the existing rules.

Of 2,030 cases outside both the earlier mask selections and
the schedule replays, the solver got 537 of 543 answers right
(98.90%) with histories present. This subgroup illustrates how
a result above 99% overall can hide weaknesses. The 16 patterns
come from two emitter categories. This trial also tested smaller
aircraft whose actual use of aliases could differ.

The design, schedule alternatives, counts by category and
reproduction steps are in the local folder
`outputs/pia/extended-study/controls/shared-base`.

## How sensitive are the results to the type of address change?

These tests use the recommended conservative policy on ordinary aircraft.
They suppress all flight identifiers on the artificial aliases unless
specified otherwise. Some groups informed the matching rules. Several
experiments use the same aircraft or the same dates. Keep their results
separate and use the [outside-range test](#test-outside-the-training-address-range)
for a comparison on a population withheld from development.

### More aircraft without LADD

Starting with an exclusion list of 166,443 aircraft from earlier selections,
we used the remaining eligible non-LADD histories. We shuffled the active
and low-activity groups separately and split them into five and six
batches. These are the same activity definitions and masks as the main
tests. The saved lists and exclusions are in `controls/challenge`.
The table gives correct over assigned. Removing a history affects
both the number of matches and the risk of a wrong answer.

| History | Cases | All present | 10% removed | 25% removed | 50% removed | Wrong with all absent |
|---|---:|---:|---:|---:|---:|---:|
| Active | 7,993 | 3,576 / 3,581 (99.86%) | 3,219 / 3,227 (99.75%) | 2,703 / 2,715 (99.56%) | 1,806 / 1,826 (98.90%) | 36 |
| Low activity | 11,116 | 335 / 338 (99.11%) | 307 / 310 (99.03%) | 252 / 256 (98.44%) | 179 / 183 (97.81%) | 4 |

The active test falls below 99% when half the histories are missing.
In that condition there were 18 substitutions among 3,998 missing
aircraft. The real proportion of missing counterparts is unknown.

### Long gaps and single flights

`stress_masks.py` chooses one case per eligible aircraft in categories
A1, A2, A3 and A7 after applying the saved exclusions.

* **Long gap** hides everything before or after the longest ground
  interval of at least two weeks with ten or more flights on each side.
  The assignment of a side depends only on a seeded hash. The test uses
  3,372 aircraft split into seven batches.
* **Single flight** hides one flight on each remaining history with at
  least two flights. It selects a prefix, suffix or interior position.
  Two-flight histories can only supply end positions. We keep short and
  active histories separate. Here active means at least 20 flights.
* **Single flight with no counterpart** keeps the 3,909 remaining
  aircraft seen just once for the absence test below.

| History | Cases | All present | 25% removed | Wrong with all absent |
|---|---:|---:|---:|---:|
| Long gap | 3,372 | 64 / 65 (98.46%) | 43 / 44 (97.73%) | 5 |
| Single flight, short history | 2,200 | 5 / 6 (83.33%) | 4 / 5 (80.00%) | 1 |
| Single flight, active history | 531 | 5 / 5 (100.00%) | 4 / 4 (100.00%) | 0 |

Of 49 catalogue addresses with exactly one flight, the solver accepted
31. Eight used a registration and 16 came from sequences. The other
seven used history and point to six ordinary addresses. None of the
seven has a comparable reference. Four lacked even a shared callsign.
These are worth reviewing individually. Only 11 matches in the two
single-flight controls had an available counterpart in the full run,
far too few to establish 99% precision for this type of match.

### One flight between two ordinary flights

Six of the seven single-flight history assignments fit between two
ordinary flights that would otherwise leave a gap between airports.
We replayed this situation on 5,349 other aircraft with one eligible
leg hidden on each. Selection used the category, length of history,
gaps on each side, duration and reuse of the route and service number.
The tests exclude development addresses and the original lookup targets.

| Condition | Assigned | Correct | Assigned among 920 closer LADD cases |
|---|---:|---:|---:|
| All sources available | 1,604 | 1,604 | 476 |
| All available, flight IDs on aliases hidden | 1,128 | 1,128 | 451 |
| Half the sources removed | 802 | 802 | 235 |
| All removed | 0 | 0 | 0 |

No wrong address was selected, including when the source was missing.
These trials deliberately hide flights that would complete a known
connection at both airports. They cannot establish the precision of
other single-flight assignments. The seventh case depends on the
[scheduled service check](../../outputs/pia/extended-study/controls/one-flight/README.md#one-bit-address-changes).
The local [replay folder](../../outputs/pia/extended-study/controls/one-flight/README.md)
documents selection, results and exclusions.

### Patterns with one or more aliases per aircraft

For a test closer to the schedules behind the history matches,
`pattern_masks.py` takes the order of address changes on 80 timelines
from an earlier solver. Each timeline had at least one history match
without a shared callsign, registration candidate or supporting alias.
We mapped each to eight other aircraft, preserving the number of
hidden flights and the order of address changes. No proposed identity
becomes a label for the new tests. The templates depend on a prior
selection of successfully matched cases and can favor easier schedules.

A second test examines busy aircraft with over 1,400 flights. Its three
groups hide 3–7 short blocks under one alias, alternate short blocks
between two aliases or hide one run of 1–50 flights. The block positions
were chosen without using the airports or routes. In both tests an
aircraft can contribute several aliases. The denominators count aliases.

| History | Cases | All present | 25% removed | Wrong with all absent |
|---|---:|---:|---:|---:|
| Order of address changes | 1,704 | 1,001 / 1,001 (100.00%) | 760 / 761 (99.87%) | 4 |
| Busy aircraft | 812 | 389 / 390 (99.74%) | 299 / 300 (99.67%) | 3 |

### Using another alias on the same aircraft

A [search for additional connections](../../outputs/pia/extended-study/review/population/updates/restrictions/timing/alternatives/connections/README.md)
found ten possible subject and aircraft pairs on eight unresolved
addresses. Require a unique answer, a shared route, a strong
connection to another alias and agreement with the full timeline.
No catalogue answer passed. The same test found 55 correct additions
and no errors in the original schedule test with histories available.
When all ordinary source flights were missing, none qualified.

We also [generated new changes of address](../../outputs/pia/extended-study/review/population/updates/restrictions/timing/alternatives/connections/patterns/README.md)
on 1,600 other aircraft. Of 3,600 synthetic aliases, 890 lost
their remaining ordinary source histories. The solver identified
1,260, of which 1,255 were correct. A different registration on
the same aircraft accounts for two of the five errors. The proposed
connection rule supplied 100 correct additions with no observed
errors. These were generated schedules, often with multiple aliases
for one source. They establish neither the number nor the accuracy
of any additions on real PIAs.

### Replaying the proposed aircraft’s own schedule

We also took the 80 timelines from the recommended lookup list and
applied their address changes to **ordinary flights only** of the
proposed aircraft. The test keeps the number of hidden flights in
each run, scales down the intervening ordinary runs and leaves at
least one flight in each. This was possible for 52 of the 80 aircraft.
The model was refitted without those aircraft.

Among 144 artificial aliases, 71 were resolved and all 71 agreed
with their source addresses. Of 75 following a history match without
a shared callsign, registration or supporting alias, this included 33
of 52 with one block and 19 of 23 with multiple blocks. The remaining
19 matches came from other aliases on the same schedules.

With 10%, 25% and 50% of the ordinary counterparts removed, the
solver gave 62, 52 and 41 answers, respectively. All were correct.
It abstained throughout with every counterpart removed. The schedules
were selected using previous assignments. This checks whether a
pattern can be recovered on the proposed aircraft’s routes. It cannot
establish that the original assignment was right.

```bash
.venv/bin/python scripts/pia/masked_benchmark.py \
    --prepared "$prepared" --selection "$ctl/verified/refit/paired.parquet" \
    --patterns --seed 182948 --check-absence --missing-percent 10 25 50 \
    --history-model "$ctl/holdout/model.txt" --signatures "$measurements" \
    --trace-root "$traces" --profile-cache "$out/daily_profiles.parquet" \
    --aircraft-register "$register" --use-register \
    --altitudes "$measurements/altitudes.parquet" \
    --lower-altitudes "$measurements/lower_altitudes.parquet" \
    --conservative --reject-registration-conflicts > "$ctl/paired-replay.json"
```

### Removing every ordinary flight

`validate_absence.py` takes each aircraft's **entire** flight history
as its anonymous alias. There are no other flights of that address left
to find. Compare this with `--check-absence`, which keeps the usual
partial masks and removes the remaining ordinary histories. Both tests
can still have other aircraft in the same fleet, users of a shared
flight number or another registration of the same aircraft. Count any
returned address as a substitute.

The table counts substitutes. Results use the conservative registration
filter. The two rightmost columns test the same histories.

| Histories | Addresses | No flight IDs | Service IDs retained |
|---|---:|---:|---:|
| Active, LADD | 1,200 | 7 | 8 |
| Short mask group, LADD | 1,200 | 3 | 5 |
| Low activity, LADD | 440 | 2 | 2 |
| Active, no LADD | 1,700 | 3 | 3 |
| Low activity, no LADD | 1,200 | 8 | 12 |
| Main groups | 5,740 | 23 | 30 |
| One flight only, separate test | 3,909 | 11 | — |

### Repeating these tests

The local study stores aggregate reports under `controls/verified`.
The saved selections and the seeds below specify the exact masks.
Run each test separately and pool disjoint selections within the
same experiment. Use separate output paths when making new selections.
Some commands here can take hours for the full archive.

```bash
test_dir="$out/extra-tests"
mkdir -p "$test_dir"
common=(
    --prepared "$prepared" --trace-root "$traces"
    --profile-cache "$out/daily_profiles.parquet"
    --history-model models/pia/history.txt --signatures "$measurements"
    --altitudes "$measurements/altitudes.parquet"
    --lower-altitudes "$measurements/lower_altitudes.parquet"
    --aircraft-register "$register" --use-register
    --conservative --reject-registration-conflicts --check-absence
)
run_pia_case() {
    local name="$1" selection="$2" seed="$3"
    shift 3
    .venv/bin/python scripts/pia/masked_benchmark.py \
        "${common[@]}" --selection "$selection" --seed "$seed" \
        --exclude "$exclude" "$@" > "$test_dir/$name.json"
    cases+=(--pool "$selection" "$test_dir/$name.json")
}
pool_pia_cases() {
    .venv/bin/python scripts/pia/masked_benchmark.py \
        --exclude "$exclude" "${cases[@]}" > "$test_dir/$1.json"
    cases=()
}

exclude="$ctl/challenge/exclusions.parquet"
cases=()
for i in {0..4}; do
    run_pia_case "active_$i" "$ctl/challenge/active_$i.parquet" \
        "$((297310+i))" --non-ladd --missing-percent 10 25 50
done
pool_pia_cases active
for i in {0..5}; do
    run_pia_case "brief_$i" "$ctl/challenge/brief_$i.parquet" \
        "$((297320+i))" --non-ladd --low-activity --missing-percent 10 25 50
done
pool_pia_cases brief

exclude="$ctl/development.parquet"
masks="$test_dir/stress"
.venv/bin/python scripts/pia/stress_masks.py \
    --prepared "$prepared" --exclude "$ctl/stress/exclude.parquet" \
    --output "$masks"
for i in {0..6}; do
    run_pia_case "gap$i" "$masks/gap$i.parquet" "$((731126+i))" \
        --patterns --missing-percent 25
done
pool_pia_cases gap
run_pia_case one_short "$masks/short.parquet" 831331 --patterns --missing-percent 25
run_pia_case one_active "$masks/active.parquet" 831332 --patterns --missing-percent 25
cases=()

.venv/bin/python scripts/pia/pattern_masks.py \
    --prepared "$prepared" --results "$out/final887" \
    --exclude "$ctl/development.parquet" "$ctl/extended-targets.parquet" \
    --output "$test_dir/pattern"
for i in {0..3}; do
    run_pia_case "pattern$i" "$test_dir/pattern/run$i.parquet" \
        "$((954173+i))" --patterns --missing-percent 25
done
pool_pia_cases pattern
for i in {0..2}; do
    run_pia_case "busy$i" "$ctl/verified/dense/run$i.parquet" \
        "$((846713+i))" --patterns --missing-percent 10 25 50
done
pool_pia_cases busy

check_absent_history() {
    local name="$1" selection="$2" omitted="$3"
    shift 3
    .venv/bin/python scripts/pia/validate_absence.py \
        --study "$out" --selection "$selection" --exclude "$omitted" \
        --trace-root "$traces" --profile-cache "$out/daily_profiles.parquet" \
        --aircraft-register "$register" "$@" > "$test_dir/$name.json"
}
check_absent_history absent "$masks/absent.parquet" "$ctl/stress/exclude.parquet"
for group in test_active test_short test_low test_free test_free_low; do
    check_absent_history "$group" "$ctl/$group.parquet" "$exclude"
    check_absent_history "$group-service" "$ctl/$group.parquet" "$exclude" --keep-services
done
```
