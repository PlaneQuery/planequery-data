# Dated runs and changes to the inputs

[Validation guide](validation.md) · [Run locally](../../src/pia/pia.md#run-locally) · [Ordinary aircraft](controls.md)

Set `ctl="$out/controls"` once the study paths and `solve_pia_study` are defined.

These are retrospective experiments on the original extended study
in `final`. In particular the 534 original lookups are the correct
denominator for the repeated searches on those fixed pairs. The
[revised list](../../src/pia/pia.md#changes-since-the-previous-study)
retains 533. See the [input comparisons](study.md#which-inputs-matter)
for the revised runs. The [current lookup comparison](#changes-on-the-current-lookup-list)
uses the recorded weights and both historical and later inputs.
The [missing-day comparison](#when-the-whole-feed-is-missing)
below tests the updated sequence rule separately.

## Changes on the current lookup list

The [comparison of flight dates](../../outputs/pia/extended-study/review/population/updates/README.md)
uses the [same source](../../outputs/pia/extended-study/current/replay/README.md#restore-the-earlier-solver)
and weights in all runs. This is the version just before the check
for consecutive aliases at a change of registration. That check
did not change any assignment on the complete data. Start with the
August 26, 2026 inputs. Extend the PIA flights, ordinary flights
or both to the October 24 cutoff, keeping the August profiles and
other observations. Then change the remaining inputs to October.
This separates the effect of the two flight populations from that
of the register, filings and measurements.

| Compared with August | Lookup count | Added | Withheld |
|---|---:|---:|---:|
| August 26 | 475 | 0 | 0 |
| Extend only ordinary flights | 479 | 7 | 3 |
| Extend only PIA flights | 483 | 13 | 5 |
| Extend both sets of flights | 517 | 44 | 2 |
| Also update supporting data to October 24 | 533 | 60 | 2 |
| All local inputs | 533 | 61 | 3 |

None of the seven additions from ordinary flights alone overlapped
the 13 from PIA flights alone. Extending both supplied **24 more**
and updating the other inputs supplied another **16**. No earlier
lookup changed target. The 60 additions at the October cutoff identify
33 ordinary addresses. Twenty-three came without any new flight on
the alias itself. Of 218 catalogue addresses observed at least two
years before the last flight date, 46 remain unresolved in the full
study. They account for 4,269 of the 6,187 unresolved flights.

### Which dates should supply equipment measurements?

The [equipment check](../../outputs/pia/extended-study/review/population/updates/equipment/README.md)
keeps flights and other evidence fixed. It varies the dates feeding
the categorical equipment profile and peak measurements. Six tests
omit the first through sixth selected date for every aircraft in
chronological order. Six more reverse the selection, use the first or
last three, use the lower six of up to twelve long dates, distribute
dates across the calendar or use up to twelve.

Of 533 current lookups, 473 survived all twelve choices. None of
the variants changed a target or added an answer. Using twelve days
where possible dropped 15 answers. Omitting one of the six dates
dropped 53 distinct answers across the six tests. Of these 53, 47
were additions over the earlier solver. Two have usable references.
Only changing the profiles on the PIA side caused 48 withdrawals
across the six tests, and only changing ordinary profiles caused
13. Eight were in both sets. The separate run without these profiles
retained 424. Other equipment measurements remain available.

The [individual omissions](../../outputs/pia/extended-study/review/population/updates/equipment/individual-days.md)
use one profile at a time. For the 88 dates selected from affected
groups, 31 omissions withdrew a total of 74 distinct assignments.
In 55 of the 74, a withdrawal occurred when neither address in the
proposed pair had changed its profile. Only 51 of the 74 also had
a withdrawal in the simultaneous test.

Removing [each of the 9,827 requests](../../outputs/pia/extended-study/review/population/updates/equipment/every/README.md)
in turn found two more affected aliases, for **76 distinct losses**
across the individual tests. The 76 include all 53 affected by
deleting the same date position on every aircraft. Seventy were new
over the earlier solver. Fifty-nine lost an answer after at least
one change to a third aircraft. The other 457 always retained their
target, including the one that differed from a usable reference.
None of the individual omissions added an answer or changed a target.
Just one of the 9,827 omissions brought the full list below 70%
coverage, reducing it to 488. Of the [519 timelines stable under
the updates](#additional-days-on-the-current-solver), 446 survived
every single omission. Combining the tests in this way retains
36,846 original flight rows before checking for rebroadcasts.

One omission accounts for 45 losses under a single proposed
ordinary address. Changing just the recorded peak speed from about
611 to 299 knots had the same result. The solver excludes an option
from a sequence when the equipment adjustment is below −1. With the
speed change alone, the adjustment fell to −1.18. Hiding that speed
allowed the sequence search to recover the entire group. Changing
only the altitude preserved all lookups. The [intervention](../../outputs/pia/extended-study/review/population/updates/equipment/peaks/README.md)
cannot establish which address was correct.

A check for low peaks compared the sampled maximum to speed
estimates from longer flights. It flagged no original profile
on either side. Hiding the suspect speed changed no assignments
in the [38 comparisons with known sources](../../outputs/pia/extended-study/review/population/updates/equipment/peaks/README.md#test-with-hidden-addresses)
using their original samples. After deleting dates, it restored
one correct answer in two versions of the same schedule.

A [comparison within each recording](../../outputs/pia/extended-study/review/population/updates/equipment/intervals/README.md)
kept the original 9,827 samples. Using just observations within
the recorded flights changed 465 equipment profiles and preserved
all lookup targets. Requiring direct ADS-B reports removed 108
profiles. Two catalogue matches covering 76 flights depended on
a single ordinary aircraft's profile and fell out. No assignment
changed to another address.

For the [two return-trip assignments](../../outputs/pia/extended-study/review/population/updates/equipment/intervals/returns/README.md)
we repeated the comparison on dates that shared no recorded
flights with the original equipment samples. Both passed. Only
one of 133,230 eligible ordinary histories ended with the reverse
trip. Among deliberately favorable tests on other aircraft, 2,452
connections between different addresses passed both blocks of
flights when we assumed a qualifying certificate. None passed
with the actual dates. All 2,452 required hiding later ordinary
flights. The two real assignments have no independent labels.

### Would measuring more aircraft change the answer?

[Sampling every profile the solver consulted](../../outputs/pia/extended-study/review/population/updates/equipment/competitors/README.md)
expanded the input from 1,792 to 14,242 profiles using 81,044
daily measurements. The first-ranked history candidate
changed for 32 aliases. Fifteen changed their proposed address or
reason after all rules. Each of the 553 exported answers, including
533 in the catalogue, stayed the same. Candidates affected by the
extra measurements scored at most 6.28 after the adjustment.

### When does a change in equipment data indicate an error?

On [ordinary service flights](../../outputs/pia/extended-study/review/population/updates/equipment/service/README.md)
we required the same answer under all six single-date omissions.
The longer test with all remaining ordinary flights identified
one of 26 errors this way. It removed nine correct answers.
Without the remaining flights it removed five correct answers
and identified none of the 29 errors. The shorter test with
histories present would have removed 20 correct answers without
catching any of 23 errors.

In [repeated schedule tests](../../outputs/pia/extended-study/review/population/updates/equipment/schedules/README.md),
the current version got 2,471 of 2,472 assignments right on 3,767
cases with other flights available. Requiring agreement after all
six omissions would retain the error and lose 21 correct answers.
After withholding all other flights of the sources, the solver got
567 of 576 assignments right. Eight of the nine errors would pass
the same check. We keep these comparisons as diagnostics.

### How does the restriction flag affect a match?

The solver uses the LADD flag when an ordinary flight reports it.
[Removing all flags](../../outputs/pia/extended-study/review/population/updates/restrictions/README.md)
cost 92 catalogue lookups including 12 reference agreements. Requiring
observations on two departure dates lost a reference agreement
covering 253 flights. The ordinary aircraft had both its flights
on a single day. Local [metadata](../../outputs/pia/extended-study/review/population/updates/restrictions/metadata/README.md)
supplied flags for another 18 addresses with no change in the answers.

In 3,767 schedule tests with the available histories, clearing the
flags withdrew 166 correct results, added eight right and one wrong,
and switched one wrong target to the right one. Applying an [age
limit](../../outputs/pia/extended-study/review/population/updates/restrictions/timing/README.md)
to the flag would have caught the same error in its original group.
It caught none in other groups. No current catalogue lookup relying
on the history rules met that timing condition.

### Additional days on the current solver

With the [five additional dates](#additional-local-flights) and
profiles sampled again, the current solver assigns 529 catalogue
addresses and 550 of the 780 addresses that either belong to the
catalogue or have recorded flights. The 529 are all earlier matches.
The four withdrawn lookups cover 56 earlier flights. None has a
usable reference. With the earlier profiles fixed, one of those four
survives. Counting six more addresses with earlier signals but no
observed flights puts the result at **550/786 (69.97%)**. Keep the
same population definition when comparing two solvers.

The [November observation check](../../outputs/pia/extended-study/review/population/updates/november/README.md)
adds the separate November 8 radio measurements and revisits the
eight filing dates with additional matching queries. Radio evidence
costs another sequence match with 13 earlier flights. The filing
update adds a route-based registration to one history match covering
33 earlier flights. The target stays the same. The final **528 of
741** (71.26%) all agree with the current lookup list and 519 have
compatible intervals. The five withdrawals include no lookups with
usable references. This test retains the original models, register
and type comparisons. Eleven days after October 27 still lack flights.

The [per-address comparison](../../outputs/pia/extended-study/current/review/stability/README.md)
contains all 30 tests in this section and the initial input replays.
It checks the target, method and interval flag separately for every
current assignment. Among 177 new assignments compared to the older
solver, 125 retained the same target under all 12 choices of profile
dates. Among the 354 assignments unchanged from the older solver, 346
did so. The two groups include 18 and 202 available references,
respectively. The difference in sensitivity does not quantify the
risk of a wrong answer.

The [timelines retained after all updates](../../outputs/pia/extended-study/current/review/stability/updates/timelines.csv)
cover **519 of 741** (70.04%). They match 332 ordinary addresses
and account for 37,905 flight rows after the rebroadcast check.
All 519 keep the same target, compatible intervals and the same
number of registered serials across four later updates, both with
fixed and with refreshed profiles. This [additional selection](../../outputs/pia/extended-study/current/review/stability/README.md#which-timelines-stay-compatible-after-the-updates)
has 212 agreements in 213 usable comparisons. The other 306 have
no usable reference. Stability under these changes cannot verify
accuracy.

## How to read the historical checks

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

## Removing evaluation aircraft from training

Even when no evaluation aircraft supplies a synthetic training label, it
can still occur as a competing history in a training pair. To measure the
effect, we fitted the same models while excluding entire aircraft from
both sides of the comparison. The full candidate population returned at
prediction time.

We excluded all five main test cohorts and the service and registration
change cohorts. We also excluded all 358 distinct ordinary addresses in
the full, identity and lookup exports, **including** outside the catalogue.
There are 233 distinct reference targets, including every alternative in
conflicting labels. Their union with the 358 predicted targets gives
384 addresses. The full exclusion list has 8,777 distinct aircraft and
removes 11 of the original 18,193 training histories. None of those 11
was a reference target. The exclusion uses earlier predictions, so the
experiment is a sensitivity check. Keep the bundled model for the main
comparison.

The stored roster is `controls/holdout/subjects.parquet`. To reconstruct
it for the same study, start with the full result. Save the new selection
separately if the inputs have changed.

```bash
PYTHONPATH=.:src .venv/bin/python - "$out" <<'PY'
import sys
from pathlib import Path

import polars as pl

from pia.registration_days import transmitted_registrations
from scripts.pia.evaluate_local import _reference_groups

root = Path(sys.argv[1])
folder = root / "final"
signals = root / "tracked-signals"
data = pl.read_csv(folder / "diagnostics.csv", infer_schema_length=None)
flights = pl.read_parquet(root / "flight/prepared/pia.parquet")
observations = pl.read_parquet(signals / "callsigns.parquet")
catalogue = set(data.filter("in_catalogue")["pia_icao"])
flown = set(flights["icao"])
excluded = catalogue | flown
labels, conflicts = _reference_groups(
    data, catalogue, pl.read_parquet(signals / "registrations.parquet"),
    flown, excluded,
    transmissions=transmitted_registrations(flights, observations, catalogue, excluded),
)
holdout = set(labels.values()).union(*conflicts.values())
for name in ("accepted", "identities", "uncontested"):
    rows = pl.read_csv(folder / f"{name}.csv", infer_schema_length=None)
    holdout.update(rows["predicted_icao"])
destination = root / "controls/holdout"
destination.mkdir(mode=0o700, exist_ok=True)
pl.DataFrame({"icao": sorted(holdout)}).write_parquet(destination / "subjects.parquet")
PY

.venv/bin/python scripts/pia/train_history.py \
    --prepared "$prepared" --selection "$ctl/train.parquet" \
    --rounds 1 --include-mixed-categories --signatures "$measurements" \
    --exclude "$ctl"/test_*.parquet "$ctl/transfers.parquet" \
        "$ctl/services.parquet" "$ctl/holdout/subjects.parquet" \
    --output "$ctl/holdout/model.txt"
solve_pia_study --history-model "$ctl/holdout/model.txt" \
    --skip-sensitivity --output "$out/ablation/holdout"
```

Repeat the five [main controls](controls.md#hidden-histories) with
`--history-model "$ctl/holdout/model.txt"`, saving reports separately.
The original cohorts, seeds and masks must stay fixed. Removing aircraft
from training can change which remaining aircraft receive each mask.

One refit using the complete training selection reproduced the bundled
weights byte for byte. For a second comparison we kept that selection
and omitted `--include-mixed-categories` from the full training command.
These runs change the training data only. The table uses the same
lookup policy on the same catalogue. “Changed” counts a different answer
for a lookup that both runs made.

| Training | Lookups | Same | Changed | Added | Withheld | Reference agreement |
|---|---:|---:|---:|---:|---:|---:|
| Bundled | 534 | 534 | 0 | 0 | 0 | 219 / 220 |
| Exclude evaluation aircraft | 524 | 524 | 0 | 0 | 10 | 218 / 219 |
| Exclude mixed-category masks | 526 | 526 | 0 | 0 | 8 | 219 / 220 |

For the controls, each entry shows correct / assigned and precision.
The three reserved groups are also in the first five. The models use
the same cases and the same missing-aircraft sets in both columns.

| Controls | Histories | Bundled | Exclude evaluation aircraft |
|---|---|---:|---:|
| All five | All present | 2,565 / 2,566 (99.96%) | 2,565 / 2,568 (99.88%) |
| All five | 10% absent | 2,316 / 2,317 (99.96%) | 2,316 / 2,319 (99.87%) |
| All five | 25% absent | 1,936 / 1,938 (99.90%) | 1,930 / 1,934 (99.79%) |
| All five | 50% absent | 1,273 / 1,279 (99.53%) | 1,265 / 1,274 (99.29%) |
| Three reserved groups | All present | 1,276 / 1,276 (100.00%) | 1,268 / 1,270 (99.84%) |
| Three reserved groups | 10% absent | 1,152 / 1,152 (100.00%) | 1,147 / 1,149 (99.83%) |
| Three reserved groups | 25% absent | 955 / 956 (99.90%) | 949 / 952 (99.68%) |
| Three reserved groups | 50% absent | 618 / 621 (99.52%) | 614 / 620 (99.03%) |

### Which lookups survive retraining?

The exclusion run withheld ten catalogue lookups on ten different ordinary
addresses covering 899 flight rows. It did not switch a target. All ten
catalogue lookups whose ordinary addresses were in the original training
selection survived. The refit can still affect other aircraft because
reshuffling changes which flights are hidden in the training examples.
Only one of the ten withheld lookups has a usable reference. It agrees
with the original choice.

Removing mixed-category masks had a different effect. Together, these two
variants kept 520 of the original 534 answers (70.18% of the catalogue).
They dropped four of the same answers. This describes sensitivity to
training choices.

We inspected the first exclusion run, then fixed four more seeds and
two comparisons before fitting those models. The first comparison asks
whether all five refits agree with the original lookup. The second allows
one abstention. Neither permits a different target. The refits share
training data, thresholds and flight histories. A mistake that depends on
any of these inputs can survive every refit.

The five runs returned 524, 518, 523, 526 and 519 lookups. Every
answer matched the original. They withheld 23 distinct addresses.
For two of these all five abstained. Each run retained the one
reference disagreement. Requiring agreement across refits would
drop a reference match and move coverage below 70% of the catalogue.
We therefore report repeatability as a review aid. The last column
uses the same expanded set of references as the original study.

| Required agreement | Catalogue | With flights | Flight rows | Retained additions | Reference agreement |
|---|---:|---:|---:|---:|---:|
| Original lookup | 534 (72.06%) | 80.42% | 39,031 | 177 / 177 | 219 / 220 |
| At least four of five | 516 (69.64%) | 77.71% | 37,587 | 166 / 177 | 218 / 219 |
| All five | 511 (68.96%) | 76.96% | 37,335 | 162 / 177 | 218 / 219 |

To repeat this check, use the same flights, inputs, policy and withheld
aircraft for all five runs. `audit_refits.py` rejects duplicate weights,
changed flight counts and changes in recorded input settings. Use the
same paths throughout, and keep the underlying files unchanged.

```bash
runs=()
for seed in 429871 529871 629871 729871 829871; do
    weights="$ctl/holdout/seed-$seed.txt"
    if [[ "$seed" == 429871 ]]; then
        weights="$ctl/holdout/model.txt"
    else
        .venv/bin/python scripts/pia/train_history.py \
            --prepared "$prepared" --selection "$ctl/train.parquet" \
            --rounds 1 --seed "$seed" --include-mixed-categories \
            --signatures "$measurements" --output "$weights" \
            --exclude "$ctl"/test_*.parquet "$ctl/transfers.parquet" \
                "$ctl/services.parquet" "$ctl/holdout/subjects.parquet"
    fi
    run="$out/ablation/seed-$seed"
    solve_pia_study --history-model "$weights" --skip-sensitivity --output "$run"
    runs+=("$run")
done
.venv/bin/python scripts/pia/audit_refits.py \
    --baseline "$out/final" --runs "${runs[@]}" --output "$out/retraining"
```

`refits.csv` lists the original catalogue lookups. Join on both
`pia_icao` and `baseline_icao` (the `predicted_icao` from `uncontested.csv`).
`same`, `abstained` and `different` count the outcomes in the five other
runs. These columns can guide a review without promoting an alternative.

### Does agreement across fits remove errors?

We also tested the two agreement requirements on masked ordinary aircraft.
These tests have a known answer. We reused the original masks and selected
the same aircraft for removal at each missing-history rate. Each model
obtained its own equipment samples. The baseline had to reproduce the
original correct and incorrect counts for each cohort and removal rate.
For the five main cohorts we separately checked that the first refit
reproduced its own benchmark.

Entries show correct over assigned. In the rows with all counterparts
absent, every assignment is wrong. The last column counts how often an
original assignment got a different target in any refit. An abstention
alone does not count as a switch.

| Population | Histories withheld | Original | At least four | All five | Changed at least once |
|---|---:|---:|---:|---:|---:|
| Main | 0% | 2,565 / 2,566 | 2,514 / 2,515 | 2,464 / 2,465 | 0 |
| Main | 10% | 2,316 / 2,317 | 2,270 / 2,271 | 2,223 / 2,224 | 0 |
| Main | 25% | 1,936 / 1,938 | 1,895 / 1,897 | 1,852 / 1,853 | 0 |
| Main | 50% | 1,273 / 1,279 | 1,246 / 1,252 | 1,215 / 1,220 | 0 |
| Main | 100% | 11 wrong | 11 wrong | 10 wrong | 0 |
| Other range | 0% | 3,699 / 3,705 | 3,650 / 3,656 | 3,601 / 3,606 | 0 |
| Other range | 10% | 3,317 / 3,323 | 3,277 / 3,283 | 3,229 / 3,234 | 0 |
| Other range | 25% | 2,764 / 2,773 | 2,732 / 2,740 | 2,689 / 2,696 | 0 |
| Other range | 50% | 1,841 / 1,851 | 1,819 / 1,827 | 1,790 / 1,797 | 0 |
| Other range | 100% | 21 wrong | 18 wrong | 16 wrong | 0 |

With all histories available, requiring all five refits would discard
101 correct main assignments and retain the one error. In the other
range it would discard 98 correct assignments and remove one of six
errors. When all ordinary counterparts were absent, even agreement
across all five retained 10 of 11 and 16 of 21 false matches. The
models share inputs and much of their training data. These results
give little reason to use refit agreement as a proxy for correctness
or as an extra requirement for accepting a lookup.

Use the saved original selections and individual reports for these
comparisons. Do not use pooled reports as inputs. The commands below
use the [local control directories](controls.md), including the copy
of the [other address range](controls.md#test-outside-the-training-address-range)
in `controls/range-test/study`. For a fresh study, substitute the paths
where you saved the original reports.

```bash
check_pia_refits() {
    local name="$1" input="$2" reports="$3" selections="$4" mask
    shift 4
    for mask in "$@"; do
        .venv/bin/python scripts/pia/validate_refits.py \
            --study "$input" --trace-root "$traces" \
            --aircraft-register "$register" \
            --profile-cache "$ctl/holdout/${name}_profiles.parquet" \
            --selection "$selections/$mask.parquet" \
            --benchmark "$reports/$mask.json" \
            --refits "$ctl/holdout/model.txt" \
                "$ctl/holdout"/seed-{529871,629871,729871,829871}.txt \
            > "$results/$name-$mask.json"
    done
}
results="$out/replayed-refits"
mkdir -p "$results"
check_pia_refits main "$out" "$ctl/verified/main" "$ctl" \
    test_low test_free test_free_low test_active test_short
range="$ctl/range-test"
check_pia_refits range "$range/study" "$range/independent" "$range" \
    ladd regular{0..3}
```

## Date-limited replays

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

### Checking predictions against later registrations

Run `validate_temporal.py` with `--selection accepted`,
`--selection uncontested` and `--selection uncontested_timelines`.
Use a separate output path for each selection. The local reports are
named `temporal1148-<selection>.json`. The last selection requires
`timeline_compatible=true` using only what was known at each cutoff.

Entries show agreements over assigned addresses, followed by the
number of eligible addresses. The lead time is measured from the
first eligible assignment to the first observed registration.

| First prediction | Full | Lookup list | Compatible timelines |
|---|---:|---:|---:|
| Any lead time | 35 / 35 of 84 | 34 / 34 of 84 | 34 / 34 of 84 |
| Later direct filing available | 23 / 23 of 45 | 22 / 22 of 45 | 22 / 22 of 45 |
| Ordinary address outside the training set | 35 / 35 of 84 | 34 / 34 of 84 | 34 / 34 of 84 |
| At least 7 days | 34 / 34 of 81 | 33 / 33 of 81 | 33 / 33 of 81 |
| At least 30 days | 31 / 31 of 68 | 30 / 30 of 68 | 30 / 30 of 68 |
| At least 90 days | 27 / 27 of 50 | 25 / 25 of 50 | 25 / 25 of 50 |

The lookup result of 34 / 34 has a one-sided 95% lower
limit of 91.57% under independent binomial sampling.
The comparison excludes 5 aliases with conflicting subsequent
registrations. A later registration can come from the same aircraft
under different circumstances. These cases also select for aircraft
that eventually reveal a registration.

We separately checked the earliest assignment even when the alias
never acquired a usable label. Later flight conflicts can indicate
a wrong match, a change of registration or an inaccurate time interval.

| Follow-up of previously unlabelled aliases | Full | Lookup list | Compatible timelines |
|---|---:|---:|---:|
| Received an answer | 314 | 311 | 309 |
| Never revealed a registration | 276 | 274 | 272 |
| Changed answer while unlabelled | 0 | 0 | 0 |
| Both addresses flew again | 96 | 97 | 96 |
| Later flights overlapped | 0 | 1 | 0 |
| Later overlap of at least 30 minutes | 0 | 1 | 0 |

Of the 311 early lookup assignments, the final lookup file retained
308 with the same answer, restricted two to a shorter period outside
the lookup file and withheld one due to a registration conflict.

In the one apparent overlap, a five-hour ordinary flight fell inside
a 26.5-hour interval recorded for the alias. There were 998 direct
ordinary position reports and no direct alias positions during those
five hours. The next alias position was about 2.3 km from the last
ordinary position, 85 minutes later. A gap in the reports could
explain the overlap. The case remains excluded from the timeline
selection and has no independent registration check.

### What happened to earlier weak proposals?

At 24 cutoffs the solver used the same weights, no filings and no
previous predictions. We followed 347 aliases that received a weak
proposal with flights, no prior lookup and no registration yet known.
We count each alias at its first such cutoff, excluding the last
cutoff. The leading candidate was a rejected suggestion.

* **45** later had one unambiguous registration. Only **10** first
  suggestions agreed. Even choosing the best result in hindsight
  from all weak suggestions before a registration or an accepted
  lookup would give just 15 agreements. Three other aliases later
  had conflicting registrations.
* The solver eventually gave 175 of the 347 aliases an answer.
  Only 45 of those answers repeated the first weak suggestion.
  The 34 with comparable registrations all agreed. Eleven received
  a lookup before the registration appeared. For the other 23 the
  registration could already have been known.
* Of 215 aliases with a year or more left in the flight window,
  112 received a later lookup. Only 32 of those matched the initial
  weak proposal.

The following comparisons start with all aliases with a flight at the
earlier cutoff and follow those same aliases to October 23, 2026.
They include cases that could already have a registration. Each row
uses exactly the same no-filing configuration at both dates.

| Earlier cutoff | Flown by then | Lookups then | Lookups in October | Weak then | Weak cases with October answers | Same candidate as before |
|---|---:|---:|---:|---:|---:|---:|
| December 2024 | 249 | 103 | 163 | 110 | 40 | 14 |
| June 2025 | 373 | 178 | 263 | 135 | 53 | 19 |
| December 2025 | 488 | 244 | 336 | 178 | 70 | 26 |
| June 2026 | 623 | 379 | 418 | 175 | 25 | 10 |
| August 2026 | 663 | 409 | 436 | 183 | 18 | 6 |

For example, after two years of flights the December 2025 group had
244 lookups. Another ten months added 97, lost five and brought the
total to 336. This illustrates why more history helps. The cohorts
overlap, new aliases enter throughout the study and later answers
can be wrong. These figures cannot predict the next ten months.
The comparisons and replay instructions are in the local study's
`review/history` directory.

## Holding the last day fixed

Longer lookbacks add ordinary aircraft and competitors as well as evidence.
We held the last landing date at October 23, 2026, withheld every filing
and used the same weights trained through 2024. We kept broadcast callsigns,
the register, altitude measurements and trace checks. The last two columns
track exactly the same 277 catalogue aliases that had flights in the
last three months. Numbers refer to `uncontested.csv`.

| Since | Catalogue aliases with flights | Assigned | Assigned of 277 | Coverage of 277 |
|---|---:|---:|---:|---:|
| 2026-07-24 | 277 | 39 | 39 | 14.08% |
| 2026-04-24 | 333 | 84 | 74 | 26.71% |
| 2025-10-24 | 430 | 175 | 117 | 42.24% |
| 2025-04-24 | 519 | 250 | 131 | 47.29% |
| 2024-10-24 | 597 | 314 | 140 | 50.54% |
| 2024-04-24 | 639 | 376 | 151 | 54.51% |
| 2024-01-01 | 664 | 436 | 160 | 57.76% |

The full history more than quadrupled the lookups for that fixed cohort.
Additional observations can also invalidate an earlier match. Across the
seven windows, 457 addresses received at least one answer. Of 393 with
answers in two or more windows, 392 kept the same target whenever assigned.
One changed after two intervening abstentions. Only 31 of the 277 received
a match in every window. Stability alone cannot establish correctness.

`audit_windows.py` compares accepted catalogue lookups, tracks differences
across intervening gaps and flags differences from the full solve separately.
It ignores rejected proposals. `windows.csv` has one row per alias assigned
at least once, including full-study assignments. To find claims to inspect,
filter either `changed_across_windows` or `differs_from_baseline`.
`windows.json` gives aggregate counts.

```bash
for window in 03m=2026-07-24 06m=2026-04-24 12m=2025-10-24 \
              18m=2025-04-24 24m=2024-10-24 30m=2024-04-24 34m=2024-01-01
do
    solve_pia_study --since "${window#*=}" --as-of 2026-10-23 \
        --history-model "$ctl/fit2024.txt" \
        --check-plans "$signals/registrations.parquet" --skip-sensitivity \
        --output "$out/lookback/${window%=*}"
done
.venv/bin/python scripts/pia/audit_windows.py \
    --baseline "$out/final" --runs "$out"/lookback/*m --output "$out/lookback-audit"
```

Both takeoff and landing must be inside the window. Measurements and
observations are date-filtered. `flight_cache` describes the full input.
Using `--since` without a mask or `--check-plans` allows direct registrations.
It rejects precomputed route matches and filing links because they may
rely on observations before the selected start.

### Latest one and two years with direct filings

Repeat the lookback with the current models and the register. Use
the direct filings and daily registration broadcasts available in
each window. Keep the end dates fixed. The [five searches](../../outputs/pia/extended-study/review/population/updates/history-length/README.md)
use the same prepared flight data as the 533 lookups. Each start
drops earlier flights and dated observations. All five searches
use the same trained weights. None uses registrations matched by
route, other filing links or aircraft type checks.

| First date | All 741 | With flights | Same 402 | Same 277 | Reference agreements |
|---|---:|---:|---:|---:|---:|
| Dec 22, 2025 | 186 | 181 / 402 | 181 | 133 | 136 / 136 |
| Dec 22, 2024 | 323 | 323 / 585 | 230 | 152 | 168 / 168 |
| Oct 24, 2025 | 204 | 200 / 430 | 196 | 138 | 142 / 142 |
| Oct 24, 2024 | 345 | 345 / 597 | 236 | 156 | 174 / 174 |
| Jan 1, 2024 | 487 | 487 / 664 | 275 | 181 | 215 / 215 |
| Jan 1, 2024 with all filing checks | 533 | 533 / 664 | 316 | 215 | 219 / 220 |

The December windows count back from December 22, 2026. The October
windows give 365 or 730 possible flight dates up to the last flight
on October 23, 2026. The other inputs can run later. The 402 have
a flight since December 22, 2025 and the 277 have one since July 24,
2026. Extending the December 2024 window back to January 2024 gave
the 402 another 47 answers and withdrew two. **Thirty of those 47
gains required no additional flight on that alias.**

All 487 January targets survived the additional filing checks.
Of the 46 gains, 30 are registrations. Only five gains have usable
references. Four agree and one from a series of callsigns disagrees.
All 492 aliases with answers in at least two of the six runs retained
the same target whenever assigned. These comparisons share inputs.
There is no independent precision estimate for the 487.

### Separating earlier flights and supporting records

In [15 searches with different start dates for each source](../../outputs/pia/extended-study/review/population/updates/history-length/sources/README.md),
the standard one-year, two-year and full-history controls reproduce
the independent command-line results with direct filings. For each
extension, add earlier ordinary flights, earlier PIA flights and
the other dated evidence in all six orders. Calculate the net
change after each addition, then average over the orders.

| Group | Change | Net gain | Ordinary flights | PIA flights | Other records |
|---|---|---:|---:|---:|---:|
| All 741 | One year to two | 137 | 56.67 | 58.67 | 21.67 |
| All 741 | Two years to full | 164 | 74.67 | 48.67 | 40.67 |
| Same 402 | One year to two | 49 | 26.67 | 17.17 | 5.17 |
| Same 402 | Two years to full | 45 | 23.50 | 8.50 | 13.00 |

Rounding can change the sum by 0.01. The inputs interact. Of 147
new catalogue lookups after adding the second year, 39 could be
recovered with one input alone, 78 needed exactly two and 30
needed all three. For the next 166 gains, the counts were 66, 47
and 53. In the first extension the net gain on the same 18,148
recent flights was 1,244 flight rows. Earlier ordinary flights
contributed 824 of these on average. Extending the latest two years
to the full history gained 3,953 of the same 32,845 flight rows.
These figures describe the local observations. They cannot predict
the benefit of another year.

### One competing history in the largest group

The [nine replays and pair exclusion](../../outputs/pia/extended-study/review/population/updates/history-length/sources/alternative/README.md)
isolate the seven-flight case. Reducing the ordinary histories
of the two competitors to one year changes the target even
with two years retained everywhere else. The alternative has
one matching airport change out of one with the shorter history.
With two years it has one out of six. The selected aircraft goes
from two out of three to four out of six.

With full inputs, excluding the pair or removing the alias causes
**44 further assignments to disappear**. None moves to the
alternative. Removing every other alias, blanking the seven
flight IDs and disabling all extra evidence still selects the
same aircraft. Counting the other assignments as corroboration
would overstate the support. There is no usable reference here.

### Matching filings within each period

The [five reconstructions and twelve searches](../../outputs/pia/extended-study/review/population/updates/history-length/filings/README.md)
use the same register and model. For each date range they rebuild
the route matches, address links and aircraft type checks using
only flights in that range. The logs start in January 2026. The
same filing records can give different matches as flights are added.

| Beginning of observations | Direct filings | All filing checks | Same 402, all checks | Agreements |
|---|---:|---:|---:|---:|
| December 22, 2025 | 186 | 211 | 206 | 139 / 139 |
| December 22, 2024 | 323 | 351 | 258 | 171 / 171 |
| October 24, 2025 | 204 | 230 | 222 | 146 / 146 |
| October 24, 2024 | 345 | 378 | 269 | 178 / 178 |
| January 1, 2024 | 487 | 533 | 316 | 219 / 220 |

The first two counts use all 741 catalogue addresses. The
agreements column compares the run with all filing checks to
available references. Adding earlier observations can make an
address harder to resolve. No address changed target between
matched runs, but 10 earlier answers disappeared on extending
the year starting in December 2025 to two years. Extending those two years
to the full observation period kept 350, added 183 and withdrew
one. Sixty-nine gains had no additional flight on that alias.

On all flights, each of the eight combinations of filing checks
agreed on every shared target. In every order, matching registrations
by route or supporting flight evidence added 37 lookups. Links
between addresses in filings added eight and the aircraft type
comparison added one. The 46 additional answers cover 4,849 flights.
Just five have usable references, of which four agree.

### Testing the earlier alternatives on the complete flights

Across the 15 combinations plus the two October starts, nine
proposed pairs do not appear in the complete lookup. Four have
a different target and five are withheld. The
[comparison with the restored flights](../../outputs/pia/extended-study/review/population/updates/history-length/sources/restored/README.md)
finds three earlier proposals where the ordinary address and alias
were repeatedly in different places at the same time. Of 35 pairs
of overlapping flights, 30 had direct ADS-B reports on both sides.
Every one of the 30 had at least three simultaneous observations
more than 5 km apart. The other five were inconclusive.

A fourth proposal fits the ordinary aircraft at all eight airport
changes but conflicts with another assigned alias, with separated
reports in 14 intervals. This rules out combining both on that
timeline. It cannot identify which assignment is right. The four
complete choices replacing earlier proposals had no interval
conflicts.

### When the wrong aircraft fits a gap

We took [440 actual trips from known suppliers](../../outputs/pia/extended-study/review/population/updates/history-length/sources/other-trips/README.md)
on the complete and two shorter histories. The trips had airports,
times and categories that fit gaps on other aircraft. Testing each
trip in the sequence step with its available measurements gave 89
wrong answers. On 86 of those, direct positions on dates outside
the test showed the supplier and the proposed aircraft were in
different places at the same time.

The [full solver](../../outputs/pia/extended-study/review/population/updates/history-length/sources/other-trips/solver/README.md)
ran on 160 of these trips with their flight IDs hidden. Of 80
high-scoring substitutes, 35 received a wrong answer and one
a correct answer. Withholding the suppliers' remaining flights
kept all 35 errors on the same targets, withdrew the one correct
answer and added seven errors from history matching. The solver
abstained on all 80 other sampled visits in both conditions.

The [comparison with observed services](../../outputs/pia/extended-study/review/population/updates/history-length/sources/other-trips/service-check/README.md)
restored non-registration flight IDs. Requiring a service
prefix used by other aliases whenever a distinct service was
observed cut the 35 errors to ten and the 42 to 18. Restricting
equipment reports to the new flights let us measure 127 of the
160 visits, up from 22. This change alone reduced the errors
to 25 and 32 among the 80 high-scoring trips and added two
errors among the other trips in both tests. With the prefix
check there were eight and 16 errors in all. Across all versions,
43 of the 44 distinct wrongly assigned trips had direct evidence
of separation outside the trial dates.

On [genuine service changes](../../outputs/pia/extended-study/review/population/updates/history-length/sources/other-trips/service-check/known/observed/README.md),
the prefix check eliminated one error but cost 24 correct
answers. Requiring a difference in navigation reports as well
missed the error. Checking only [trips returning to the same airport](../../outputs/pia/extended-study/review/population/updates/history-length/sources/other-trips/service-check/returns/README.md)
caught the error. It made no difference on 635 more pairs,
and cost 31 correct answers when we changed prefixes on purpose.

A [separate history check](../../outputs/pia/extended-study/review/population/updates/history-length/sources/other-trips/service-check/history/README.md)
flagged 14 wrong decisions on ten of the substituted visits
when using observations within flights. All had a different
service from the other aliases and a negative equipment
adjustment. We also [measured 1,594 genuine changes](../../outputs/pia/extended-study/review/population/updates/history-length/sources/other-trips/service-check/history/equipment/README.md).
With service numbers kept on the ordinary aircraft, five
of 118 daily visits meeting the adjusted score and timing
requirements showed both warnings. These are possible losses,
since we supplied the correct source for the comparison.
No current catalogue lookup triggered the check. We kept the
original selection rules.

These trials deliberately sought plausible but wrong matches. A
trip, group of aliases or ordinary aircraft can recur across tests.
Use them to understand particular errors, never as an estimate of
accuracy for the full PIA population.

## Comparing separate periods

The lookbacks share recent flights. For a stricter check we split the cache
at each boundary and solved before and after separately. We hid every PIA
callsign and filing on both sides, omitted the register and kept the
earlier model. Only complete flights within each period contribute.
The two periods can still share training data, airports and operators.
Count each address once per boundary. Several boundaries can test the
same address.

| Last day of first period | Flown in both | Assigned in first | Assigned in second | Assigned in both | Different between periods | Different from full / compared |
|---|---:|---:|---:|---:|---:|---:|
| 2024-12-31 | 165 | 57 | 235 | 18 | 0 | 1 / 266 |
| 2025-03-31 | 174 | 85 | 201 | 18 | 0 | 1 / 259 |
| 2025-06-30 | 196 | 116 | 139 | 18 | 0 | 1 / 232 |
| 2025-09-30 | 214 | 163 | 123 | 19 | 0 | 2 / 261 |
| 2025-12-31 | 219 | 174 | 106 | 25 | 0 | 0 / 250 |
| 2026-03-31 | 235 | 241 | 66 | 17 | 1 | 0 / 285 |
| 2026-06-30 | 255 | 283 | 24 | 14 | 1 | 0 / 289 |
| 2026-09-30 | 200 | 300 | 4 | 3 | 1 | 2 / 297 |

Across all eight boundaries, 447 distinct catalogue aliases had
flights in both periods at least once. Only **52 distinct aliases**
received an assignment on both sides of a boundary. The last column
compares aliases assigned on either side with the full-data result.
Across all periods there were 5 such differences among 355
distinct comparable aliases. The full run also has access to filings and
other observations. Disagreement warrants review, even though the full
result is itself an estimate. `windows.csv` in each output directory
identifies the affected aliases.

Among the 52 addresses matched on both sides of at least one
boundary, two had different answers within such a comparison.
One explains the changes at both March 31 and June 30, 2026.
Both targets appear in `registration_changes.csv`, in the same order.
The full study withholds a single lookup. The June boundary is a poor
estimate of the change date. Seven of the 28 observed days with
the earlier registration fall in the second period, along with all six
days with the later one.

For the other address, the final 23 days produced a different history
match on just ten alias flights. The proposed aircraft had a flight
overlapping the alias earlier in the study. The ordinary aircraft
identified by the full study had no flights in those 23 days. It was
supported by 63 same-airport changes across the full period and by
registration reports.

Of the five addresses that disagreed with the full study, three
have a usable registration reference. All three references support
the full lookup. Two of the five disagreements involve a pair of
addresses with a common airframe record in the register. Agreement
on the airframe still leaves the address at the time in question.

```bash
for cut in 2024-12-31 2025-03-31 2025-06-30 2025-09-30 \
           2025-12-31 2026-03-31 2026-06-30 2026-09-30; do
    dir="$out/periods/$cut"
    following=$(date -u -d "$cut + 1 day" +%F)
    flags=(--study "$out" --trace-root "$traces"
           --profile-cache "$out/daily_profiles.parquet"
           --history-model "$ctl/fit2024.txt" --hide-callsigns --skip-sensitivity)
    .venv/bin/python scripts/pia/evaluate_local.py "${flags[@]}" \
        --as-of "$cut" --output "$dir/before"
    .venv/bin/python scripts/pia/evaluate_local.py "${flags[@]}" \
        --since "$following" --as-of 2026-10-23 --output "$dir/after"
    .venv/bin/python scripts/pia/audit_windows.py \
        --baseline "$out/final" --runs "$dir/before" "$dir/after" --output "$dir"
done
```

## Checking lookups against earlier registrations

We also used the seven fixed-end windows and the second halves of
the eight period splits to compare against **earlier** reports.
For each alias, take all valid registration calls from flights
(dated at landing), broadcasts and direct filings, using the inclusion
rules in `validate_temporal.observations`. Keep only aliases with a
single ordinary address across those sources. Require a flight wholly
inside the window and the **last** report strictly before its start.

Count each eligible alias once per row. If several windows supply an
answer, use the longest eligible window with a lookup. Require the
same earlier address even if the aircraft could have changed registration.

| Windows | Eligible | Agreed / answered | At least 30 days since a report |
|---|---:|---:|---:|
| Seven lookbacks, flight numbers available | 61 | 14 / 14 | 9 / 9 of 50 |
| Eight later periods, flight numbers hidden | 71 | 11 / 12 | 8 / 9 of 59 |

The disagreement came from the 23-day window discussed above.
The windows differ in length and available inputs. These comparisons
overlap and do not isolate the effect of flight numbers.

For the eight later periods we also removed the requirement on the
last report date. All callsigns and filings were already hidden.
Among 173 aliases with flights and an unambiguous registration, 98
received at least one lookup. The longest available answer agreed on
95 of those 98 (96.94%). Two of the three disagreements involve
lookups excluded by the full study's registration check. The other
received a different answer in the full study, matching the reference.

## Removing selected aircraft from the real search

This checks how often a missing ordinary history results in a switch
to a different aircraft. The test can reveal instability. A stable prediction
can still be wrong. The full solve retains its filings, callsigns,
register, altitude observations and other independently prepared data.
Each test removes the chosen ordinary flight histories before ranking,
including their sampled profiles. A registration can still identify one
of the omitted aircraft.

For the current [individual omission study](../../outputs/pia/extended-study/review/population/updates/omissions/README.md),
we removed each of the 317 ordinary addresses with flights one
at a time. That tests every potential alternative in the presence
of all other competitors. Of 533 catalogue matches, 32 were already
based on registration evidence without any ordinary flights to
remove. Of the other 501, 155 kept the same target and 346 were
withdrawn in the run that removed their proposed aircraft.
No lookup moved to a different aircraft and no new one appeared.

Across the 168,460 comparisons on other catalogue aliases,
29 answers disappeared in 12 runs, affecting 19 different
aliases. Two other answers kept their targets and changed
method. The [separate checks](../../outputs/pia/extended-study/review/population/updates/omissions/profiles/README.md#effects-on-other-aircraft)
show that 19 of the 29 withdrawals also occurred with only
the equipment profile missing. Eighteen of those 19 had
depended on a fleet schedule or fleet pair. Two of the losses
unique to the missing flights occurred because a registration
change could no longer be dated from the flights.

The [equipment comparison](../../outputs/pia/extended-study/review/population/updates/omissions/profiles/README.md)
removed one complete profile at a time. It kept at least
519 of 741 catalogue answers in 1,791 of 1,792 tests. In the
remaining test it lost 24 of the 54 aliases in the largest
group, leaving 509 answers. There were no new assignments or
switches. We repeated all 196 runs with a change to the
export, including changes of method, and 18 additional runs
without reusing sequence results.

In total 114 of 533 catalogue matches disappeared at least
once. Of the 114, 51 were also affected by at least one of
the [9,827 individual date removals](../../outputs/pia/extended-study/review/population/updates/equipment/every/README.md).
The [per-address comparison](../../outputs/pia/extended-study/review/population/updates/omissions/exposure/README.md)
also counts withdrawals after removing an ordinary history
on a different address. Of 533 answers, 389 kept the same
target under **every** individual removal in these three
tests. Of the 389, 208 had a usable reference and all 208
agreed. Of the 144 that disappeared in at least one test,
only 12 had a reference and 11 agreed. There were 223 direct
registration assignments among the 389, compared with five
among the 144. Neither group can establish precision on
the unchecked cases.

### Earlier tests in groups

The following tests used the earlier list of 534 assignments.
Removing all 341 selected histories at once left 194 answers unchanged.
The solver abstained on the remaining 340. In five further runs, we
removed one fifth of the ordinary addresses at a time. No lookup
switched targets. Differences in the number of abstentions across the
two tests reflect competition among candidates and supporting aliases.

| Ordinary history in that run | Cases | Same answer | Abstained | Different answer |
|---|---:|---:|---:|---:|
| Removed, once per lookup | 534 | 190 | 344 | 0 |
| Retained, four times per lookup | 2,136 | 2,109 | 27 | 0 |

To reproduce the comparison, use the imports, `root` and `raw` in the
[Python example](../../src/pia/pia.md#resolve-a-prepared-study-from-python).
Run this in a fresh process so only one solver is in memory. Each
ordinary address belongs to one group. All of its aliases are tested
together. Count previously assigned catalogue aliases only.

```python
from collections import Counter

from scripts.pia.validate_registrations import partition

keys = ["pia_icao", "predicted_icao"]
rows = pl.read_csv(root / "final/uncontested.csv").filter("in_catalogue")
original = dict(rows.select(keys).iter_rows())
targets = set(original.values())

def check_omission(removed):
    solver, profiles = load_study(
        root,
        trace_root=raw / "adsblol/extract",
        profile_cache=root / "daily_profiles.parquet",
        aircraft_register=raw / "openairframes/openairframes_faa_2023-08-16_2026-09-29.csv",
        omit_histories=removed,
    )
    assert removed.isdisjoint(solver.seen)
    assert removed.isdisjoint(profiles)
    kept = solver.resolve_identities(profiles)
    new = dict(kept.select(keys).iter_rows())
    counts = Counter()
    for alias, target in original.items():
        status = "abstained" if alias not in new else "same" if new[alias] == target else "changed"
        counts[target in removed, status] += 1
    return counts

print("All", check_omission(targets))
folds = Counter()
for group in partition(targets, 5):
    folds.update(check_omission(group))
print("By group", folds)
```

## Using earlier decisions as inputs

A second pass can use a resolved alias to fill gaps in ordinary
histories. We replayed the complete resolver before trying three
sources of prior assignments. With no prior, all 554 accepted
lookups were reproduced, including the 20 outside the catalogue.
The remaining counts concern the catalogue alone. Exclude every
supplied answer from the comparison.

| Supplied | Given | Unchanged | Different | Lost | Added |
|---|---:|---:|---:|---:|---:|
| Compatible registration matches | 228 | 258 | 1 | 47 | 0 |
| All compatible matches | 525 | 8 | 0 | 1 | 0 |
| Archived records with flights | 5 | 524 | 0 | 10 | 1 |

The changed answer and the addition lack usable references. For
the changed answer, assigning the new candidate to its whole
sequence of aliases would combine aircraft seen 24–57 km apart
at the same time. For the addition, all 49 connected changes used
one airport, and median altitude offsets differed by 92 feet.
These results gave no verified increase in coverage. The local
`controls/second-pass` directory contains the reproduction steps,
position checks and full counts.

## How much can one assignment affect the others?

We repeated the full solve 534 times, each time forbidding one proposed
PIA and ordinary-address pairing. The ordinary aircraft stayed available
to other aliases. A changed answer measures sensitivity. Blocking a pair
does not establish whether it is right or wrong.

**All 534 blocks resulted in abstention for the affected PIA.**
No other lookup changed target and no new lookup appeared. In 395 runs
the blocked pair was the only loss. The other 139 runs removed at least
one additional lookup, affecting 122 distinct aliases across all runs.
Of those aliases, 16 disappeared in ten or more other runs.

In 33 runs the losses extended to aliases assigned to a different
aircraft. This affected 18 distinct aliases on 11 other ordinary
addresses. Twelve of those aliases relied on the fleet schedule
or paired flight number checks. The other six relied on a callsign
series, paired changes, an intervening trip or repeated changes.
These are counts of sensitivity to the original choice. The true
accuracy of the affected assignments remains unknown.

In the largest group, blocking 39 of the 54 assignments caused at
least one other lookup to disappear. Four blocks removed 43 other
answers each. One removed 44. None of the 54 runs changed another
target or removed a lookup outside that group. These counts describe
overlapping effects. A single fragile connection can make the whole
sequence fail a support check.

The report is in `dependence-audit/dependencies.csv`. The column
`other_lookups_lost` counts other catalogue lookups that became
abstentions when the row's pair was blocked. `lost_in_other_runs` counts
how many **other** blocks caused this row to become an abstention. The
two counts need not be the same. Changes of target and new assignments
are counted separately. Use these columns to prioritize review of shared
evidence. Even a completely stable assignment can be wrong.

The replay requires the full local study and may take several hours.
The command checks that the unblocked run reproduces all the original
catalogue lookup pairs both before and after the replays. It uses the
original catalogue addresses and excludes all outside cases from the
counts. The rest of the data stays available during inference.

```bash
.venv/bin/python scripts/pia/audit_dependencies.py \
    --study "$out" --trace-root "$traces" --aircraft-register "$register" \
    --profile-cache "$out/daily_profiles.parquet" \
    --output "$out/dependence-audit"
```

## Later flight times in the filings

We checked the October 24 lookup list against flight plans with actual
runway times. The later comparison required both the first observed
update and departure on or after October 25. We used only reports with
one unambiguous equipment address and flight number. We also required
unique airports and actual times for each flight identifier.

Among 534 catalogue assignments, eleven had complete flight intervals
on both addresses during the later period. Four more could be checked
against another alias assigned to the same ordinary address. We found
no overlapping intervals. A further check for an actual departure or
arrival during a flight on the other address raised the total to 19
comparable aliases. It found no conflict. This leaves 515 without
a later comparison.

Repeating this test with all dates on the final list let us compare
101 assignments, including 99 directly with the proposed ordinary address.
We found no conflict. Of 784 alternatives from
[the airport search](validation.md#how-many-aircraft-fit-the-same-stops)
after excluding the choices at either cutoff, only one had both intervals
in the follow-up. It showed an overlap. With all dates, three of 55
comparable alternatives had overlapping flight intervals. The alternatives
have no assigned truth labels.

A filed address can be incorrect. Comparing plans on one address to
flight records on the other revealed one plan for which the surveillance
track followed a third aircraft. The study's assignment for that pair has
113 other matches of flight number, airports and times on 30 dates.
For the remaining concerns and the separate exploration of alternative
airport codes, see `outputs/pia/extended-study/review/filing-times`.
These checks share source data with inference and cannot certify a
correct match.

## What happens when days of flights are missing?

The cache contains 1,024 daily files over 1,027 calendar days. There
are no files for October 14–16, 2025 and no usable departures for
May 5–6, 2026. We simulated further gaps in the observed dates.
Each replay removes all departures on selected UTC dates from both
the PIA and ordinary histories before matching. We hold the weights,
filings, callsign observations, measurement tables and underlying
position files fixed. Different flights can cause the solver to request
different equipment samples. This tests missing flight records alone.
Losing an entire feed could remove other evidence at the same time.

Each row covers ten separate runs compared with the original 534
catalogue assignments. The first three outcomes total 5,340 comparisons
per row. The last column counts addresses that retained the same
answer in all ten runs. New answers for previously unassigned addresses
are outside these comparisons.

| Additional gap per run | Same | Withheld | Different address | Same in all ten |
|---|---:|---:|---:|---:|
| Three consecutive dates | 5,266 | 74 | 0 | 488 |
| Five dates spaced like the original gaps | 5,161 | 179 | 0 | 428 |
| About one tenth of the observed dates | 3,918 | 1,416 | 6 | 217 |

The first test randomly selected one three-day stretch in each tenth
of the calendar. The second moved the original two gaps together by
whole weeks, preserving weekday, length and spacing. The third divided
each 30-day period into three-day blocks and distributed them among the
ten runs. Each observed departure was absent exactly once. This removed
99–105 observed dates per run. All three tests used seed 20261023.

The five-date test withheld between two and 54 answers at a time.
In only five of the 179 losses did the alias lose every flight.
One group of 54 aliases accounted for 42 of the 46 losses in one run
and 45 of the 54 losses in another. The two runs omitted distinct
dates. Neither gap pattern tells us how many of the original answers
were correct.

In the ten large gaps, six different aliases changed target once
each. With all flight data restored, one alternative overlapped the
alias itself and two others overlapped an alias assigned to that
alternative in the original result. All six original pairs were closer
in median cruise altitude offset than the alternatives. Both timing
and altitude evidence also contribute to matching. This comparison can
explain the switches without establishing the true answers.

### Which missing flights caused the largest losses?

Removing a single three-day interval withheld between one and 26
answers. All 74 abstentions were on addresses with remaining flights.
We checked the two largest losses separately by removing departures
from just one side at a time. A lookup can disappear in both tests.

| Dates withheld | Both sides | Only ordinary departures | Only PIA departures | Lost in both separate tests |
|---|---:|---:|---:|---:|
| February 2–4, 2024 | 14 | 13 | 4 | 3 |
| March 2–4, 2026 | 26 | 26 | 1 | 1 |

Of 198,689 ordinary departures in the March interval, 15 belonged to
five of the nine targets of the 26 missing assignments. Withholding
just those 15 flights reproduced 25 of the losses. Withholding the
other 198,674 ordinary departures reproduced the remaining loss, a
registration decision. Neither test changed an assigned target.

When we omitted flights for each affected ordinary aircraft separately,
the five March replays withheld 1, 1, 1, 12 and 10 answers. None
overlapped, and together they reproduced the same 25 losses.
For the February gap, the three replays withheld 1, 0 and 9 answers.
Together those three targets had six departures in the gap. Withholding
all six reproduced the same ten losses. Withholding just the other
151,925 ordinary departures reproduced the remaining three. No
assignment switched targets in these tests.

Three March flights on one aircraft accounted for ten lost answers.
Nine of those answers also disappeared when we omitted just three
February flights on the same aircraft. Of the nine, five had that
aircraft as their proposed target. The other four involved two
other targets. The same nine assignments can thus disappear together
when different parts of one aircraft's history are missing.

### How one aircraft's flights can affect another

Five of the omitted March flights changed the most frequent airport
on one aircraft's record. The counts at its two busiest airports went
from 44 and 42 to 38 and 40 arrivals and departures. An alias with
15 flights then shared its most frequent airport, six matching airport
transitions and three routes with this candidate. The solver's check
for strong competing histories prevented the alias from supporting a
sequence on another aircraft. The other sequence lost all 11 of its
aliases, including eight in the catalogue. The aircraft with the five
missing flights lost four of its own assignments.

We restored all flights and considered every way to distribute the 21
aliases of those two aircraft between them, keeping each alias intact
and prohibiting overlaps. The published assignments had five changes
of address at different airports in 89 transitions. Every other feasible
assignment had at least seven. All 64 alternatives moving the 15-flight
alias had at least 13.

Across 207,387 position reports, the original groups had 20 changes of
address within 24 hours, 19 within 10 km and none over 300 km. Every
alternative that moved the alias had a change over 300 km within 24 hours.
Sixteen of those 64 still passed the travel speed check. These results
support the chosen sequence under the two-aircraft assumption. Missing
trips or a third aircraft could explain other arrangements. The test
shares flight observations with the solver.

### Changes to flight extraction

Keeping the earliest local version for each cache date yielded
47,685 catalogue flight rows among 663 addresses. Of the original
534 lookups, 431 stayed the same and 103 became abstentions. Two
other aliases gained an answer. No alias switched target. The
earliest files differ in several ways, including the flights they
contain. A higher row count alone does not improve coverage.

As a narrower test we used earlier flight boundaries to split intervals
lasting at least 20 hours. We kept the outer times, positions, callsign
and category fixed. Where older files supported a split without an
overlap, we divided 139,011 of 1,333,073 long intervals, including
75 of 572 long PIA intervals. The 534 catalogue lookups were identical.

### Additional local flights

We reconstructed flights from locally available positions on October
24–27 and November 8, 2026. Repeating the same procedure on October
23 reproduced all 87,312 flight rows in the original file. November 8
is isolated, and local positions may be incomplete. We kept all other
evidence fixed, including the route matches already computed before
introducing these flights.

| Last added date | Extra flights | Catalogue lookups retained | Withheld | Different target | New |
|---|---:|---:|---:|---:|---:|
| October 27 | 305,168 | 532 | 2 | 0 | 0 |
| November 8 | 380,719 | 522 | 12 | 0 | 0 |

All 89 assigned catalogue aliases active on October 24–27 kept
their answers when we added those four days. The two losses were
on other aliases. An extension can affect aircraft that have no
new flights on the PIA itself.

The isolated November 8 positions include reports on 26 of the 534
aliases. Only one appears on the same date as its proposed ordinary
address. That change passed the travel check. No alias in the 26
broadcast a usable registration that day. This gives very little
additional evidence about the true precision.

With November 8 included, the solver retained 93 of the 95 previous
answers for catalogue aliases active on any of these dates. Eight of
the 12 losses came from a single sequence of 11 aliases. Three of the
11 were outside the catalogue. None had a new flight. The ordinary
aircraft had two.

To isolate that change we fitted the sequence alone, holding membership
fixed and excluding equipment adjustments. In October, 16 of the 17
transitions between this group and the ordinary address were at the same
airport. All 11 members passed. Adding either new flight or both gave
16 of 18 (88.9%), below the 90% requirement for the final sequence.
The fit then retained none. This common cause matters when assessing
uncertainty across addresses. A single gap in observations can affect a
group, even when there is no evidence of an impossible trip.

The saved scripts, manifests and commands are in
`outputs/pia/extended-study/flight-gaps/README.md`. The designation
`latest` in the extraction checks refers to the original study.
The additional days remain a separate sensitivity test.

### When the whole feed is missing

The current solver can [recheck a sequence](../../src/pia/methods.md#evidence-from-several-addresses)
when an entire UTC date is missing from the departure feed. This
change has no effect on the original catalogue total. Test it on
the five-date supplement with all other rules held fixed. With
profiles resampled the original check retained 522 catalogue answers.
The calendar rule retained 530. The eight additional answers all
belong to the same aircraft. Counting aliases outside the catalogue,
it recovered all eleven members of this group. All retained their
original targets. There is no evidence here about the correctness
of those answers.

For a test with known identities we chose 322 ordinary aircraft and
split each into eleven artificial aliases. With complete ordinary
histories and the October 12–22 gap, the earlier rule assigned 264
of 3,542 aliases with one error. The calendar rule assigned 367 with
the same error. Only ten aircraft account for the 103 correct gains.
With ordinary flights preceding the selected 112 flights hidden,
the respective counts were 345 and 382 with one error each. With ordinary sources absent,
the two rules produced the same two erroneous answers in the gap
test. The short and full conditions cover the same sources.

See the local [outage comparisons](../../outputs/pia/extended-study/review/surveillance/replays/outages/README.md)
for the initial failure of a looser check, the exact masks, a second
test using the original profiles, and the uninterrupted and earlier
cutoff comparisons. No missing flights were filled in.
