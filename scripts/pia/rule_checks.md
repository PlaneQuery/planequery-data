# Checks on specific matching rules

See [validation](validation.md) for setup. The [ordinary aircraft controls](controls.md)
explain the mask settings and the difference between removing an aircraft
and forbidding only one pair.

The first three sections cover the current registration rule,
service tests and interruptions in flight histories. The remaining
experiments report the earlier solver and the original 534 catalogue
answers in `final`. Preserve the original populations for comparisons.
Updated lookup results are in [the current run](../../outputs/pia/extended-study/current/README.md).

## When a registration is reused

A correct airframe can imply more than one ordinary address over
time. The solver now [checks both ends of a registration period](../../src/pia/methods.md#what-counts-as-a-match).
This affects history matches where the register shows reuse and
dates place the alias beyond both the registration and the observed
flights. It withholds one earlier catalogue assignment covering 62
flights. No remaining lookup changed target.

We tested 346 changes involving reused addresses. The earlier and
later cases hide half of the qualifying flights at the respective
end of a change. The ordinary flights on the opposite address remain
available. The final column instead removes all other flights on the
masked source and counts substitutions. Refer to the
[design and replays](../../outputs/pia/extended-study/review/registration-periods/README.md)
for the respective exclusions, other rules considered and support
checks.

| Source of hidden block | Correct / assigned before | Correct / assigned after | Errors with source absent, before → after |
|---|---:|---:|---:|
| Earlier registration | 85 / 117 | 77 / 85 | 55 → 17 |
| Later registration | 62 / 64 | 60 / 60 | 14 → 10 |

The new rule loses some correct answers. Relaxing the date comparison
to treat even part of the same day as evidence for exclusion would
lose another 15 correct earlier matches while avoiding four more
errors. Keep the whole-day comparison. These cases deliberately
select for reuse and say little about its frequency.

## Service tests including flights without a proposed registration

We reran three [complete service panels](../../outputs/pia/extended-study/controls/filing-test/followup/README.md)
under the new rule. These tests include every eligible aircraft.
The [earlier filing tests](#which-address-does-a-filed-registration-support)
also include experiments restricted to a proposal. Keep the
denominators separate.

| Service selection | Cases | Correct / assigned | Coverage | Precision | Correct / assigned after all ordinary flights of the subjects are removed |
|---|---:|---:|---:|---:|---:|
| Four prefixes across the archive | 770 | 347 / 348 | 45.19% | 99.71% | 144 / 150 |
| Other prefixes in 2026, up to 100 flights | 3,636 | 1,823 / 1,846 | 50.77% | 98.75% | 1,143 / 1,174 |
| Other prefixes in 2026, 101–299 flights | 3,495 | 2,657 / 2,683 | 76.77% | 99.03% | 1,663 / 1,692 |

A reference here is the address on the original ordinary flight.
Other flights are supplied if available. The bundled model has
26 mistakes in the longest 2026 panel, one short of missing the
99% mark. Removing all remaining ordinary flights still leaves
filings available. On that same panel coverage falls to 48.41%
and precision to 98.29%. The [18 results](../../outputs/pia/extended-study/review/registration-periods/previous/service-delta.csv)
include a refit excluding evaluation subjects. On the longer
histories with other flights available, it gets 2,662 of 2,685
right (99.14%). Omitting filing inputs gives 2,262 of 2,282
(99.12%) with 65.29% coverage. The 770 and 3,495 cases include
aircraft from earlier experiments. Do not pool these controls.

A separate study masked all service flights on ordinary aircraft
whose service flights ended before 2026. No filing evidence was
supplied. With their service numbers visible, 170 of 189 answers
were correct on the 1,574 cases outside the development group
(12.01% coverage and 89.95% precision). With numbers hidden the
result was 165 of 171. The selection removes every possible use
of a service number on an ordinary flight by the true source.
Any apparent shared number would be a different aircraft. This
makes the test particularly difficult. These controls do not
measure precision on the catalogue.

### When only some ordinary histories are missing

In the [mixed tests](../../outputs/pia/extended-study/review/registration-periods/mixed/README.md)
we kept the longer test's 3,495 subjects, including 100 with
no remaining ordinary flights. We removed groups of available
histories in turn, so each was absent once at each removal rate.
The original service IDs and filings remained available.

| Share of available histories removed | Trials including repeats | Correct / assigned | Coverage | Precision |
|---|---:|---:|---:|---:|
| 10% | 34,950 | 25,286 / 25,553 | 73.11% | 98.96% |
| 25% | 13,980 | 9,351 / 9,467 | 67.72% | 98.77% |
| 50% | 6,990 | 4,047 / 4,112 | 58.83% | 98.42% |

In the ten runs at 10%, 267 errors involved 51 individual subjects.
Fourteen subjects got the same wrong answer in all ten runs.
Only three runs reached 99% precision. The rate of missing histories
in the real catalogue is unknown.

The number of aircraft masked at once matters too. When we split
the same subjects into eight smaller groups, keeping the full
histories of the seven other groups in each search, results with
the source available rose to **2,721 of 2,743** correct (78.48%
coverage and 99.20% precision). Removing each group's sources
entirely gave **1,667 of 1,697** (48.56% and 98.23%). These are
different tests of the same subjects. See the [original selection](../../outputs/pia/extended-study/review/registration-periods/mixed/smaller-service.md).

### Extra filings and track evidence

Of the 228 current registration decisions, 42 rely solely on a
registration matched to a flight plan. Twenty-one use two dates,
seven use [corroborating evidence](../../outputs/pia/extended-study/review/registration-periods/filings/README.md),
four use a persistent number and ten use additional checks. Among
the 42, six have an available reference and all six agree. None
of the last ten has such a comparison.

On the complete 2026 service panels, the corroborated and persistent
checks returned 90 additional proposals on 82 different subjects.
All matched the source address. With the remaining ordinary flights
available, the [additional track checks](../../outputs/pia/extended-study/review/registration-periods/filings/track-check/README.md)
added one new assignment in the shorter panel and four in the
longer one. They confirmed the same target by another method on
six more subjects. No proposed target changed. The table includes
every case, including those with no relevant filing.

| Histories | Model | Two dates | Further filing checks | Also check tracks | Final coverage | Final precision |
|---|---|---:|---:|---:|---:|---:|
| 3,636 shorter | Standard | 1,823 / 1,846 | 1,832 / 1,855 | 1,833 / 1,856 | 51.05% | 98.76% |
| 3,636 shorter | Refit | 1,822 / 1,847 | 1,831 / 1,856 | 1,832 / 1,857 | 51.07% | 98.65% |
| 3,495 longer | Standard | 2,657 / 2,683 | 2,664 / 2,690 | 2,668 / 2,694 | 77.08% | 99.03% |
| 3,495 longer | Refit | 2,662 / 2,685 | 2,669 / 2,692 | 2,673 / 2,696 | 77.14% | 99.15% |

The refit excludes the evaluation aircraft from training.
With other source flights removed, the additional filing rules
gave 14 more correct assignments in each panel. Track checks
gave no further proposals. The [interactive checks](../../outputs/pia/extended-study/current/checks.html)
show the individual conditions.

One filing date was insufficient even with runway times at both
ends. Among subjects without an earlier proposal, only 140 of 172
such registrations agreed in the longer panel, including 74 of 89
on cases that had received no answer. Sixteen contradicted correct
lookups. On the real list the [one-date check](../../outputs/pia/extended-study/review/registration-periods/filings/one-date/README.md)
found six additional registrations. Every one named the aircraft
already selected. We kept the existing requirements.

### How much does the mix of flight histories matter?

The 2026 tests cover 2–299 flights. Among the 592 real catalogue
addresses in that range, 121 have 101–299 flights. The latter
account for almost half the subjects in the two tests combined.
With the refit and track checks, [weighting the controls](../../outputs/pia/extended-study/review/registration-periods/composition/README.md)
by the frequencies of four flight-count bands gives **53.67%
coverage and 98.57% precision**. Weighting each exact flight
count gives 54.00% and 98.60%. The actual catalogue coverage in
the same range was 481/592 (81.25%).

The 2026 tests exclude four common service prefixes. Among 401
real addresses in that range with a service ID on every flight,
only five have both a predominant prefix and a flight-count band
represented in the 2026 controls. In the separate 770-subject
trial for those four prefixes, 377 of the 401 have such a comparison.
Even with similar lengths, different uses of a number can change
the results.

### Matching the length and service of real histories

Among 412 catalogue histories using just one of the four prefixes
and with a recorded predominant category, we could reproduce
[228 histories](../../outputs/pia/extended-study/review/registration-periods/composition/windows/README.md)
on 506 distinct sources. These include 54 patterns for which the
PIA solver gave no answer. The test aircraft supplied consecutive
blocks with the right number of flights, emitter category, prefix
and either a constant or a varying number. Neither airports nor
real predictions entered selection. We trained without the test
aircraft, masked all the blocks together and excluded 364 UTC
dates shared between an alias and its source from that aircraft's
daily observations.

| Remaining flights and identifiers | Correct / assigned with filings | Coverage | Precision |
|---|---:|---:|---:|
| Available as recorded | 402 / 403 | 79.64% | 99.75% |
| Hide the matching number on its source | 346 / 346 | 68.38% | 100.00% |
| Remove all ordinary flights of test subjects | 63 / 65 | 12.85% | 96.92% |

Only 61 of the 228 real templates had a flight number appearing
on an ordinary aircraft. With all other flights present in the
test, 471 of 506 did. On 452 of them it appeared on the correct
source. Just 35 test cases had [no ordinary user](../../outputs/pia/extended-study/review/registration-periods/composition/windows/numbers/README.md).
Eleven of those received answers. Weighting the results to match
the real frequency of a visible number gives 45.29% coverage,
but 35 controls carry 73% of the weight.

The [middle test](../../outputs/pia/extended-study/review/registration-periods/composition/windows/changed/README.md)
suppressed only the matching number on the ordinary source. This
left 130 of 506 with an ordinary user, always another aircraft.
Coverage weighted by the same 228 histories' number visibility
and five length bands was **72.77%**. All assigned answers in
this condition were correct. The original study and the changed
number test use the same 506 aircraft. Their true sources were
known. Neither test establishes how many proposed PIA identities
are correct.

Requiring more than half of the changes to connect at an airport
would have caught the first test's one error. On
[other service histories](../../outputs/pia/extended-study/review/registration-periods/sustained/continuity/README.md)
with the rest of the flights present, this rule would withdraw 51
correct answers to prevent two mistakes. We kept the existing rule.

### Which real assignments have a comparable test?

The [method comparison](../../outputs/pia/extended-study/review/registration-periods/filings/methods/summary.csv)
uses the 533 current lookups. It counts a [schedule test](../../outputs/pia/extended-study/review/schedule-support/README.md)
when the solver returned an answer by the same method with the same
history availability and compatible times. For a registration match
the real lookup must use a registration callsign alone and the test
must include such a callsign. Each control aircraft has a known
address. Recreating a schedule tests the rule under some of the
same conditions. It cannot verify the real aircraft.

| Assignment method | Lookups | Usable reference | Comparable schedule | Both | Neither |
|---|---:|---:|---:|---:|---:|
| Registration | 228 | 188 | 95 | 92 | 37 |
| History | 148 | 17 | 143 | 16 | 4 |
| History model | 8 | 0 | 4 | 0 | 4 |
| Sequence | 50 | 1 | 17 | 0 | 32 |
| Sequence trip | 7 | 1 | 0 | 0 | 6 |
| Other methods | 92 | 13 | 0 | 0 | 79 |
| **Total** | **533** | **220** | **259** | **108** | **162** |

The 162 with neither comparison account for 8,371 flight rows before
the rebroadcast check. They include 136 of the 177 new assignments.
The 259 with a comparable schedule gave 1,342 control answers across
the repeated trials. Every one matched its control aircraft.
Counting these as independent confirmations of PIA assignments would
overstate the evidence.

### Does the same result without filings help?

The [paired comparison](../../outputs/pia/extended-study/review/registration-periods/agreement/README.md)
asks which original answers still selected the same aircraft when
we withheld identifying evidence. Of the 533 catalogue lookups,
439 returned without filings. Removing registration callsigns as
well left 359. Removing filings and all PIA callsigns left 308.
Across all three tests 305 returned, including 116 with usable
references. Those 116 agree. The other 189 remain unchecked.

This agreement test can keep the same wrong answer. On the longer
service test with ordinary histories available, requiring the same
result without filings left 2,244 correct answers and 11 mistakes
among 3,495 subjects. Precision reached 99.51%, but coverage fell
to 64.52%. On the shorter test it gave 1,326 correct answers and 16
mistakes among 3,636 subjects, or 98.81% precision with 36.91%
coverage. Neither result supports treating agreement as proof of
identity.

### When the source retains the service number

In a [paired comparison](../../outputs/pia/extended-study/review/registration-periods/sustained/README.md)
we moved at least ten consecutive uses of one number to an artificial
alias, leaving at least half its uses on the original aircraft.
The ordinary history was still available for matching. Removing it
entirely produced the error counts in the last column.

| Panel | Subjects | Correct / assigned with number | Without number | Source absent, errors with / without number |
|---|---:|---:|---:|---:|
| Development | 791 | 632 / 637 | 559 / 561 | 10 / 2 |
| Previously tested | 1,144 | 788 / 794 | 668 / 671 | 21 / 5 |
| Separate | 1,709 | 1,468 / 1,469 | 1,250 / 1,251 | 3 / 3 |

In the separate panel the number added 218 correct assignments and
no errors. With the number included, 85.96% received an answer and
99.93% of those answers matched the original address. The number
had only one ordinary user on 1,246 of these 1,709 subjects. None
of the separate cases used the four frequent service prefixes. On
the earlier two panels those prefixes had 321 of 322 assignments
correct across 365 subjects. The tests assume that the source still
uses the number when present. Whether that happens on a real case
matters as much as the result of these controls.

### What if the raw model prefers another aircraft?

In the [service ranking comparison](../../outputs/pia/extended-study/review/registration-periods/gaps/rankings/service/README.md),
the raw model disagreed with 193 of 987 history decisions on the
extended service test. The solver was right on 188 of those, the
model on one and neither on four. They agreed on ten errors.
The test supplied only five comparable cases for 92 actual history
lookups with a restriction flag and no shared service number. The
observed accuracy on the service flights cannot establish accuracy
in this large part of the catalogue.

In the [schedule test](../../outputs/pia/extended-study/review/registration-periods/gaps/rankings/README.md)
with remaining ordinary flights available the model disagreed on
18 of 1,644 history answers. The solver got 17 of those 18 right.
Neither found the source on the other case. Matching the pattern of
changes, method, restriction status and shared flight ID produced
[480 correct assignments](../../outputs/pia/extended-study/review/registration-periods/gaps/rankings/patterns/README.md)
on 384 distinct source addresses. These covered the patterns of 123
of the 156 history lookups, including 86 of the 92 above.

On the catalogue, the raw model preferred another aircraft for 15
of the 156 answers. Three had usable references and all three agreed
with the solver. Only 40 comparable schedule tests represented any
of these 15 patterns. None reproduced the disagreement. An
[exhaustive comparison](../../outputs/pia/extended-study/review/registration-periods/gaps/rankings/alternatives/README.md)
found no improvement in airport continuity across all 32,768
combinations. Two aliases covering 47 flights could still change
targets with no increase in airport mismatches or loss of the
original relationships with supporting aliases. No usable
simultaneous direct positions settled those ties.

### Can the solver restore its earlier answers?

Four of the 12 withheld answers from the previous unseeded solver
remain the leading history proposals in the current solve. All four
passed the minimum score and margin but failed the history review.
We [repeated the search](../../outputs/pia/extended-study/review/registration-periods/gaps/rankings/withheld/README.md)
for every subset of the four, leaving the other checks in place.
One two-flight proposal would suppress six one-flight assignments,
including one that agreed with a reference. Restoring all four
would gain three lookups and lose six, taking the total from
533 to **530**.

On other aircraft with known answers, the same test gave only
55 correct additions out of 62 with their ordinary histories
available. Removing the ordinary histories of all the sources
produced 18 incorrect additions. Even when the raw model agreed,
17 of those errors remained. In a different set of flight patterns,
only eight of 17 additional assignments were correct. We kept
the original check.

## What if the recordings stop around a change of address?

In a [separate gap experiment](../../outputs/pia/extended-study/review/registration-periods/gaps/README.md),
move the first, middle or final third of active dates on known
aircraft to anonymous aliases. Hide all identifying fields. Delete
the surrounding 30 days of ordinary flights and the immediately
adjacent active dates. Keep all remaining flights when available.
Also test two other panels with the first or final third hidden but
every flight retained.

| Test | Subjects | Correct / assigned | Precision | Errors after removing the whole source |
|---|---:|---:|---:|---:|
| Gap, development | 2,918 | 509 / 517 | 98.45% | 16 |
| Gap, separate | 8,075 | 535 / 557 | 96.05% | 35 |
| Intact, flagged | 1,703 | 1,317 / 1,320 | 99.77% | 9 |
| Intact, separate | 4,721 | 2,039 / 2,043 | 99.80% | 15 |

The separate gap test deliberately includes 2,428 category A7
aircraft. They account for 14 of 22 errors. The model adds
397 correct and six wrong answers after the initial history rules.
In 7,007 subjects with repeated, consistent registration evidence
on the hidden flights, 521 of 531 assignments are correct.
None of these rates can be applied to the real catalogue.

We considered a stricter check for low-scoring matches with only
one connected change of address. It caught three development errors,
no separate gap errors and no errors on intact histories. It would
cost 16 and 27 correct matches respectively on the two intact tests,
as well as three unverified catalogue lookups. It failed the
[criteria set before the separate results](../../outputs/pia/extended-study/review/registration-periods/gaps/gap-decision.md).
We kept the original check.

## Real registration changes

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

For decisions on individual masks, add
`--save-decisions "$ctl/transfers-$name.parquet"` to the command.
The optional table includes every masked query twice. Use
`counterpart_present` to separate the two conditions, `accepted` and
`conservative` for the two policies, and `correct` for agreement with
the held address among accepted cases. A nonempty `predicted_icao` on
a rejected query is only a proposal.

The register supplies the answer for this test. Neither the register
nor the masked flight IDs are available to the solver. The conservative
rows apply the stricter timeline filter to the original decisions.

| Hidden address | Filter | Cases | Assigned | Right | Precision | Wrong if counterpart absent |
|---|---|---:|---:|---:|---:|---:|
| Later | Full | 1,246 | 230 | 228 | 99.13% | 5 |
| Later | Conservative | 1,246 | 208 | 207 | 99.52% | 4 |
| Earlier | Full | 1,246 | 218 | 213 | 97.71% | 9 |
| Earlier | Conservative | 1,246 | 197 | 192 | 97.46% | 6 |

The reverse experiment was harder. All seven full-model errors across both directions
involved a visible counterpart without a LADD flag. Only 13 counterparts
in the first test and nine in the reverse test had that flag. Most cases
in both directions resulted in abstentions. The results describe
permanent registration changes and cannot be extrapolated directly to
temporary PIA assignments.

We [repeated both searches](../../outputs/pia/extended-study/review/airports/positions/registrations/README.md)
and checked the position reports on 808 recording dates.
Eighteen of the 1,246 registered pairs had position warnings.
All were after the last recorded observation of the earlier
registration. The dates of observations cannot establish
when an address changed hands.

Neither direction of the search accepted any of those 18
pairs. Hiding the earlier address gave two assignments to
other aircraft in this group. We also checked the [14 distinct
alternatives](../../outputs/pia/extended-study/review/airports/positions/registrations/alternatives/README.md)
from all errors with the counterpart present or absent.
Only five had comparable positions, including neither of
those two assignments. No alternative triggered a warning.
Keep all errors in the totals.

## Conflicting registration callsigns

The ordinary flight table has 178,171 addresses transmitting a valid US
registration at least once. Among 170,262 addresses transmitting a single
registration on two or more dates, 563 transmitted a number that pointed
elsewhere. Even after excluding registrations with another repeated user,
220 of 168,956 pointed elsewhere. Consistent repetition reduces ambiguity
but cannot eliminate it.

The first command measures this frequency and selects a separate stress
test. It takes a prefix or suffix spanning two thirds of an ordinary
history. Of 1,147 sections with more than one registration, 734 have
every observed registration on at least two days. Each trial reveals
up to three of those days, preserving conflicting callsigns and service
numbers. It never requires a broadcast to identify the true address.

```bash
.venv/bin/python scripts/pia/registration_masks.py \
    --prepared "$prepared" --output "$ctl/registration" \
    --exclude "$ctl/development.parquet" "$ctl/extended-targets.parquet"

test_pia_registration() {
    local selection="$1" seed="$2" output="$3"
    shift 3
    .venv/bin/python scripts/pia/masked_benchmark.py \
        --prepared "$prepared" --trace-root "$traces" \
        --profile-cache "$out/daily_profiles.parquet" \
        --history-model models/pia/history.txt --signatures "$measurements" \
        --altitudes "$measurements/altitudes.parquet" \
        --lower-altitudes "$measurements/lower_altitudes.parquet" \
        --aircraft-register "$register" --use-register \
        --conservative --reject-registration-conflicts --check-absence \
        --calendar contiguous --selection "$selection" --seed "$seed" \
        --exclude "$ctl/development.parquet" "$@" > "$output"
}

for seed in 991831 930157 451077 396173; do
    test_pia_registration "$ctl/registration/competing.parquet" "$seed" \
        "$ctl/registration/competing$seed.json" --keep-broadcasts \
        --keep-services --missing-percent 10 25 50
done
```

| Seed | All present | 10% removed | 25% removed | 50% removed | Wrong if all removed |
|---|---:|---:|---:|---:|---:|
| 991831 | 251 / 253 (99.21%) | 241 / 245 (98.37%) | 227 / 235 (96.60%) | 208 / 222 (93.69%) | 39 |
| 930157 | 257 / 262 (98.09%) | 251 / 262 (95.80%) | 239 / 257 (93.00%) | 217 / 242 (89.67%) | 44 |
| 451077 | 246 / 251 (98.01%) | 236 / 244 (96.72%) | 224 / 237 (94.51%) | 204 / 225 (90.67%) | 38 |
| 396173 | 244 / 249 (97.99%) | 233 / 239 (97.49%) | 219 / 235 (93.19%) | 199 / 222 (89.64%) | 44 |

Each entry shows correct assignments over all assignments and precision.
With all true histories present, precision ranged from 97.99% to 99.21%.
With a quarter missing, the range was 93.00% to 96.60%. A credible
registration can survive both the removal of its true history and
checks against other observed flights.

These trials reuse the same 734 aircraft. The spread across trials shows
sensitivity to which days are visible. Do not combine them as independent
tests. These conflicts informed changes to the solver.

## Which address applied at a change of registration?

A PIA lookup asks for an ordinary address. Correctly identifying the
physical aircraft under a different registration still counts as an
error. The test below takes pairs with a change of registration in the
dated register. Each address must have at least six flights. The most
frequent aircraft categories must agree. The last landing under the
earlier address must fall on a date before the first takeoff under the
later address. The register and flight histories must agree on the order.

For each of 971 pairs, hide the last half of the earlier history in one
test and the first half of the later history in another. Round the number
of hidden flights down. Hide all callsigns in the block. The other
registration keeps all its flights, so it can compete even if the true
counterpart is removed. Each masked address has the exact answer from
the source flight table. Both tests use the same airframes.

```bash
.venv/bin/python scripts/pia/registration_masks.py \
    --prepared "$prepared" --transfers "$register" --output "$ctl/transfers" \
    --exclude "$ctl/development.parquet" "$ctl/extended-targets.parquet" \
        "$ctl"/test_*.parquet "$ctl/registration/competing.parquet"

test_pia_registration "$ctl/transfers/prior.parquet" 729402 \
    "$ctl/transfers/prior.json" --missing-percent 25
test_pia_registration "$ctl/transfers/next.parquet" 729403 \
    "$ctl/transfers/next.json" --missing-percent 25
```

The first version used the observed flight periods to rule out a
change to the wrong address. It got 435/488 correct on the earlier
address and 559/585 on the later address. The revised rule also checks
the time to the alternative when the alias is outside the chosen
address's flight history.

| Masked block | Correct / assigned | Precision | 25% removed | Precision | All removed, incorrect |
|---|---:|---:|---:|---:|---:|
| Last half on earlier address | 318 / 320 | 99.38% | 244 / 246 | 99.19% | 2 |
| First half on later address | 446 / 447 | 99.78% | 336 / 337 | 99.70% | 2 |

Removing a quarter of the counterparts left 728 present and 243 absent.
Neither test made a wrong assignment among those 243. With all histories
present, the single error in the later-address test pointed to a different
airframe. Before the timing check, removing all true counterparts had
produced 189 and 182 substitutes respectively. The additional check also
reduced the number of correct assignments.

The earlier-address test guided development of the time-gap check. The
later-address test changes which half is hidden on those same aircraft.
A real address can remain in use long after another registration first
appears in the register. A snapshot cannot date a change in transmission.
This test deliberately concentrates a source of ambiguity. It cannot
measure how often these changes occur among PIAs.

## Consecutive aliases at a change of registration

An aircraft can take on several aliases before reverting to its
ordinary address. If the registration also changes, the history
of one alias may appear to fit the opposite registration. The
[neighbouring alias study](../../outputs/pia/extended-study/review/registration-periods/neighbours/README.md)
tests a reason to withhold that assignment. For the conditions and
the treatment of exact ties, see [What counts as a match](../../src/pia/methods.md#what-counts-as-a-match).

Mask two consecutive blocks of flights. In one trial take both
blocks from the earlier history. In a second take both from the later
history. In a third take one from each, so a registration change
actually occurred between the aliases. Score each hidden address
against its own ordinary source. Count an assignment to a different
address on the right airframe as an error.

The table counts every test of the same aircraft. The narrower
version keeps both assignments when each would challenge the other.
Each entry under a rule counts errors prevented and correct answers
lost. The last row repeats the preceding row's tests after excluding
both ordinary addresses of every test airframe from model fitting.

| Airframes | Correct / assigned before | Twofold gap | One-way only |
|---|---:|---:|---:|
| 315 in development | 718 / 750 | 8 / 4 | 4 / 0 |
| 629 in confirmation | 1,317 / 1,379 | 16 / 7 | 12 / 3 |
| 891 in replication | 2,192 / 2,280 | 25 / 13 | 15 / 3 |
| 891 in replication with refit | 2,212 / 2,303 | 24 / 15 | 13 / 4 |

A genuine change can cost a correct assignment under either rule.
Both lost two such assignments in confirmation and three in the
replication with the bundled weights.
The [replication](../../outputs/pia/extended-study/review/registration-periods/neighbours/other-aircraft/README.md)
includes the results by source group and the effect of the refit.
The solver uses the twofold check. It prevented more errors
than it cost in correct answers in confirmation and with either
fit in replication. The 11 extra errors it prevented with the
refitted models came at the cost of 11 extra correct answers.

In [45 complete runs](../../outputs/pia/extended-study/review/registration-periods/neighbours/implementation/README.md),
we checked all preliminary decisions and the final assignments
against the predicted withdrawals. No target changed. No pair in
the actual catalogue passed the timing conditions. This is a
specific test of registration changes and gives no estimate of
how often they occur in the catalogue.

## Real changes of flight ID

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

An earlier version assigned 89 of 261 service histories and got 83 right.
All six errors came from the 20 assignments with two to nine service
flights. Two incorrect addresses belonged to the same airframe as the
expected address. Removing all 261 counterparts produced seven substitutes.
These cases informed the flight number and registration checks.

The earlier run informed the choice of safeguards. The test in the next
section reuses the same selection with the conservative filter, the
registration check and the register supplied during inference. It gave
**78 / 78 (100.00%)** correct. Forbidding the true pair produced
0 substitutions. Removing all true ordinary histories produced
0. A match with an earlier address of the same airframe
still counts as wrong when the task is to find the exact address.

The service split and the tests on actual registration changes have
different inputs and selection criteria. Report them separately from
the tests with random masks.

## Flight numbers shared between aircraft

In a second test, `service_masks.py` counts **all** ordinary users of
each service number before applying exclusions. For each selected aircraft,
it hides up to nine consecutive flights around an occurrence. Where
possible, it leaves a second occurrence in the ordinary history. The alias
keeps only service numbers as identifiers. If the ordinary address is
missing, a number actually used by two aircraft can look exclusive.

The main groups cover categories A1, A2, A3 and A7 with 2–1,400 flights.
Group assignment follows the largest number of users of any of an
aircraft's service numbers. The common group has three or more. It is
split by whether an eligible number occurs more than once in the original
history. The extended group falls outside the activity or category limits
and requires at least two flights. It includes numbers with two users and
cases with more users where a single service number covers at least 75%
of service legs and a number recurs on two or more days.

The common and pair groups informed development of the safeguards.
All the groups exclude the main training, calibration, fleet, registration
change and random-mask cohorts. The common group includes 683 aircraft
from earlier exploratory work. The other groups also exclude those
earlier selections. Unique and extended were set aside before testing
the revised rules. None of these controls establishes precision on the
actual PIA population.

```bash
numbers="$ctl/numbers"
mkdir -p "$numbers"
make_service_cases() {
    group=$1
    seed=$2
    shift 2
    .venv/bin/python scripts/pia/service_masks.py \
        --prepared "$prepared" --group "$group" --seed "$seed" \
        --output "$numbers/$group.parquet" --exclude "$@"
}
make_service_cases common 294719 "$ctl"/{development,test_*,fleet-*,transfers,services,study-targets}.parquet
make_service_cases pair 584921 "$ctl"/*.parquet
make_service_cases unique 638971 "$ctl"/*.parquet
make_service_cases extended 638972 "$ctl"/*.parquet
.venv/bin/python - "$numbers" <<'PY'
from pathlib import Path
import sys
import polars as pl

folder = Path(sys.argv[1])
rows = pl.read_parquet(folder / "common.parquet")
for name, repeated in (("many", True), ("once", False)):
    rows.filter(pl.col("repeated") == repeated).write_parquet(
        folder / f"common-{name}.parquet"
    )
PY

test_service_cases() {
    .venv/bin/python scripts/pia/masked_benchmark.py \
        --prepared "$prepared" --trace-root "$traces" \
        --profile-cache "$out/service_profiles.parquet" \
        --history-model models/pia/history.txt --signatures "$measurements" \
        --altitudes "$measurements/altitudes.parquet" \
        --lower-altitudes "$measurements/lower_altitudes.parquet" \
        --conservative --reject-registration-conflicts \
        --aircraft-register "$register" --use-register --check-absence \
        --missing-percent 10 25 50 --exclude "$ctl/development.parquet" "$@"
}
test_service_cases --service-split FFL XAA DCM FWR --selection "$ctl/services.parquet" \
    --seed 28374 > "$numbers/services.json"
for item in common-once=294719 common-many=294719 pair=584921 unique=638971 extended=638972; do
    name=${item%=*}
    test_service_cases --calendar contiguous --keep-services --seed "${item#*=}" \
        --selection "$numbers/$name.parquet" > "$numbers/$name.json"
done
```

By default, the benchmark consults the register only after scoring.
`--use-register` also supplies the dated register to the solver to check
changes of address on the same airframe. This can reject assignments
even when the aircraft matches. Neither side receives a registration
for the synthetic address.

The middle columns show correct assignments over total assignments.
The last column counts false matches when all true ordinary histories
are missing. We use the same lookup policy as in the catalogue run.

| Service number | Cases | All present | 10% missing | 25% missing | 50% missing | All missing, incorrect |
|---|---:|---:|---:|---:|---:|---:|
| Common, one use | 252 | 31 / 31 | 28 / 28 | 23 / 24 | 16 / 17 | 2 |
| Common, repeated | 1,253 | 290 / 290 | 261 / 261 | 220 / 221 | 153 / 154 | 2 |
| Two users | 227 | 119 / 120 | 108 / 109 | 94 / 95 | 67 / 68 | 1 |
| Unique | 1,489 | 723 / 723 | 649 / 649 | 532 / 533 | 350 / 351 | 1 |
| Extended | 478 | 206 / 206 | 191 / 191 | 162 / 164 | 104 / 105 | 0 |

A number can appear unique because another aircraft was never observed.
A second test keeps all histories and forbids only the correct pairing
for each alias. In table order, it produced 2, 0, 2, 1, 2 substitutes.

## Tests with a known starting point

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
validate_pia_fleet series 487231 --callsign-groups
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

Among 11,932 same-base pairs, 10,371 had usable tests. The sequence
rule assigned 782 of 369,372 artificial aliases and got all 782 right.
Only 42 pairs yielded a match. With the correct ordinary aircraft removed,
the rule produced no substitutes for 208,936 aliases. This check leaves
out most of the alternative aircraft in a real search.

## Repeating the largest group

One ordinary address has 54 catalogue aliases. Five have usable
references and all five agree. The other 49 cannot be checked that way.
With all PIA callsigns and filings hidden, the solver retained 46 of
the 54 answers. Keeping service numbers raised this to 53. Withholding
only filings retained all 54. None of these runs changed a target in
this group. Different subsets of the same histories can still reproduce
the same mistake.

After merging adjacent fragments, the combined timeline has 511 flights,
156 of them on PIAs. Of 82 changes of address, 79 connected at the same
airport. These include all 28 changes between the ordinary address and
an alias. The other 54 changes were between aliases. This order of
addresses also occurs in the earlier `final887/conservative.csv`.

We copied just the order and repetition of the addresses onto other
aircraft. Each test uses two ordinary aircraft based at the same airport
in the same category. Each alias run retains its length. Adjust the
intervening ordinary runs to fit the source history. Rotate addresses
on one aircraft or both, with a third variant randomly dropping 10% of
the flights. A pair without a usable pattern on its source histories
does not enter the comparison.

| Original flight rows | Usable pairs | Pairs with any match | Artificial aliases | Correct / assigned | Substitutes / absent |
|---|---:|---:|---:|---:|---:|
| 180–339 | 639 | 82 | 56,502 | 1,552 / 1,552 | 0 / 34,010 |
| 340–766 | 3,922 | 456 | 347,475 | 8,936 / 8,936 | 0 / 208,869 |
| 781–1,500 | 1,615 | 168 | 143,300 | 3,903 / 3,903 | 0 / 86,067 |
| 1,501–3,000 | 1,707 | 442 | 151,091 | 15,192 / 15,192 | 0 / 90,976 |

The short group uses categories A2 and A3 over at least 180 days.
The other groups use A1, A2, A3 and A7 over at least 540 days. The
original rotation defined the range of the second group. Histories
with 767–780 flights were outside all four tests. These results
measure only `sequence_matches`. They repeat the same template and
include cases used in development. The [dependency check](replays.md#how-much-can-one-assignment-affect-the-others)
shows why the alias count overstates the amount of independent evidence.

```bash
replay_pia_order() {
    local name="$1" seed="$2"
    shift 2
    .venv/bin/python scripts/pia/validate_sequences.py \
        --prepared "$prepared" --limit 15000 --seed "$seed" \
        --schedule-from "$out/final887/conservative.csv" \
        --exclude "$ctl/extended-targets.parquet" "$ctl/development.parquet" \
        "$@" --output "$ctl/$name.json"
}
replay_pia_order short 871333 --leg-range 180 339 --min-span-days 180 --categories A2 A3
replay_pia_order matched 532903
replay_pia_order long 987353 --leg-range 781 1500
replay_pia_order extended 923314 --leg-range 1501 3000
```

## Other rules with known starting points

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

### What timing proves in the two actual fleets

The [fleet schedule comparison](../../outputs/pia/extended-study/review/references/characters/fleets/README.md)
covers ten schedule decisions and two paired decisions in groups of
12 and 17 aliases. Of 842 catalogue flight rows, only nine belong
to an address with a usable reference. Given the proposed two and
three ordinary aircraft and all earlier decisions, timing forces
the ten schedule answers. Each of the paired aliases could move to
the other aircraft with no change to the airport counts.

For the two paired answers the solver requires the same preference
from cruise altitude measurements on the ordinary histories and
the earlier aliases. In 261 tests leaving out a single measurement,
both assignments survived 244 times and were withheld together in
17. No answer changed target. Missing observations can still leave
too little evidence to distinguish them.

When 152 other ordinary aircraft from the same bases and categories
were tried separately, timing alone allowed each fleet answer to move
in some trial. None of those 12 could move onto an extra aircraft
with the required evidence from routes and airports. One other
assignment, made using a series of callsigns, did have a competitor
under this check. All five of its service numbers also occurred on
four other aliases assigned to its original aircraft. The overlap
in evidence makes this a consistency check only.

## One flight number or several across a group

Six of the 13 `callsign_series` lookups belong to groups of four or
five aliases. One group uses a fixed flight ID. It includes the lookup
that disagrees with the expanded reference. Two other groups reuse
several IDs. Other branches of the same rule can link shorter series.

We took four consecutive blocks of 10–40 active days from one aircraft.
Each trial leaves flights on its ordinary address before and after the
blocks. The first two aliases have an assumed registration and an assumed
history match respectively. The test asks whether `callsign_series`
links the last two. We give the aircraft identical equipment. In one
version we supply a single artificial service number on every flight,
including the ordinary address. In the other we rotate three numbers
by active day on the aliases and hide all ordinary flight IDs.

| Service numbers | Test | Cases | Correct / assigned | Fleet groups with errors |
|---|---|---:|---:|---:|
| One | Intact | 40,336 | 7,682 / 7,682 | 0 |
| One | One alias replaced | 14,119 | 0 / 355 | 317 |
| One | Both starting matches wrong | 34,932 | 0 / 1,966 | 843 |
| Three | Intact | 40,336 | 9,672 / 9,672 | 0 |
| Three | One alias replaced | 14,119 | 0 / 1,104 | 865 |
| Three | Both starting matches wrong | 34,932 | 0 / 7,006 | 2,383 |

For the replacement test, a second aircraft from the fleet group
contributes its own flights in the same period as one of the last
two aliases. It needs at least ten active days in that period. Its
ordinary address is absent. Only the replacement counts in this test.
For the wrong starting matches, both assumed links point to another
aircraft. We cut the same gap in its history, require a flight on both
sides and remove the true ordinary address. We count both remaining
aliases. Every assignment in either negative test is an error.

These are conditional tests. Deliberately giving both aircraft the
same identifiers or a matching gap can create a plausible but false
history. An error can then affect several assignments. The tests do
not estimate the frequency of these conditions or determine which
aircraft used a real alias.

### What supports the first two addresses?

A [second test](../../outputs/pia/extended-study/review/references/series/README.md)
used the actual order, dates and airports of all three series.
The disputed lookup covered 28 flights. Of 7,377 possible replacements
on other ordinary aircraft that fit the two changes in time, none
connected at both required airports. In the groups using multiple
numbers, 565 alternative windows passed with the observed flight IDs
and equipment supplied to the substitutes. Of 486 with their own
equipment observations, 210 still passed with the supplied flight IDs.
None passed with its own flight IDs. We keep the original disagreement
in the reference comparison.

We [paired histories from the same home airport](../../outputs/pia/extended-study/review/references/series/controls/README.md)
and tried five changes on each of 35,174 ordered pairs. We counted
the pairs of early aliases returned together. Requiring a raw history
score of at least 13 between the ordinary aircraft and any one of the
later aliases reduced errors from 1,318 pairs to one when the later
assignments pointed to the wrong aircraft. With the later assignments
correct and an early alias or two changed, it reduced errors from
95 pairs to 83. The extra condition would also have lost 327 of
5,138 correctly recovered pairs. These comparisons still assume the
same service numbers and compatible equipment.

With [the actual flight numbers of both suppliers](../../outputs/pia/extended-study/review/references/series/controls/numbers/README.md),
only three of the 1,413 misleading returns remained. Across all
ordered pairs in each pattern there were 20,461 misleading returns.
Every one required an incorrect later assignment. Just seven
source histories produced those results, and none had either a
later registration call matching the proposed aircraft or a direct
score of 13. Requiring that score would also lose four of 260
correct pairs. The later links and equipment were supplied
in these comparisons. They do not measure the prevalence of
incorrect starting points.

## An alias wholly between two registrations

A certificate date alone cannot say which address applied during a
transition. This check uses pairs of consecutive registrations with a
unique manufacturer, model, serial number and airframe identifier. It
requires the last flight under the earlier address and the first under
the later address to fall within 120 days of their respective ends of
the alias history. Both ordinary addresses must broadcast their own
registration on multiple dates without a competing registration.

```bash
.venv/bin/python scripts/pia/audit_changes.py \
    --study "$out" --aircraft-register "$register" --validate \
    --output "$out/changes"
```

Each history must have at least ten flights on at least five dates, a
consistent emitter category, at least five airports and a speed estimate.
The alias must share five airports and at least one route with each
registration, three distinct routes in total and a base with at least
one of the two. Each end must be within 100 km of the corresponding
flight. Both comparisons need consistent speeds and equipment scores
of at least 1.5. The solver checks uniqueness among all qualifying
aliases before filtering to unresolved catalogue addresses.

In this study, 430 aliases and 1,755 address changes were eligible.
The timing and category screens left 413 comparisons. One previously
unresolved alias met all requirements. Its row in `airframes.csv`
lists both ordinary addresses without choosing an effective date.

For validation, hide ten to thirty consecutive flights at the end of
each eligible earlier history or at the beginning of each later one.
Strip identifying fields from the hidden block and separate its daily
measurements. Compare it with all eligible registration pairs. Repeat
after removing the adjacent ordinary flight. A substitute is an assignment
remaining when all correct pairs are removed before checking uniqueness.

| Side hidden | Eligible | Matched | Wrong | Substitutes |
|---|---:|---:|---:|---:|
| Earlier | 1,409 | 150 | 0 | 0 |
| Later | 1,519 | 223 | 0 | 0 |
| Earlier, neighbor missing | 1,395 | 23 | 0 | 0 |
| Later, neighbor missing | 1,511 | 39 | 0 | 0 |

These runs overlap. They test recovery of a known pair of registrations.
They cannot verify the effective date or establish the precision of the
single-address solver.

## Which address does a filed registration support?

A filed registration can be correct for the airframe and still lead
to a different ordinary ICAO address from the one it transmitted. We
checked that distinction on flights by ordinary aircraft. We retained
the service flight numbers, assigned artificial aliases and removed
the known aircraft identifiers. The reference for each alias is the
ordinary address on its original flight records. We count discrepancies
even for aircraft that changed registration. A recording error can also
affect that reference.

### Four services represented in the PIA flights

We masked 18,540 flights by 445 ordinary aircraft using four service
prefixes, starting with landings on January 1, 2026. The test includes
aircraft with no other flights. There are two different decisions.
First, can the plan reader identify a registration by matching a flight
number, airports and times? Second, what address does the solver choose
after considering the available histories and equipment? It can abstain
or find an address without any proposal from the reader.

| Registration check | Other flights of test aircraft | Right / proposed | Right / assigned | Coverage | Precision |
|---|---|---:|---:|---:|---:|
| Standard | Available | 159 / 169 | 291 / 292 | 65.62% | 99.66% |
| Two dates only | Available | 142 / 152 | 284 / 285 | 64.04% | 99.65% |
| Standard | Removed | 146 / 156 | 142 / 147 | 33.03% | 96.60% |
| Two dates only | Removed | 142 / 152 | 138 / 143 | 32.13% | 96.50% |

With the other flights available, the standard test accepted 159 of
the 159 right proposals and one of the ten wrong ones. It also made
132 correct assignments without a proposed registration. Removing the
other flights still allowed identification from filing evidence. In
that test there were three incorrect registration matches and two
incorrect history matches. All three incorrect registrations met the
two-date requirement. Restricting the reader to those proposals lost
correct matches under both conditions.

The two false history matches shared a base, a service callsign and
twelve routes each. Both had a single change of address with no matching
airport at the change. The gaps were 139 and 174 days. Among the 157
real assignments by history or history model, four had this kind of
change. All four gaps were under four days.

One registration error survived in both conditions. The proposed
ordinary address had 181 flights, two serial numbers and no airport
in common with the alias. For the other two errors there was no
history for the proposed address in the removal test. Of the 144
registration matches with no ordinary history in that test, 142 were
correct. Among the 42 real registration decisions from a matched
plan, all 33 with ordinary flights shared at least one airport. Of
the other nine, four had a two-date proposal and only one had a
usable reference. These cases remain difficult to check.

We then refitted after excluding all 7,576 source aircraft used here
and in the additional tests below. With ordinary histories available,
the standard test gave 290 correct out of 291 assigned and the
two-date test gave 282 out of 283. Without those histories the counts
were 142 out of 148 and 138 out of 144, respectively. No earlier
choice changed target. Both removal tests gained one incorrect
assignment for a two-flight alias. It shared a service flight number,
one airport and a single matching change of address with the proposed
aircraft. None of the 157 real history or history model matches had
only one change, a matching airport and at most two alias flights.

The standard route check also allows a proposal supported by
ordinary history or a persistent flight number. The repeated-only check requires two separate UTC
takeoff dates and both actual runway times. Both require a unique
registration after grouping amendments by flight identifier. The runs
without counterparts remove the original ordinary flights before
matching the routes. We first split daily measurements using all the
flights. The alias only receives dates that belong to it alone.

Use the local paths from [Run locally](../../src/pia/pia.md#run-locally).
Allow enough space for a temporary copy of the prepared ordinary flights.
Daily checkpoints can be reused with the same raw files and search terms.

```bash
filings="$out/controls/filing-test"
for mode in present absent repeated-present repeated-absent
do
    flags=()
    if [[ "$mode" == *absent ]]; then flags+=(--remove); fi
    if [[ "$mode" == repeated-* ]]; then flags+=(--repeated-only); fi
    .venv/bin/python scripts/pia/validate_filed_routes.py \
        --study "$out" --trace-root "$traces" \
        --raw-root "$plan_data/raw/sfdps-logs" \
        --aircraft-register "$register" \
        --since 2026-01-01 --through 2026-10-25 --services FFL DCM XAA FWR \
        --workers 3 --checkpoint-dir "$filings/matched/plan-days" \
        --profile-cache "$filings/test_profiles.parquet" \
        --output "$filings/$mode" "${flags[@]}"
done
```

### Other service numbers

We made two separate selections from the other ordinary aircraft.
We excluded the first group and the targets in the study's lookup
list. Each source had to use a three-letter service prefix on at
least two dates within one of the categories A1, A2, A3 or A7.
We masked all eligible service flights from 2026. The shorter
histories were exploratory. We fixed the larger test before matching
its flights and kept the solver and thresholds unchanged throughout.

This test asks how often the solver accepts an incorrect registration
after a two-date proposal. It checks for ambiguous matches across the
entire selection first. It then scores every proposed registration,
including incorrect ones. It skips subjects with no proposal. This
design cannot estimate coverage on all service flights.

| Service flights per aircraft | Aircraft | Masked flights | Two-date proposals | Incorrect proposals |
|---|---:|---:|---:|---:|
| Up to 100 | 3,636 | 136,806 | 1,227 | 27 |
| 101–299 | 3,495 | 663,790 | 1,812 | 33 |

The first test scored all 1,227 proposals together. It originally used
only airports and times for the route geometry. The larger test kept
the flight coordinates and altitudes. It scored eight groups of 225
and one of 12 after a fixed shuffle. Only the masked aircraft in the
current group were removed in the absent test. The other groups'
ordinary flights remained in the pool of possible competitors.

| Test | Other flights present, right / assigned | Precision | Other flights removed, right / assigned | Precision |
|---|---:|---:|---:|---:|
| Up to 100, original flight fields | 1,092 / 1,105 | 98.82% | 1,117 / 1,136 | 98.33% |
| Up to 100, coordinates and altitudes restored | 1,161 / 1,174 | 98.89% | 1,134 / 1,153 | 98.35% |
| 101–299 | 1,705 / 1,716 | 99.36% | 1,666 / 1,680 | 99.17% |

Every answer in this table was the proposed registration. Restoring
coordinates and altitudes in the shorter test added 75 correct answers
and withheld six correct ones with other flights present. With the other
flights removed, it added 27 and withheld ten. The same 13 and 19 wrong
answers respectively survived both versions. Do not pool these rows.

We checked how the experiments allocated measurements. In both original
tests we reran the removal condition, discarding all daily measurements
that might include observations from a removed history. We also retrained
the models after excluding all 7,576 aircraft across the three selections
and repeated all six comparisons with the stricter date allocation.
Neither change altered a single decision in this table.

#### Reader and grouping checks

We repeated the comparison with the full flight-plan reader. It
retained all 1,227 proposals for the shorter histories. It changed
some supporting dates and counts but no decisions in either version
of that test. In the larger group it retained all 1,812 proposals and
added one correct proposal. With the same shuffle seed, 1,022 of the
1,812 subjects moved to a different group. We also tested all 1,813
together to expose conflicts between groups.

| Full reader, 101–299 flights | Other flights present | Precision | Other flights removed | Precision |
|---|---:|---:|---:|---:|
| Nine groups | 1,705 / 1,718 | 99.24% | 1,667 / 1,683 | 99.05% |
| One group | 1,685 / 1,695 | 99.41% | 1,662 / 1,675 | 99.22% |

Each count is right over assigned. With nine groups, three pairs of
assigned aliases had overlapping flights and the same proposed
ordinary address. In each case they were in separate groups. With
one group, none of those pairs received both assignments. With other
flights present, this lost 23 right answers and three errors and
gained three right answers. With all other flights of the test
subjects removed, the single group lost five right answers and
three errors. That condition changes both the competitors and the
available histories. The refit produced exactly the same choices.
Do not attribute the differences to the reader alone.

The 534 catalogue lookups were already scored together. Across 1,809
pairs of aliases assigned to the same ordinary address, no two
alias histories overlapped. This comparison is separate from checking
a proposed alias against its ordinary history, which does flag nine
lookups. See `controls/filing-test/native/joint/summary.json` in the
local study.

### What accounted for the incorrect answers?

With the ordinary histories available, eight of 13 errors in the
shorter test differed by one address bit. Two involved another
registered address for the same airframe. In the larger test,
seven of 11 errors were between addresses tied to the same airframe.
These checks overlap. A one-bit difference by itself cannot identify
the correct address.

Precise times did not resolve the ambiguity. For 10 of those 11
incorrect answers, both runway times matched the recorded flight to
within two minutes on at least two dates. For six, the reported
equipment address also matched the filed registration on at least two
precisely timed dates. Among the real catalogue lookups, 42 registration
decisions used a matched flight plan as the registration source.
Of those, 21 had a two-date proposal. Thirteen of the 21 had two
precisely timed dates and only one also had that repeated equipment
confirmation. The ordinary tests and the PIA cases differ in how
often the aircraft's address appears in the filing.

The two proposed safeguards in the larger test had limited reach.
Rejecting a registration when the flight histories shared no airport
despite at least four airports and two dates on each side caught one
error. Looking for multiple serial numbers with disjoint airports
caught none. We also checked whether the alias extended past the first
snapshot of a subsequent registration, or began before the final
snapshot of a previous one. This would have flagged seven errors and
five correct answers in the larger test, and one error and 14 correct
answers in the shorter test. These numbers use the original decisions
with ordinary flights visible. The snapshot check was exploratory.

Of 534 catalogue assignments, the register showed a clear ordering
of addresses on the same airframe for 66. None crossed those snapshot
dates. For 29 others the register linked another address without a
unique ordered change. None of the 21 two-date cases above had either
kind of change. A snapshot is not a record of which address was being
transmitted. These comparisons cannot verify the 534 assignments.

The local `controls/filing-test` directory preserves the selections,
matching records, comparison scripts and reproduction instructions.
The rule checks concern overlapping evidence. Do not add their totals
to the [reference comparisons](validation.md#comparisons-on-the-catalogue).

### Positions on nearby departures

We tested whether matching the flight path also identifies the
transmitting aircraft. The local `controls/filing-test/positions`
study paired ordinary flights on 18 days and used 13,079,816 reported
positions. Of 11,601 comparisons with enough timed observations,
11,446 matched the correct trace. None of 11,324 comparable checks
against the paired flight matched that other trace. These comparisons
come in pairs and have correlated errors.

Of the matched flights, 8,279 of 8,475 with a reported registration
agreed with the transmitter. Equipment addresses agreed in 7,598
of 8,017. Requiring one registration and one equipment address
that identified the same aircraft in at least one message gave
7,447 agreements in 7,486 cases (99.48%). That included 6,270
of 6,286 flights using numbered flight IDs and 1,177 of 1,200
using a registration as flight ID. Only 25 used one of the four
services, all in agreement. Four of the 39 discrepancies had a
matching airframe key on file.

The full plan reader reproduced the field comparisons using the
same 11,446 track matches. The field agreement test cannot certify
a private address, where the two fields are expected to differ.

### Do reported equipment addresses identify the flight?

The local `controls/filing-test/direct` check used 205,866 ordinary
addresses. We required a US registration and equipment address on
the same aircraft description, then one eligible registration per
address throughout the available January 20 to October 25, 2026
logs. Of 25,394 proposals, 24,482 agreed with the transmitter (96.41%).
The registration snapshots linked the two addresses to the same
airframe for 332 of the 912 differences. All differences count.

Requiring two report dates that were also takeoff dates raised
agreement to 22,181 of 22,374 (99.14%). A second comparison matched
the exact route and both actual runway times to the observed address
without using the flight number. Requiring each time to be within
two minutes, with qualifying departures on two dates and no US
registration as flight ID, left 9,104 agreements in 9,108 cases.
These are post hoc subsets. The control does not reproduce the
deliberate change of address on private flights.

Of 79 catalogue registration decisions citing this evidence, 53
survived removing all filings. Thirteen of the other 26 had two
precisely timed dates. Among the others, one alias supplied the
registration for a group of seven. Its later filings used a flight
ID associated with another aircraft's trips. During two earlier
stops under different aliases in the group, 16 ordinary addresses
made return flights at the same airport during both stops. Two
matched the category. Only the selected address had no overlaps
with the group's flights. This supports the existing decision,
but the group still depends on a shared inference.

### Different aircraft type codes

Across the three sets of masked aircraft, 3,191 registrations had
support on at least two dates. We compared the aircraft type on
their filings to reports of the proposed address in the local
OpenAirframes ADS-B file. With two dates and one consistent type
on each side, this allowed 2,670 comparisons. Of 70 wrong proposals,
63 were comparable and just three had different codes.

With ordinary flights available, requiring a type match whenever
both types were known would have rejected **92 correct assignments**
and caught none of the 25 wrong ones among 2,964 retained proposals.
With other flights removed, the same test caught one error and
would have rejected 90 correct assignments.

Two actual PIA lookups also had different codes. In a follow-up
test on other aircraft we saw the same differences on 40 of 68
and 28 of 28 comparable ordinary addresses. One of the two lookups
agrees with a broadcast registration. The other has no usable
reference. We did not change the decisions. See
`review/types/README.md` in the local study for details.
