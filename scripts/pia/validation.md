# PIA validation

[Results](../../src/pia/pia.md) · [Preparing a study](study.md) · [Ordinary aircraft](controls.md) · [Checks on specific rules](rule_checks.md) · [Historical replays](replays.md)

We measure coverage per PIA. Precision asks what fraction of **assigned**
addresses have the correct ordinary address. A withheld prediction is
neither a successful identification nor a wrong assignment. Repeated
flights, multiple aliases of the same aircraft and multiple replays can
give highly correlated outcomes.

| Question | Test | Main limitation |
|---|---|---|
| Which real assignments can we check? | [Reference comparisons](#comparisons-on-the-catalogue) | Some references share evidence with the solver |
| What if registration evidence is hidden? | [Masked registrations](#hiding-registrations-one-group-at-a-time) | Testable aircraft can differ from unlabelled ones |
| Can we check an assignment using later evidence? | [Dated runs](replays.md) | Labels appear for few aircraft |
| What if the true counterpart is missing? | [Ordinary aircraft with known identities](controls.md) | Synthetic address changes |
| Do the rules transfer to an unused population? | [Other address range](controls.md#test-outside-the-training-address-range) | Different activity and equipment mix |
| Does the fixed catalogue list reach 99%? | [Independent audit](#independent-audit-of-the-accepted-list) | Awaiting independent answers |

The experiments overlap. Do not average their percentages or pool their
samples. Use Bash from the repository root, starting with the paths and
function in [Run locally](../../src/pia/pia.md#run-locally). Set
`ctl="$out/controls"` for the validation files. The examples use private
local files. Choose separate output paths for new runs.

**The current lookup list has 533 catalogue assignments.** The
[registration period check](rule_checks.md#when-a-registration-is-reused)
withholds one of the earlier 534 answers. Where a historical experiment
reports 534 lookups or 525 compatible timelines, it used the earlier
lists in `final`. Its results and population stay together. The
[blind audit](#independent-audit-of-the-accepted-list) also preserves
the earlier draw and every required answer.

## Comparisons on the catalogue

The [replay commands](study.md#historical-cutoffs-and-independent-checks)
produce the full, blind, service-only and withheld-filing reports.
The full model and the recommended lookup list use different filters.
Each row below counts each alias once in its own eligible population.

| Evidence used for comparison | Eligible | Assigned | Agreed |
|---|---:|---:|---:|
| Full run against the historical file alone | 180 | 158 | 156 |
| Full run against historical records and direct filings | 214 | 196 | 194 |
| Full run with broadcast registrations added | 234 | 217 | 214 |
| Conservative timelines against the expanded comparison | 234 | 215 | 212 |
| Identities against historical records and direct filings | 214 | 200 | 198 |
| Identities against the expanded comparison | 234 | 222 | 219 |
| Uncontested against the historical file alone | 180 | 158 | 156 |
| Uncontested against historical records and direct filings | 214 | 200 | 198 |
| Uncontested against the expanded comparison | 234 | 220 | 219 |
| Uncontested timelines against the expanded comparison | 234 | 213 | 212 |
| Registrations hidden for one fifth of addresses at a time | 234 | 134 | 133 |
| Filings and registration callsigns hidden, service IDs retained | 234 | 134 | 133 |
| Direct filings, with all filings withheld | 81 | 56 | 56 |
| Blind run against the historical file alone | 180 | 90 | 90 |
| Blind run against historical records and direct filings | 214 | 112 | 112 |
| Same blind run, also checking hidden registration broadcasts | 234 | 123 | 122 |

The historical file includes callsign and ground-control records after
excluding graph-derived labels. Combining it with the original ground
control reports and direct filings also restricts the comparison to
addresses with flights. The expanded comparison adds registrations
from broadcast callsigns, including those seen on just one day. None
of the three checks uses inferred route matches as labels.

Combining sources can introduce conflicts. The expanded comparison
excludes 12 conflicting or invalid references across the catalogue.
Of those, 4 appear on the lookup list. Each matches one of two
reported addresses. Counting all four as errors would give
219 / 224 (97.77%). See
`reference_sensitivity.uncontested` in `metrics.json`. The sources
can share errors with the solver and leave 309 assignments entirely
unchecked.

Among the **533 uncontested lookups**, 313 have no usable comparison.
References cover 188 of 228 registration assignments,
17 of 148 history assignments and 1 of 50 sequence assignments.
The largest group alone has 54 aliases pointing to one ordinary
address. It accounts for 37 sequence matches, seven additional
trips, seven history matches and three registrations. A common error
can affect many aliases at once. Five have usable references, all in
agreement. Setting this group aside leaves 479 matches (64.64% of
the catalogue) and 214 agreements in 215 comparisons.

| Reference coverage per predicted ordinary address | Ordinary addresses | Aliases | Compared |
|---|---:|---:|---:|
| All assigned aliases | 167 | 179 | 179 |
| Some assigned aliases | 30 | 172 | 41 |
| None | 143 | 182 | 0 |

A reference for one alias gives no credit for another. Grouping by
**reference** address, 196 of 197 tested ordinary targets agree on every
tested alias. See `uncontested_identities.expanded_reference_detail`
in `metrics.json`.

On 32 of the 533 lookups the proposed ordinary address has no flight
in the study. All 32 are registration decisions, accounting for 4,610
PIA flight rows. To find them, join the lookup file to `diagnostics.csv`
on both `pia_icao` and `predicted_icao`, then select `in_catalogue=true` and
`anchor_observed=false`. The table separates sources of the proposed
registration. An agreement often uses the same evidence as the decision.

| Source | Lookups | Agree | Disputed | No reference |
|---|---:|---:|---:|---:|
| Callsign alone | 19 | 18 | 1 | 0 |
| Callsign and matched plan | 2 | 1 | 1 | 0 |
| Direct filing | 2 | 2 | 0 | 0 |
| Matched plan alone | 9 | 1 | 0 | 8 |

A recorded flight under the proposed ordinary address cannot confirm
any of these 32. In particular, flight schedules alone cannot verify
the eight unchecked matches. The [filing checks](rule_checks.md#which-address-does-a-filed-registration-support)
test this source separately on ordinary aircraft.

The three largest unchecked answers account for **1,676 of the
38,969 assigned flight rows (4.30%)**. The case with 614 flights
has 76 shared routes, compared with at most 25 for the competing
aircraft. The one with 481 flights shares 17 routes and a base.
In the case with 581 rows and no ordinary flights, two filings
reported a registration on the same day. All 28 position
comparisons on those filings were within 117 m and 67 ft of
the alias track. That day alone cannot verify the full history.
The local study records all three checks in
`review/large/README.md`.

We also compared the previous unseeded `local-study/final/accepted.csv`
with the new `uncontested.csv` on the same flight counts per address.
The table applies the same expanded reference set to both exports.
The 159 untested additions are a major source of uncertainty. Of the
177 additions, 44 belong to the largest group and 103 point to ordinary
addresses already present in the old list.

| Change from earlier result | Addresses | With reference | Agreed |
|---|---:|---:|---:|
| Same answer | 354 | 202 | 202 |
| Different target | 2 | 0 | — |
| New answer | 177 | 18 | 17 |
| Withheld earlier answer | 12 | 3 | 3 earlier answers |

To check sensitivity to the inputs, we looked for the 177 new answers
in the `uncontested.csv` files from the replays. Withholding filings
left 124. Hiding registration broadcasts as well left 102. Hiding all
PIA callsigns and filings left 74, including 37 from the largest group.
None of these replays changed a target among the additions. This measures
reliance on the available information. Reusing the flight records can
also reproduce an error.

The five main masks and the test outside the training address range
only made assignments by `history` or `model_history`. These methods
account for 156 of the 533 real lookups and 11 of the 177 additions.
The following table compares the method mix. The two artificial tests
use all counterparts present. For these columns a dash means that the
test made no assignments by that method. “Other” groups 40 methods.

| Method | Lookups | New | Reference agreement | Main masks, correct / assigned | Other range, correct / assigned |
|---|---:|---:|---:|---:|---:|
| Registration | 228 | 18 | 188 / 188 | — | — |
| History | 148 | 3 | 17 / 17 | 2,291 / 2,292 | 3,096 / 3,101 |
| History model | 8 | 8 | — | 274 / 274 | 603 / 604 |
| Sequence or trip | 57 | 57 | 2 / 2 | — | — |
| Callsign series | 13 | 13 | 0 / 1 | — | — |
| Fleet schedule | 10 | 10 | 1 / 1 | — | — |
| Other | 69 | 68 | 11 / 11 | — | — |

The flight histories in the tests can be useful even when a PIA has
no reference. The high scores cannot be applied to the entire lookup
list. [Other controls](controls.md) use different patterns, and
[checks on specific rules](rule_checks.md) address sequences, repeated
service IDs and changes in registration.

The [recording gap test](rule_checks.md#what-if-the-recordings-stop-around-a-change-of-address)
uses anonymous histories with nearby ordinary flights removed. Its
separate group gave 535 correct assignments out of 557 on 8,075
aircraft. With this gap, most of the errors came from category A7.
Two tests keeping every flight at a single change of address found
1,317 / 1,320 and 2,039 / 2,043 correct. The availability of records
around an address change matters even with a long flight archive.

The registration checks exclude 4 of the 537 identities. Three have
contrary registrations, including two disagreements in the expanded
comparison. One falls outside the supported registration period.
The decision to add these checks followed error analysis. Under independent binomial
sampling, 219 / 220 (99.55%) would have a one-sided 95% lower
limit of 97.86%. This calculation cannot account for selection by
available evidence or correlated errors.

| Days with a registration | Eligible | Identities, agreed / checked | Uncontested, agreed / checked |
|---|---:|---:|---:|
| Two or more | 161 | 160 / 160 | 160 / 160 |
| One | 34 | 28 / 30 | 28 / 28 |
| Historical reference only | 39 | 31 / 32 | 31 / 32 |

`comparison_by_reference_days` counts a filing and a broadcast on the
same UTC day once. Historical references supply no dates for this check.

The service-ID run assigned 374 addresses. It agreed on 133 / 134
tested assignments (99.25%). The blind run with all PIA callsigns and
filings hidden agreed on 122 / 123 (99.19%). Under independent
binomial sampling, the one-sided 95% lower limits would be 96.51%
and 96.20% respectively. The two tests overlap.

Of 324 blind assignments, 321 matched the full run, 1 changed
target and 2 appeared only in the blind run. Removing ordinary
histories for 166 reference targets left 0 assignments on 214
addresses. For the expanded comparison, removing 181 targets
left 1 on 234. Of the remaining assignments,
1 kept the original prediction, 0 changed target
and 0 had previously been withheld.

An ordinary history was already missing for 29 of the
234 addresses in the expanded comparison. The full run assigned
25 of those and agreed with 24. A filing can still identify
an absent aircraft. The fraction missing for aliases without direct
evidence is unknown.

### Which methods have comparable schedule tests?

For each lookup, we also checked the [schedule replays](../../outputs/pia/extended-study/review/schedule-support/README.md).
Each replay imitates the order of address changes on a different
aircraft whose address is known. A comparable return uses the same
method and the same availability of ordinary histories and meets
the same interval conditions. Registration comparisons require
a broadcast registration as the only source on the real case and
a registration day in the replay. A proposal based on a flight plan
therefore gets no credit for a simulated registration broadcast.

| Lookup method | Assigned | Reference available | Comparable schedule | Both | Neither |
|---|---:|---:|---:|---:|---:|
| Registration | 228 | 188 | 95 | 92 | 37 |
| History | 148 | 17 | 143 | 16 | 4 |
| History model | 8 | 0 | 4 | 0 | 4 |
| Sequence | 50 | 1 | 17 | 0 | 32 |
| Additional trip | 7 | 1 | 0 | 0 | 6 |
| Other | 92 | 13 | 0 | 0 | 79 |
| **All** | **533** | **220** | **259** | **108** | **162** |

The 1,342 comparable returns in the earlier replays all agreed with
their known source. They do not establish that the original aircraft
was identified correctly. Many other methods have [separate tests](rule_checks.md).
Of the 177 new matches, 136 have neither comparison in the table.
The [method counts](../../outputs/pia/extended-study/review/registration-periods/filings/methods/summary.csv)
use the 533 retained answers. Of the 162 with neither comparison,
92 also have no reference for any other alias assigned to the same
ordinary address.

### What happens if we accept weaker proposals?

Take the 93 unresolved catalogue addresses with flights and a rejected
`weak_evidence` candidate. Rank the first choices by decreasing score
and break ties by ascending PIA address. Compare each addition to
the same expanded references as the 533 lookups. No scoring rule,
interval check or joint assignment is rerun in this simulation.

| Proposals added | Coverage of 741 | Agreed among additions | Agreed overall |
|---:|---:|---:|---:|
| 0 | 533 (71.93%) | — | 219 / 220 (99.55%) |
| 23 | 556 (75.03%) | 0 / 2 | 219 / 222 (98.65%) |
| 60 | 593 (80.03%) | 1 / 6 | 220 / 226 (97.35%) |
| 93 | 626 (84.48%) | 1 / 7 | 220 / 227 (96.92%) |

At 593 matches, at most five can be wrong to reach 99% precision.
Six already disagree with references. The references can be wrong
and 367 matches would be untested. These comparisons give little
support for filling the gap by lowering the score cutoff.
See `weak_evidence_sensitivity` in `metrics.json` from a full evaluation.

## How many aircraft fit the same stops?

The original airport comparison used the earlier 534 catalogue
lookups, including the later exclusion. The 93 weak proposals
are unchanged.

We checked whether a wider search of the flight histories could recover
the 93 addresses with weak evidence. We used all 205,866 ordinary
addresses. Each comparison requires two ordered, non-overlapping histories
with compatible emitter categories. An unknown category can match any
other. Each time the flight sequence changes address, the previous
landing and the next departure must be at the same airport for us to
count a connection. There is no time limit in this test.

| Requirement for a pair | Aliases out of 93 | Pairs | Aliases where the solver’s leading proposal qualifies |
|---|---:|---:|---:|
| One or more connections | 93 | 12,651 | 93 |
| Two or more connections | 76 | 4,649 | 41 |
| At least two changes, all connected | 47 | 802 | 26 |
| All connected, two or more different airports | 3 | 4 | 1 |

The wider search found 62 extra pairs with two or more connections.
For every one of the 76 aliases the original candidate search already
found at least one such pair. It also found all four pairs in the last
row. Of seven weak cases with a usable reference, just two had any
connection to the reference address and only one had two or more.

The same test found a different fully connected aircraft at two or
more airports for six of the 534 lookups. Two of the 11 alternative
pairs overlap other assignments. Even the shortest change took more
than 22 hours. Allowing all connections at a single airport and
requiring a shared route instead yields 568 alternatives for 125
lookups. A shared route can be flown by many aircraft based at the
same airport.

Among the 157 lookups from the history rules, 46 had exactly one
connection and 47 connected at every change across at least two
airports. Even this latter pattern can give errors. It occurred in
9 of 52 distinct wrong answers in the [masked trials](controls.md).
These trial counts describe errors found under several conditions.
They do not estimate precision on the catalogue.

The local study records each comparison, the original candidate
search and counts by alias in `review/airports`. See
[repeated connections at home](controls.md#repeated-connections-at-one-airport)
for controls that preserve whole trips.


### Does the aircraft stop in the same place?

For 10,972 possible pairs every change connected at an airport.
We checked all 19,850 changes using the direct ADS-B traces closest
to the flight endpoints. Only 8,478 had usable positions on both
sides in the right order. We found 86 pairs with ground positions
within 30 m at least once. After requiring reported speeds of at most
one knot on both sides, 19 pairs remained. Five of those involved the
same unresolved alias with five different ordinary aircraft.

A stricter test required at least three slow reports within 10 m of
each endpoint, spanning at least ten seconds on each side. Only five
pairs passed within 30 m. The solver already selected all five.
The local study gives the counts and reproduction steps in
`review/airports/README.md`. This test left the assignments unchanged.

### What if the airport codes differ?

We checked all 135,351,752 combinations of an observed catalogue
alias and an ordinary address with an ordered history. For each of
79,699,433 pairs without overlaps we allowed nearby endpoints to
connect across a change of address. This reproduced all 67,719
category-compatible pairs with at least one exact airport connection.

Requiring a change within 5 km added 613 pairs for 86 unassigned
aliases without an exact airport connection. None of the 49 pairs
with a usable reference agreed. With 30 km of tolerance we added
27,740 pairs, just one of which agreed with a reference.

A stricter test required two close connections at sites at least
25 km apart and an airport match or proximity at every change.
It recovered 44 existing assignments, including 22 of 22 agreements
where comparison was possible. Three of the four other proposals
involved aliases with evidence of registration changes. In the
fourth, the nearby endpoints were airborne on both occasions.
This test did not establish a new assignment.

We also checked gaps during ordinary registration changes. Of
33 blocks of flights that fit a gap of up to 30 days by route
and category, **24 conflicted with a flight elsewhere** in the
same histories. Only one of the remaining nine blocks covered
the whole alias history. The solver already identifies it. See
`review/airports/coordinates/README.md` in the local study for
the individual tests and how to repeat them.

## What the position check covers

The [position check](study.md#historical-cutoffs-and-independent-checks)
uses 791 local observation dates. It tests consecutive reports with a
change of address in at most 24 hours. Count each assignment once in
the first applicable column. The last column is a subset of those with
a direct comparison to the proposed ordinary address. Tests include
crossings of midnight UTC.

| Lookup list | Assigned | With ordinary address | Only with another alias | No comparison | With ordinary address within 30 seconds |
|---|---:|---:|---:|---:|---:|
| Catalogue with a reference | 220 | 79 | 2 | 139 | 13 |
| Catalogue without a usable reference | 314 | 79 | 14 | 221 | 5 |
| Whole catalogue | 534 | 158 | 16 | 360 | 18 |
| Outside the catalogue | 20 | 1 | 0 | 19 | 0 |

There were 1,134 transitions within 24 hours across 175 of the 554
lookups, including 247 transitions across midnight. None exceeded
1,500 km/h plus a 50 km allowance. Some position observations also
support the match itself. A compatible journey can be coincidental, and
a comparison between aliases alone cannot verify their ordinary address.
The table measures the reach of this conflict check. Read
`uncontested_identities.travel_coverage` in `positions.json` for the
counts and `uncontested_timelines` for results without overlapping legs.

The one disagreement in 220 comparisons involved a reference pair
that failed both position checks. This can indicate an error in the
reference, a reused address or a bad observation. We still count it
as a disagreement.

Four other lookups have conflicting reports, each naming two ordinary
addresses. We tested both pairs for each alias separately, without
grouping aliases together. The last two columns can count the same
pair. The speed test includes crossings of midnight. The 30-second
check is within each UTC day.

| Reported ordinary address | Pairs | Checked within 24 hours | Failed speed test | Over 50 km apart within 30 seconds |
|---|---:|---:|---:|---:|
| Same as the lookup | 4 | 0 | 0 | 0 |
| Other report | 4 | 1 | 1 | 1 |

See `uncontested_identities.including_broadcasts.conflicting_reports`
in `positions.json`. A missing or compatible comparison cannot confirm
a match. None of these four lookups contributes to the 219 agreements
or the 220 comparisons.

### Short intervals between position reports

We looked for overlooked changes of address across the 777 aliases
and the 467 ordinary addresses in the lookups or leading proposals.
For each pair containing an alias, we compared consecutive reports
at most 90 seconds apart. Of 213,937,451 such changes, 99,870
passed a distance check allowing 1,500 km/h plus 3 km.

Twelve assigned pairs had nearby positions with consistent motion.
Six additional pairs passed one of the motion checks. Each also had
at least 12 airborne position changes that implied travel beyond
1,500 km/h plus 1 km. The one extra pair that passed the strict test
for continuity involved two aliases. The reports alternated hundreds
of times in minutes. Two aircraft flying close together can produce
what looks like a change of address.

This exploratory search gave no additional unrestricted assignments.
The smaller 1 km allowance was tested after inspecting the pairs.
See `outputs/pia/extended-study/review/seconds` for the measurements
and the checks on ground activity.

### Checking other US addresses and parking positions

The wider search compared the same aliases with every other observed
A-prefix address in those 791 position partitions. It found 19,946,877
nearby changes across 842,341 address pairs. There were 19 pairs with
similar airborne motion for catalogue addresses without a lookup.
Seventeen also showed excessive movement between nearby reports.

We looked for longer intervals at the same parking location. Of
650 possible unassigned pairs, 639 failed the flight overlap check.
Only two of the other 11 had precise stops within five metres and
a change in a day. One reproduced an existing date-limited answer.
The other involved a position used by 27 other addresses. In the
assigned group, 13 pairs passed the same test. All reproduced current
choices and 12 had usable references in agreement. None passed among
the known same-aircraft changes. The local study includes the details
in `review/seconds/all-us`.

### Can two addresses be transmitting at once?

The [direct position review](../../outputs/pia/extended-study/review/seconds/all-us/activity/README.md)
compared simultaneous movement over 791 dates. It had a shared day
or an overnight change within 24 hours for 155 of 534 catalogue matches.
Four showed repeated simultaneous reports. No match triggered a
separation flag. In the same-model controls 677 of 689 comparable pairs
of different aircraft were flagged. These controls were much more likely
to fly on the same dates. Two known different aircraft could even
pass all separation tests while broadcasting together.

In the 90-second search, of 62 distinct candidate pairs for unresolved
addresses, 55 had a large separation. Another four had repeated
contradictions, leaving three. One survivor already has a dated
assignment. Another used two registrations of a single serial, and
the third had simultaneous ground observations at a shared site.
We made no whole-address additions from this comparison.

### Can more position data eliminate competing aircraft?

We checked [all 67,719 airport connections](../../outputs/pia/extended-study/review/airports/positions/README.md)
on 808 dates, including dates outside the flight table.
We counted three simultaneous observations more than 5 km
apart on one UTC date as evidence against a continuous
timeline. Require each pair of direct ADS-B reports to be
at most two seconds apart, and the three observations to
be at least 15 seconds apart.

Of 1,847 pairs that failed this test, only 915 failed on
a date with a recorded departure or arrival for both
addresses. Of the 1,847, 262 failed only after October 23,
the end of the original flight period. Later observations
can refer to different uses of an address.

| Test on the current assignments | Pairs | Comparable | Repeated simultaneous reports | Repeated separation | Any activity warning |
|---|---:|---:|---:|---:|---:|
| Catalogue lookups | 533 | 156 | 4 | 0 | 0 |
| Other lookups | 20 | 1 | 0 | 0 | 0 |
| Two aliases assigned to the same target | 1,870 | 15 | 0 | 0 | 0 |
| Weak leading proposals | 93 | 18 | 2 | 2 | 3 |
| All airport connections | 67,719 | 30,782 | 1,956 | 1,847 | 7,870 |

Comparable means the addresses had direct positions on the
same day or a change in reports within 24 hours across dates.
A small fraction of the assignments were transmitting at
the same time. Even all the available dates could miss an
incorrect choice.

On [23 dates from ADS-B Exchange and OpenSky](../../outputs/pia/extended-study/review/airports/positions/supplement/README.md),
five of which were absent from the main source, a further
180 airport pairs showed repeated separation. The combined
count reached 2,027. Neither feed added a registration from
the flight IDs on the 786 addresses we checked. Two aliases
with no direct reports on their original flights gained
in-flight observations. Both already had a lookup.

### When is one candidate still too many?

We [combined all three sources](../../outputs/pia/extended-study/review/airports/positions/choices/README.md)
with the timing and category checks. We also removed options
with a conflicting flight on another alias assigned to the
same target. Of 67,719 airport pairs, 55,230 remained.
The correct aircraft can be absent from this list. Of 131
withheld aliases with flights, 14 had a usable reference.
Only two reference aircraft had even one eligible connection
to their alias before the extra checks.

Across nine airport requirements, 45 withheld aliases had
one remaining choice in at least one test. Five of the 45
had different answers under different requirements. Six had
a usable reference. **None of the six agreed.** Just two
cases that originally had several choices under a requirement
ended up with one. One was already a match limited to a date
range. In the other, three of ten changes connected, all at
one airport. Neither justified a new whole-address lookup.

### Would dropping flights without direct positions help?

The [flight omission tests](../../outputs/pia/extended-study/review/relays/removal/README.md)
preserved all 533 catalogue lookups after removing the 19 likely
relay flights before inference. Removing all 215 flights with
relayed positions and no direct position gave the same result.
The per-flight export still withholds the suspect rows.

Keeping only flights with direct positions removed 10,568
catalogue flights and left 398 assignments. Of 138 withdrawals,
35 were on aliases that lost no flights. One of the remaining
lookups changed target. The new target's flights would overlap
one of the omitted flights. In a separate [comparison of 54 possible
alternatives](../../outputs/pia/extended-study/review/relays/removal/alternatives/README.md),
19 had simultaneous direct positions too far apart to represent
a single aircraft. Missing observations cannot settle the other
cases.

Across the full study, 75 aliases with flight records lacked direct
positions on every flight. We [checked all 808 recording dates](../../outputs/pia/extended-study/review/population/updates/equipment/intervals/unobserved/README.md)
on those addresses. The only five with direct reports outside
the measured flights were outside the catalogue. Of the 55
catalogue addresses in this group, 24 have assignments covering
99 flights. On five assignments neither address had direct
positions. All five are supported by registrations.

### Can a timed route identify an aircraft?

The [route check](../../outputs/pia/extended-study/review/surveillance/eurocontrol/README.md)
compared 380.8 million timed points in the 11 local EUROCONTROL files
with direct high-altitude reports on 326 catalogue addresses.
In a separate test of known flights the strict rule recovered 829 of
840 with adequate direct coverage. It required at least three matches
over five minutes, within 30 seconds, 5 km and 1,000 ft.

One unresolved address followed a filed route for more than three
hours. Its 18 strict matches could not identify an ordinary address
because the route's registration field was blank. At wider tolerances,
17 other sustained matches supplied a registration. In all 17 cases
the two addresses were [transmitting in different places](../../outputs/pia/extended-study/review/surveillance/eurocontrol/positions/README.md).
Shifting observation times by a day also produced a strict match.
No lookup changed.

### How often the position check detects a wrong answer

We repeated this check on **52 distinct wrong pairings** in
[ordinary aircraft tests](controls.md#hidden-histories). An error
repeated with different proportions of missing histories counts once.
We allocated only whole UTC dates with an unambiguous address in the
masked flights. We could compare 26 of 52 pairs within 24 hours.
Only **two** failed the speed test. Those two account for all 131
implausible changes. Three pairs had same-day changes within 30 seconds,
of which two also failed the 50 km test.

Nine wrong pairings occurred even before we removed additional histories.
Five could be compared and none failed. Among the other 43, both
failures involved an alias at the end of a flight history. The known
correct counterparts had no conflicts, but the date split allowed
comparisons for only six of them. These selected errors illustrate
how easily an incorrect match can pass a position check. They do not
estimate the error rate on real PIAs.

### Hiding raw flight IDs in the blind replay

To check the blind run independently of the flight table filter, we
deleted the flight ID from every decoded PIA trace used by the equipment,
handoff and track conflict checks. We rebuilt the equipment samples in
an empty cache. All 11 CSV files matched the original blind replay
byte for byte and all equipment profiles were identical.

Removing IDs from the ordinary traces as well reduced the number of
catalogue assignments from 324 to 321. Two airborne changes and one
parking change require the ordinary address to broadcast its own
registration repeatedly. The three assignments had no comparison
label, so the result remained **122 agreements in 123 comparisons**.
The ordinary flight table still contained its original callsigns.
The scripts and comparison reports are in
`outputs/pia/extended-study/redacted-blind` and `redacted-aliases`.

### Checking the original callsign files

Of the 168 reports in `resources/pia/pia_broadcast_adsb.csv`, 40
registrations convert back to the PIA itself. Of the remaining 128,
113 have a lookup and all 113 agree. These include 110 already in the
expanded comparison and three with conflicting reports.

Sharing a flight number gives a different result. Deduplicating
`real_and_pia_icao_equal_callsign_close.csv` by address pair leaves
17 pairs for 16 of the 534 lookups. Twelve pairs match the lookup.
The other five concern four aliases. Four pairs appear over 50 km
apart within 30 seconds on at least one of the 791 dates. For the
fifth pair we checked both address buckets on the reported date.
They were about 13,000 km apart in just over two hours.

These are checks on individual reports. To reproduce the travel test,
create a separate `PositionAudit` for each pair and call `check_day` in
date order, including both address buckets. A conflicting position on
another day can also reflect reuse of an address. We keep the original
reference disagreement in the total.

### Registrations with extra dots and @ signs

Three additional strings in the alias callsigns look like valid
registrations with extra characters at the ends. They agree with three
existing answers. Two appeared in four direct ADS-B reports each
within a single flight. Neither of these two aliases has a usable
reference. The third string appeared in one ground report.

In the [additional format check](../../outputs/pia/extended-study/review/references/characters/README.md),
the same two formats yielded 156 direct reports from 47 ordinary
transmitters. The parsed registration corresponded to the transmitting
address on 44 of those 47. All three disagreements were single
reports. All 17 ordinary transmitters seen on multiple dates agreed.
The strings prompted this test. A repeated report can echo the same
input. Keep these observations out of the reference counts.

Removing the strings left all 716 decision records unchanged. Treating
them as registrations gave the same three targets but withdrew a
different lookup with 386 flights. Forcing two additional assignments
in a group of 12 changed the airport comparison on the next change
of address. [Both feasible schedules](../../outputs/pia/extended-study/review/references/characters/report/fleet.csv)
already placed the affected alias on the same aircraft. A third
aircraft could still have been missing from the group. The lookup
stays in the original results and has no usable reference.

### What if any address can compete?

We repeated the lookup after adding 53,936,710 flight rows for 129,655
ordinary addresses outside the original A prefix. All 1,024 source
files were already local. This broadens the possible competitors.
The register, fitted measurements and other inputs still reflect the
original study. We kept the same 741 catalogue addresses.

| Decisions | Original | Wider search | Same target | Withdrawn | Switched or added |
|---|---:|---:|---:|---:|---:|
| Lookups using flights alone | 336 | 333 | 333 | 3 | 0 |
| Lookups using all study inputs | 534 | 533 | 533 | 1 | 0 |

The full comparison kept every field of the 533 retained lookups.
It withheld one assignment when an additional address transmitted
the same registration on two dates. The withheld lookup agrees with
a reference. See the [address entry check](#checking-address-entry-errors).

For 438 of the 534 original lookups, some additional aircraft made at
least one matching airport connection without overlapping flights.
None connected at every change across two or more airports. One
additional address scored above the usual history threshold. It
differed from the alias by one bit and appeared on a single flight.
That flight filled a gap in the combined itinerary of the alias and
its accepted target. All 336 flights fit together without overlap.

Of the 664 catalogue addresses with flights, nine had no identified
US airport at either end of any flight. None had a lookup in either
run. We retained these nine in all coverage counts. The wider study
is in `outputs/pia/extended-study/review/global`.

### One-bit changes

For nine of the 534 assignments, the proposed address and the PIA
differ by one bit. These cover 345 flight rows. Four have a usable
reference and all four agree. Five have direct transitions between the
two addresses within 30 seconds and 500 metres. One without a reference
matched 64 of its 72 flights to local airline records on 24 dates under
the proposed address. The schedule check is incomplete. These checks
overlap and do not establish why the alias was transmitted.

Removing all nine would leave 525 lookups (70.85%) and 518 compatible
timelines (69.91%). Only two of these nine have overlapping records.
Do not confuse them with the nine lookup pairs excluded by the
timeline check. `review/evidence.csv` reports the number of differing
bits as `address_bit_difference`.

A separate search found 3,064 alias and ordinary address pairs sharing a
specific service number. Of these, ten differ by one bit and six by two
bits. They involve only 11 aliases. Ten already have lookups. The other
has a consistent airline report on all seven flights over four dates.
One ordinary flight appears to overlap. The airline records show three
consecutive legs by the same aircraft, with the middle leg under the
alias. The start and end of the long record and both ends of the middle
leg agree with the airline records within 55 seconds. This could be a
record spanning several stops. We keep the flight attribution separate
from the PIA assignment count.

In controls from the same carrier and months, complete matches across
seven flights and at least three dates recovered 497 of 752 recorded
addresses without a disagreement. Swapping one flight for a flight by
another aircraft gave zero complete matches across 752 trials. The
looser criterion of 64 out of 72 flights on at least 24 dates agreed on
440 of 441 matches among 762 aircraft. It also accepted 29 of 762
mixed groups. The local `airline/checks` and `review/service-neighbors`
folders include the controls and replay instructions.

The [one-flight test](../../outputs/pia/extended-study/controls/one-flight/README.md)
examines a separate one-bit lookup on a scheduled flight and measures
the rate of similar connections involving other aircraft.

### Checking address entry errors

A short numerical change to an address can suggest a comparison.
For each address, we checked for a missing digit, one changed digit or
a swap of adjacent digits in octal, hexadecimal and decimal. There
were 24,059 pairs with observed ordinary histories across the 777
addresses. Fourteen pairs reproduced a lookup. Of 6,300 pairs involving
an unresolved catalogue entry, only 13 had a shared specific flight ID,
matching registration or connecting stop in under five hours. These
represented 12 catalogue entries.

Eight of the 13 had overlapping flights. Three had repeated
direct positions more than 5 km apart within two seconds. In nine pairs at
least one address lacked direct reports on the relevant dates. Including
other sources for these nine found five pairs with positions on the
same trajectory. One also had repeatedly separated reports. In the
other four, the apparent address can be explained by relayed reports.
Our review produced no additional whole-address assignments.

We also tested for short edits outside the PIA population. We excluded
all registrations seen on PIAs. Among 839 different-address claims in
the extra flight histories, 23 matched deletion of a single octal
digit. In 1,000 permutations of the same names within emitter category,
the maximum was five. Repeated name claims on separate dates
sometimes point to a different aircraft. In the local
`review/transcription` folder, the replay with names hidden separates
the evidence in the schedule from copying an identifier. Neither
test establishes the identity of a PIA.

The [flight export](../../src/pia/pia.md#evidence-for-individual-flights)
adds a separate check on every flight interval. Nineteen rows without
direct positions have relayed positions consistent with aircraft one
bit away. Only three had a lookup. Their individual assignments are
blank in the individual flight export. The 19 other flights of
the same alias retain their lookup. This exclusion affects only
individual flights.

### Distinctive route combinations

A wrong answer in a registration-change replay had one connecting
change, no shared flight number, a positive equipment score and nine
shared routes. We found eight actual history lookups with those
characteristics and at least nine routes. Just one has a usable
reference. In each case, no other ordinary address covered the
whole set of common routes. In four cases an alternative shared as
many routes or more in a different combination.

Across 157 actual history and model-history lookups, 142 had a
common route. Of these, 75 had another address flying the full set
and 58 had such a competitor without an interval conflict. Six of
nine errors with one connecting change and at least nine routes
across four control groups also had a unique set of shared routes.
This was a follow-up on an error. Keep this evidence for review
only. See `review/route-reuse` in the local study.

### Selective calling codes in the filings

We checked whether a radio code (SELCAL) paired with the filed aircraft
model could resolve more addresses. We required each combination on at
least two dates and two flight identifiers for each address. Of 11,541
combinations on ordinary aircraft, 412 occurred at more than one address.

For a chronological test, we searched reports before July 1, 2026 for
the 9,847 ordinary addresses with enough reports from that date onward.
Of 8,657 unique matches, 8,565 agreed with the later address (98.94%).
If the actual address were missing from the earlier reports, 442 of
9,847 queries would still produce a unique alternative.

Using all 307 available dates, 74 catalogue entries had enough reports.
For 59 there was a single ordinary candidate. It agreed with 54
published lookups and disagreed with three. The other two had no lookup.
The solver does not use these suggestions. The local
`review/selcal` folder includes the counts and replay instructions.

[Direct positions](../../outputs/pia/extended-study/review/selcal/positions/README.md)
rule out two of the three differing suggestions for a continuous
timeline. In the third case the suggested aircraft and the alias
shared no recorded flight date. All three current lookups have
direct registration support. Of the 442 alternatives when the
true address was removed, 162 had no detected position conflict.
For 129 of these no direct comparison was possible.

The [check across all available dates](../../outputs/pia/extended-study/review/airports/positions/README.md#what-did-checking-more-dates-add-to-the-radio-code-test)
found 11 more conflicts beyond the original flight dates.
Of the 442, 151 remained after the repeated separation test
and 134 after the other activity checks. Of those 134, 114
had no position comparison.

### Reviewing assignments without usable references

Of the 159 new answers without a usable reference, 84 point to an
ordinary address for which another alias has an agreeing reference.
The remaining 75 point to 57 ordinary addresses and cover 4,875 flight
rows. They have neither a reference of their own nor an agreement
elsewhere in their group. Checking these 75 would address a specific
gap in the evidence. It would leave uncertainty about the rest of
the list, including large groups that share one source of evidence.

The private study includes `review/evidence.csv` and a field guide in
`review/README.md`. The table shows which lookups depend on other
answers, change when the observation window moves or disappear when
dates are withheld. It also identifies possible registration changes.
Use it to investigate individual decisions. Keep this table separate
from anyone supplying answers for the
[independent review](#independent-audit-of-the-accepted-list).

### How much do review flags change coverage?

Across 534 lookups, 13 raised a flag on at least one radio, movement
or airport speed check. Seven other lookups changed target in at
least one [sensitivity test](replays.md). Six changed in tests that
removed about one tenth of the calendar and one when we used a
shorter history. An abstention does not count as a different target.

| Pairs set aside for review | Remaining lookups | Compatible timelines | Reference agreements |
|---|---:|---:|---:|
| Any measurement flag | 521 (70.31%) | 513 | 216 / 217 |
| Any change of target in those replays | 527 (71.12%) | 518 | 218 / 219 |
| Either | 514 (69.37%) | 506 | 215 / 216 |

None of these choices removes the known disagreement. For 154
assignments none of the measurement checks could make a comparison.
Excluding positive flags retains these 154. The study records these
checks in `review/evidence.csv` under `any_measurement_flag` and
`different_in_replay`. We kept the solver output unchanged.

## Checking radio settings near a change of address

An independent script reads two settings from direct ADS-B reports on
the dates with local measurements. It compares the pressure setting at
or above 20,000 feet and how selected altitudes near whole thousands
of feet fall on a 32-foot reporting grid. For pressure, the daily value
is the fraction of readings at 1,013.6 hPa among readings of 1,012.8
or 1,013.6. For selected altitude, it is the fraction rounded up, keeping
each nonzero remainder of the nominal altitude modulo 32 separate.

The script requires at least 15 observations per field and UTC date,
and three dates with that field on each side. It flags differences of
at least 90 percentage points. The primary check uses the three dates on
each side nearest the other history, with one vote per date. It also
checks the mean over all dates. Different fields can have different
closest dates.

All 50,736 requested address-days were readable. Of 534 lookups, 305
could be compared, including 156 with no usable reference. Among the
159 unverified additions over the previous solver, 67 could be compared.
No lookup reached the threshold on the nearest dates. Two had a pressure
difference above the threshold over the full period. Both had a difference
of zero on the nearest dates. The closest readings were 7 and 34 days
apart respectively.

### How often do different aircraft share these settings?

We froze the thresholds, paired 4,000 other ordinary addresses by
manufacturer and model and checked 24 dates per address. Each pair
had distinct serial numbers and aircraft identifiers in the register.
No aircraft appeared in two pairs. We compared the two aircraft, then
split each aircraft's history in two to measure how often its own
settings changed. All 96,000 address-days were readable.

| Comparison | Tried | Enough readings | Flags on nearest dates | Flags over all dates |
|---|---:|---:|---:|---:|
| Same aircraft, first 12 dates against last 12 | 4,000 | 1,567 | 1 | 0 |
| Same aircraft, alternating blocks of four dates | 4,000 | 1,626 | 0 | 0 |
| Different aircraft of the same model | 2,000 | 771 | 30 | 30 |

The nearest-date test flagged only 30 of 771 comparable pairs of
different aircraft (3.89%). Restricting the comparison to pairs with
readings at most 35 days apart left 30 flags in 758 comparisons of
different aircraft and none in 746 chronological or 1,419 alternating
comparisons. These checks reuse the same aircraft. They cannot tell
us how many of the 534 real lookups are correct.

To check the real assignments, use the following command. The saved
ordinary comparisons and their reproduction instructions are in
`$out/settings/controls` in this study.

```bash
.venv/bin/python scripts/pia/audit_settings.py \
    --assignments "$out/final/uncontested.csv" \
    --measurements "$measurements" --trace-root "$traces" \
    --output "$out/settings"
```

The settings check only supplies review flags. A crew can change a
setting and different aircraft often share the same settings. The check
uses some of the same flights as the solver.

### Comparing reported movement

A second check compares the changes in position and altitude with the
reported speed, direction and vertical rate. We used daily measurements
from direct reports and no flight identifiers. We split the same 2,000
pairs of ordinary aircraft into 800 pairs for fitting, 400 for choosing
a threshold and 800 for testing. Each pair stays together. We chose
the threshold to flag at most 0.5% of comparable histories of the same
aircraft in the calibration set. It flagged 3 of 734 there.

For aircraft A and B, we compare the first half of A's observations
with the second half of A's and then with the second half of B's. We
repeat both comparisons starting with B. We also repeat the test
using alternating blocks of four dates. Counts come from the same 800
test pairs. The rows and the two directions share observations.

| Test | Same aircraft flagged | Different aircraft flagged |
|---|---:|---:|
| First 12 dates against last 12 | 9 / 1,425 | 112 / 1,338 |
| Alternating blocks | 1 / 1,438 | 91 / 1,346 |

The chronological comparison flagged 0.63% of the same aircraft
and 8.37% of different aircraft of the same model. Even when both
comparisons were possible, the same aircraft scored closer in only
937 of 1,334 cases. That limits the value of a close match.

We then tried the same check on the
[1,246 real changes of registered address](rule_checks.md#real-registration-changes).
It flagged 17 of 830 comparable pairs on the same recorded airframe
(2.05%). This test uses two actual addresses per aircraft. The gap
can span a change of equipment or flying patterns.

For the real lookups we compared up to 12 dates on each side nearest
the other history. Of 534 pairs, 363 had enough observations, including
196 with no usable reference. The check flagged six, all without
a reference. Three were flight history matches and three depended
on matched filings. Four were also in the earlier solver's output.

These flags were sensitive to dates. All five pairs with enough
measurements on another set of dates fell below the threshold on
that second set. Using all dates left one flag. In that case, two
reported radio fields changed on the ordinary address. The five
latest dates gave a lower difference score than any five successive
observations among the 82 earlier dates. These comparisons were
chosen after seeing the flags. We retained the six assignments and
recorded the flags in the [review file](#reviewing-assignments-without-usable-references).
Withholding all six would leave 528 catalogue lookups and 519
compatible timelines. That change alone would leave the 219 agreements
and 220 comparisons unchanged.

We use this score only for review. It cannot supply a missing label.
The study stores the measurements, held-out results and instructions in
`outputs/pia/extended-study/motion`.

### Ground speeds near airports

We also checked whether an aircraft flew at similar ground speeds
on approach and after takeoff. We grouped direct reports by height
and by distance from the airport. For the same held-out aircraft,
the earlier and later dates differed enough to flag 6 of 1,442
comparisons. For different aircraft of the same model, the test
flagged just 87 of 1,359. It also flagged 28 of 828 real registration
changes on the same recorded airframe.

Among 534 catalogue lookups the test flagged 4 of 346 comparable
pairs. Two of those agree with a reference and two are unchecked.
The next 12 dates on each side supplied enough evidence to retest
two of the four. Neither flag repeated. Using every date in the
comparison table, one of 347 pairs exceeded the original threshold.
It was a different pair. We chose these additional checks after
seeing the original results. The solver uses none of the flags.
See `outputs/pia/extended-study/field-speeds` for the measurements,
control groups and date checks.

In tests with known answers, the speed check flagged just three of
25 measurable errors on ordinary histories and one of eight on
replays of assigned schedules. It also flagged 16 of 4,423 and six
of 1,625 measurable correct answers in those tests. Of 93 leading
weak proposals on the real catalogue, only 21 could be checked
and ten of them raised a flag. This is a warning about the risks
of taking more proposals. It gives no estimate for the remaining 72.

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
Of the 234 with an unambiguous comparison, the solver assigned 134 and
agreed on **133/134 (99.25%)**. The one-sided 95% lower confidence limit
under independent binomial sampling was 96.51%. On 117/118 tested
ordinary addresses, every assigned alias agreed. All 25 assignments
with a labelled peer in another group agreed. The test with only direct
filings as the reference gave 56/56 agreements among 81 eligible
addresses. These comparisons overlap.

The recommended lookup policy retained 386 assignments in this test.
It agreed on **127/128 (99.22%)** of its comparisons, a one-sided
95% lower limit of 96.35% under independent sampling. All aliases
agreed on 113 of 114 tested ordinary addresses. It retained 52
assignments with direct filing references and agreed with all 52.

## Independent audit of the accepted list

**No independent answers have been supplied.** The saved study has one
blind sample of 241 identities that includes all the cases needed for
the smaller reviews below. The solver's original predictions and the
results of other checks must stay hidden from reviewers. Missing or
inconclusive answers prevent a pass for the affected group.

The original population sizes in the table have fallen by one each.
The current lists contain 533 catalogue lookups, 524 compatible
catalogue timelines and 553 lookups counting outside addresses.
The [retention check](../../outputs/pia/extended-study/current/review/retained.json)
confirms that every retained pair, scope and group membership is
unchanged and that each list still allows at most five errors. The
number of mistakes in a subset cannot exceed the number in the full
list. This preserves the original test if **all** of its required
checks succeed. There are still 220 unanswered catalogue checks.

| Group in `lookup-groups.json` | Population | Random sample | All additions | Answers required |
|---|---:|---:|---:|---:|
| `catalogue` | 534 | 203 | 17 | 220 |
| `catalogue_timelines` | 525 | 203 | 8 | 211 |
| `including_outside` | 554 | 203 | 37 | 240 |

For this study, copy `precision-new-complete/sample.csv` to a separate
review file. Keep every row, even if an answer is unavailable. Fill in
`verified_icao` only from independent evidence for the indicated period.
A source used to produce the match can repeat the same error.
The following command checks the entire file and the three prespecified
subsets. It verifies the frozen populations, dates and sample membership.

```bash
check_pia_lookups() {
    .venv/bin/python scripts/pia/audit_precision.py \
        --assignments "$out/final/identities.csv" --include-outside \
        --audit "$out/precision-new-complete" \
        --retained-lookups "$out/current/uncontested.csv" \
        --lookup-groups "$out/final/uncontested.csv" \
             "$out/precision-baseline/conservative.csv" "$out/precision-audit" "$@"
}
check_pia_lookups --answers verified.csv
```

The top-level result covers all 557 identities. Read
`lookup_groups.catalogue` for the original primary test and
`retained_groups.catalogue` for the current lookup list. Each group needs all the relevant answers and **zero** disagreements.
The groups overlap. The bounds apply individually.

The [519 updated timelines](../../outputs/pia/extended-study/current/review/stability/README.md#which-timelines-stay-compatible-after-the-updates)
are a further subset of the original compatible group. Both allow
five errors. We verified the pairs and the population digests
against the original assignments using only the saved group totals
and the lookup files. All 211 original timeline checks still apply.
For the 499 that also have one recorded serial, five mistakes would
already exceed 1%. The original guarantee does not cover that list.

### Why these sample sizes work

Each list can contain at most five errors at 99% precision. The first
draw selected 204 of 520 catalogue timelines uniformly without replacement.
Expansions kept every assignment and scope, retained the entire sample
and included **every** new assignment before seeking answers. The
registration filter was chosen during development, independently of
the sampled addresses. It leaves 517 members of the original population
in the recommended lookup list, of which 203 are in the sample.

Conditional on that count, the 203 are a uniform sample of those 517.
If six assignments were wrong, the chance of observing zero errors would
be at most `C(511, 203) / C(517, 203)`, or 4.93%. Any mistake among the
additions is certain to be checked. More errors only reduce this probability.
This gives a one-sided 5% test of the fixed list. It requires independent
verification of the answers and makes no assumption that mistakes on
aliases of the same aircraft are independent. It says nothing about future
predictions.

### Freezing a new sample

For a different study, use `--assignments` and a fresh `--audit` directory
to draw once. To extend a frozen audit before review, add
`--extend ORIGINAL_CSV ORIGINAL_AUDIT`. The new export must preserve all
earlier pairs and scopes. The three `--lookup-groups` arguments identify
the lookup export, the **initial** population and its original draw.
Run once without `--answers` after extending the complete audit to freeze
these groups. Never redraw or choose a subset based on sample membership.

The following directories preserve the successive audits in this study.

| Stage | Catalogue timelines | Catalogue identities | Identities including outside |
|---|---|---|---|
| First draw | `precision-audit` (204/520) | — | — |
| First extensions | `precision-extended` (205/521) | `precision-identities` (211/527) | `precision-all` (231/547) |
| Prior release | `precision-timelines` (206/522) | `precision-lookups` (212/528) | `precision-complete` (232/548) |
| Frozen review | `precision-new-timelines` (212/528) | `precision-new-lookups` (221/537) | `precision-new-complete` (241/557) |

The [additional local reports](study.md#checking-the-inputs-and-the-references)
include later declarations and earlier dated predictions, historical
labels, overnight flights and checks on the raw speed measurements.
Keep their overlapping evidence separate from this independent test.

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
cache loaders and may request missing data. Keep it out of the
command above.

On the current implementation the command passed **1,802 tests**.
The [local adapter](../../outputs/pia/extended-study/integration/README.md)
also ran the six original integration tests with network connections
blocked and 963 daily files available. The simulator and all five
date windows passed. The longest window had 134 agreements among
135 resolved answers on 168 labelled addresses. This separate
flight-only test uses an older comparison file.
