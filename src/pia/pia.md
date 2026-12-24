# Privacy ICAO Address resolution

The resolver links a Privacy ICAO Address (PIA) to an ordinary aircraft
address during an observation window. Several aliases can point to one
ordinary address. A match says nothing about who was on board.

[Run locally](#run-locally) · [Methods](methods.md) · [Python interface](#solver-interfaces) ·
[Accuracy checks](#how-to-interpret-accuracy) · [Validation guide](../../scripts/pia/validation.md)

## 2025–2026 handoff explorer

[Run the Next.js explorer](../../scripts/pia/web/README.md) to follow
address changes on a timeline and map. Search by real or privacy ICAO,
registration or owner and inspect dated FAA and flight records. The Git
snapshot covers January 1, 2025 through December 22, 2026. The extended
study below uses a different window.

## Results from the local cache

[Interactive results](../../outputs/pia/extended-study/overview.html) · [Compare inputs and controls](../../outputs/pia/extended-study/current/checks.html) · [Current run](../../outputs/pia/extended-study/current/README.md) · [Unresolved cases](../../outputs/pia/extended-study/current/review/unassigned.csv)

**Use `outputs/pia/extended-study/current/uncontested.csv` for address lookups.**
Filter to `in_catalogue=true` to get **533 of 741 addresses (71.93%)**.
That covers **533 of 664 with flights (80.27%)**, accounting for
38,969 of 45,156 flight rows (86.30%). The [individual flight export](#evidence-for-individual-flights)
withholds three probable rebroadcasts from this total. It retains
38,966 lookup rows (86.29%).

**For a flight timeline**, also require `timeline_compatible=true`.
This leaves 524 of 741 (70.72%), or 78.92% of addresses with flights.
They account for 37,977 rows (84.10%) before the rebroadcast check
and 37,974 after it. Check `registered_serials`
before merging flights. In 18 of these cases, 11 ordinary addresses
have two serial numbers each. Two other cases have no usable serial.
A change of aircraft or a correction can produce a second serial.
Even one serial cannot rule out a change.

Requiring both compatible intervals and exactly one recorded serial
leaves **504 of 741** (68.02%), or 75.90% of addresses with flights.
These point to 320 ordinary addresses and account for
36,583 flight rows (81.01%), or 36,580 after the rebroadcast check.
Use this smaller list for an initial
review of possible flight merges.

**99% precision has not been established.** Of 533 matches, 220 have
a usable reference and 219 agree (99.55%).
The references favor identifiable aircraft, some share evidence with
the solver and the filter was developed after reviewing disagreements.
The other 313 have no usable comparison. More than 5 mistakes across
the list would miss the 99% goal.

| Export | Catalogue (741) | With flights (664) | Ordinary addresses | Interval check |
|---|---:|---:|---:|---|
| `uncontested.csv` | 533 (71.93%) | 533 (80.27%) | 340 | Check `timeline_compatible` |
| That file with the flag true | 524 (70.72%) | 524 (78.92%) | 333 | No overlaps |
| `identities.csv` | 537 (72.47%) | 537 (80.87%) | 344 | Check `timeline_compatible` |
| `conservative.csv` | 528 (71.26%) | 528 (79.52%) | 337 | No overlaps |
| `accepted.csv` | 535 (72.20%) | 533 (80.27%) | 342 | Respect scope dates |
| Previous solver | 368 (49.66%) | 365 (54.97%) | 292 | — |

The lookup list adds **165 addresses** compared with the previous
unseeded result on the same flight rows. Coverage rose by 22.27
percentage points. It preserves 354 answers, changes two, withholds
12 and makes 177 new assignments. The flight count increased by
8,209 rows. **Only 18 of the 177 new assignments have a usable
reference. Of those, 17 agree.** The overall reference agreement
largely measures addresses that were easier to resolve.

| Flights per address | Addresses | Lookups | Coverage |
|---|---:|---:|---:|
| 0 | 77 | 0 | 0.00% |
| 1 | 49 | 31 | 63.27% |
| 2–9 | 172 | 126 | 73.26% |
| 10–29 | 109 | 84 | 77.06% |
| 30–99 | 187 | 165 | 88.24% |
| 100+ | 147 | 127 | 86.39% |

### Changes since the previous study

The earlier study in `outputs/pia/extended-study/final` has 534
catalogue lookups. The current study in `current` withholds one
history assignment covering 62 flights. The registration changed
on an aircraft using an address that was subsequently reused.
Neither the register dates nor the ordinary flight dates support
the proposed period. The [registration checks](methods.md#what-counts-as-a-match)
can withhold an answer without suggesting a replacement. The 533
retained assignments all have the same targets and reasons as before.

A [further registration check](../../scripts/pia/rule_checks.md#consecutive-aliases-at-a-change-of-registration)
can withhold a match when two consecutive aliases could belong on
the same side of a change of registration. It changed no assignments,
including the 20 outside the catalogue. [Both inference and the full
evaluation](../../outputs/pia/extended-study/review/registration-periods/neighbours/implementation/README.md)
reproduced the saved lookups.

The solver also checks for gaps in the flight feed when matching
a sequence of aliases. It skips unnecessary history comparisons while
preserving every competing address when counting route and flight
number use. The [performance checks](../../outputs/pia/extended-study/review/runtime/README.md)
compare the same inputs and require identical results.

### Coverage beyond the catalogue

The denominator comes from
`resources/pia/all_pias_observed_2024-01-01_2026-08-26.csv`.
The local cache contains 67,426,444 flight rows after filtering,
with 205,866 ordinary addresses and departures on 1,022 UTC dates from
January 1, 2024 through October 23, 2026. There are 1,024 daily files.
October 14–16, 2025 have no file, and the files for May 5–6, 2026 are
empty. See `flight_calendar` in `metrics.json` for date coverage. The
study also reads local flight plan updates through December 10, 2026.

Of 36 additional PIAs with flights, 20 have a lookup. Including
these additional addresses gives the following totals.

| Population | Full | Conservative timelines | Identities | Uncontested | Uncontested timelines |
|---|---:|---:|---:|---:|---:|
| 777 addresses | 555 (71.43%) | 548 (70.53%) | 557 (71.69%) | 553 (71.17%) | 544 (70.01%) |
| 700 addresses with flights | 553 (79.00%) | 548 (78.29%) | 557 (79.57%) | 553 (79.00%) | 544 (77.71%) |

`coverage_by_population` in `metrics.json` gives each denominator and the
maximum number of errors compatible with 99% precision. Each address
counts once, regardless of how many flights it represents.

### What limits coverage

There are 77 addresses without a recorded flight. The full run accepts
2 of them on other evidence. **61 have no usable input.**
Even perfect resolution of every address with some input would reach
only 680/741 (91.77%) in this study. Some aircraft fly only under
an alias for the entire window. More flights on that same alias may
supply no information about its ordinary address.

We also checked 1,098 other local flight files, including older versions.
None contained a flight for those 77 addresses. We checked
[all 808 dates of extracted recordings](../../outputs/pia/extended-study/review/population/no-flights/README.md),
including positions without the PIA flag. Of the 77, 54 had
three or fewer position reports, including six with none.
Only two had direct ADS-B positions, each on a single day.
Neither supplied a usable registration in those reports. On
the 61 without usable input, none of the 140 positions carried
a flight ID.

Among those 61, 23 show signs of rebroadcast errors.
In the [radio check](../../scripts/pia/study.md#historical-cutoffs-and-independent-checks),
their reports matched another aircraft's trajectory under an
address differing by one bit. The check using the original
recordings reproduced 17 of the 23. It dropped conflicting
reports at the same timestamp on the other six. All 23 stay
in the denominator. A likely error in a report does not
identify an aircraft using a PIA.

The lookup list leaves 208 addresses unresolved. The table counts
each once, after the registration check and the separate overlap checks.

| Reason for withholding a match | Addresses | With flights | Flight rows |
|---|---:|---:|---:|
| No usable input | 61 | 0 | 0 |
| No candidate | 26 | 13 | 446 |
| Weak evidence | 93 | 93 | 4,552 |
| Unconfirmed callsign | 4 | 2 | 2 |
| Limited to a date interval | 3 | 3 | 344 |
| Contrary registration | 3 | 3 | 103 |
| Ambiguous registration period | 1 | 1 | 62 |
| Other rejections | 17 | 16 | 678 |
| **Total** | 208 | 131 | 6,187 |

Of the 208 unresolved addresses, 77 have no flights and 64 have only
one to nine. That leaves 67 with ten or more. Reaching 75% of the
catalogue requires 23 more reliable matches. **Reaching 80% requires
60 more.** Restricting further work
to the longer histories would mean solving 60 of those 67.

Even long histories can lack an identifiable change of address. Twenty
of the 93 weak proposals concern aliases with departures in both the
first and last 90 days of this study. They account for **3,248 of the
6,187 unresolved flight rows**. Two aliases alone account for 930 rows
and had departures in all 34 calendar months. The private study's
`current/review/unassigned.csv` records flight counts and dates at both ends
of the window.

All 93 weak proposals lack a registration candidate.
Only 41 of those 93 show two or more changes of address where the
next flight departs from the previous arrival airport. This is a
property of the leading proposal in `diagnostics.csv`. A
[wider search](../../scripts/pia/validation.md#how-many-aircraft-fit-the-same-stops)
found such connections for 76, often with many different aircraft.
Among the
60 highest-scoring weak proposals, six have usable references and
**only one agrees**. [Adding those proposals](../../scripts/pia/validation.md#what-happens-if-we-accept-weaker-proposals)
would lower observed agreement to 97.35%. In [earlier replays](../../scripts/pia/replays.md#what-happened-to-earlier-weak-proposals)
only 10 of 45 first weak proposals matched a later registration.

See `uncontested_identities.unresolved_by_reason` in `metrics.json` for
the individual rejection counts.

### What the longer flight history contributes

[Rebuilding the filings in each window](../../scripts/pia/replays.md#matching-filings-within-each-period)
gave **211 of 741** addresses with the year to December 22, 2026,
**351** with two years to that date and **533** with the entire
history. The latest 730 possible flight dates, ending on October
23, 2026, yielded **378**. Among 402 recently active aliases
the count went from 269 to 316. In 29 of the 47 gains
the alias had no extra flight.

With [direct filings and the current models](../../scripts/pia/replays.md#latest-one-and-two-years-with-direct-filings),
we followed the same 402 aliases with flights since December 22,
2025. Starting one year before December 22, 2026 gave 181 lookups,
two years gave 230 and starting January 1, 2024 gave 275. Adding
the remaining filing checks gave 316. Across the full catalogue
the corresponding counts are **186, 323, 487 and 533**. The local
flight data stop on October 23, 2026.

The [separate input comparisons](../../scripts/pia/replays.md#separating-earlier-flights-and-supporting-records)
show why earlier ordinary flights matter. Among the same 402, the
extra months of 2024 added 47 matches and withdrew two. Thirty
of the 47 had no new flight under that alias. Thirty-six required
the additional ordinary flights.

In a [replay ending on the same day](../../scripts/pia/replays.md#holding-the-last-day-fixed),
we kept the same 277 aliases with recent flights, hid the filings and
used weights fitted through 2024. A year of flights gave 117 answers,
two years gave 140 and all 1,022 active dates gave 160. More history can reveal
a change of address, introduce competing aircraft or expose a conflict.

The [dated study](../../scripts/pia/study.md#historical-cutoffs-and-independent-checks)
through August 26, 2026 gave 475 lookups. The current study keeps
472 of them, limits one to a date interval and withholds two
with conflicting registration reports. It adds 61 answers.
Through October 24 the count was already 533. All but one of
those remain. The full run limits one claim to a date interval
and adds a different alias using the aircraft type in a filing.
No continuing lookup changed target at either cutoff.

The October cutoff has the same flight count as the full study. It
excludes later plan updates and a type comparison available only for
the full window.

Of the 60 additions from August to October, seven appeared after
extending only the ordinary flights. Thirteen appeared after extending
only the PIA flights. A further 24 required both histories and 16
also needed updated supporting data. Twenty-three of the 60 gained
an answer without any new flight on that alias. In a separate
[extension with five extra flight dates](../../scripts/pia/replays.md#additional-days-on-the-current-solver),
the number of catalogue lookups fell to 529. Adding the available
November 8 radio data and refreshing the filing queries left
528 of 741 (71.26%). All 528 retained the same target. This later
period includes a gap of eleven days and an incomplete measurement
partition. Do not extrapolate a fixed monthly gain.

### Which file to use

Check the exported totals locally with
`python3 -I outputs/pia/extended-study/current/verify_release.py`.
This [consistency check](../../outputs/pia/extended-study/current/README.md#verify-the-saved-totals)
uses the saved study and the source catalogue. It requires Python
3.10 or later and reads no raw flight or position archive.

For an interactive comparison, open
`outputs/pia/extended-study/overview.html` locally with JavaScript enabled.
It uses only aggregate counts. Change the denominator, review exclusions
or number of assumed errors to see how the conclusions change. The
private study includes the code under `review/overview/current`.
[Compare inputs and controls](../../outputs/pia/extended-study/current/checks.html)
shows the effects of changing the inputs on the real assignments and
lets you compare known-answer tests on ordinary service users.

The recommended files and diagnostics are in
`outputs/pia/extended-study/current/`. See the
[decision rules](methods.md) for the thresholds and exclusions.

| Question | File and selection |
|---|---|
| Which ordinary address fits this PIA? | `uncontested.csv` |
| Can I combine their flight records? | Require `timeline_compatible=true` in that file and check for address reuse. |
| Which compatible timelines persist across later data updates? | [519 catalogue lookups](../../outputs/pia/extended-study/current/review/stability/updates/timelines.csv) and their [flight keys](../../outputs/pia/extended-study/current/review/stability/updates/flight-keys.parquet) in the original run. |
| What did the full model accept before stricter checks? | `accepted.csv`. Respect both scope dates on every dated result. |
| Why was a match withheld? | `diagnostics.csv`. A proposed address can still be rejected. |
| Is there only dated or partial evidence? | `registration_days.csv`, `handoff_days.csv`, `registration_changes.csv` and `overlap_links.csv` |
| What could I lose if one day's measurements, a whole profile or another aircraft's history were missing? | [Per-address counts](../../outputs/pia/extended-study/review/population/updates/omissions/exposure/report/lookups.csv) and [how to read them](../../outputs/pia/extended-study/review/population/updates/omissions/exposure/README.md). |
| How dependent is a match on these inputs? | [Per-address results](../../outputs/pia/extended-study/current/review/stability.csv) across [30 input changes](../../outputs/pia/extended-study/current/review/stability/README.md). |
| Which records still need review? | `unresolved_observations.csv` includes conflicting and unverified observations. |
| How were the counts calculated? | `metrics.json` includes denominators, coverage, comparisons and input settings. |

The nine overlap cases already appear in `uncontested.csv`. Keep
dated observations and changes of registration separate. Adding them
to the lookup count would mix different questions about identity.

### Evidence for individual flights

The local export in `outputs/pia/extended-study/current/per-flight` contains
`flights.csv` and `flights.parquet`. Each row comes from the exact
prepared flight table used for the evaluation. Keep ICAOs as strings.

| Evidence, in order | Column | Catalogue flight rows added |
|---|---|---:|
| Uncontested lookup after source checks | `lookup_icao` | 38,966 |
| Both endpoints within the accepted dates | `span_icao` | 344 |
| Registration supported on that UTC day | `day_icao` | 108 |
| No assignment | All three blank | 5,738 |

These sources cover 39,418 of 45,156 catalogue rows (87.29%). Filter
on `in_catalogue` for this total. The export also preserves 345 other
rows. Only `lookup_icao` gives a whole-address answer. The 344 rows
come from three addresses with contrary evidence outside their date
ranges. The 108 rows come from four more addresses on 73 different
address-days. A further 61 rows with registration days already have lookups.
Do not infer a single target for other dates or use either dated
column to merge complete histories.

The [test of dates between matching registrations](../../outputs/pia/extended-study/review/registration-periods/between-days/README.md)
found 53 flights in 14 intervals on those four unresolved addresses.
No interval passed every check. When we hid known reports on other
dates, even the same number of flights and dates could be supplied by
a different aircraft in 50 of 267 one-day tests that passed.

Of 19 catalogue flights flagged as `suspect_relay`, three had a
lookup and 16 were already unassigned. These flights have no direct
ADS-B positions in the recorded interval and at least one ADS-R
position that follows a trajectory under a one-bit neighbour.
The export blanks all attributions for those flights. The remaining
19 flights on the one affected lookup keep their assignment.
`radio_check=unobserved` on 10,284 rows means the local archive had
no usable position in the interval. A missing comparison is inconclusive.

In the local companion file `airline/scheduled_flights.csv`, the
airline reports a consistent registration on **seven otherwise
unassigned flights**. The [schedule comparison](../../scripts/pia/validation.md#one-bit-changes)
checks the overlapping record separately. Keep `scheduled_icao` out
of address and timeline counts. Including it as flight evidence gives
39,425 of 45,156 rows (87.31%). The file may reflect an address
entry error and cannot establish enrollment.

To [rebuild this export](#export-the-evaluated-flights), use the
evaluation folder and the matching prepared cache.

### How to interpret accuracy

**Coverage** counts addresses assigned. **Precision** is the proportion
of those assignments that are correct. A flight-weighted result gives
much more influence to frequent fliers. None of the solver scores is a
calibrated probability.

The observed reference disagreement counts against the solver even
though the reference has a travel conflict. If all 219 agreements are
correct and the disagreement is an error, at most **four errors among
the remaining 313** would keep the lookup list above 99%.

We kept the blind audit separate from the reference comparison. Its
sample covers 220 of the original 534 lookups, including 125 with no
usable reference. The current list is a strict subset. Both sizes allow
at most five errors, so the original audit design still applies. No
independent answers have been supplied. The
[audit protocol](../../scripts/pia/validation.md#independent-audit-of-the-accepted-list)
explains which evidence is needed to test 99% precision.

The source of a reference changes the observed agreement.

| References | Same target / compared | Agreement |
|---|---:|---:|
| Historical file, excluding graph results | 156 / 158 | 98.73% |
| Combined with original ground-control reports and direct filings | 198 / 200 | 99.00% |
| Also checking registrations in broadcast callsigns | 219 / 220 | 99.55% |
| Last comparison counting all four conflicting lookups as errors | 219 / 224 | 97.77% |

The comparisons use different subsets. Adding sources can both introduce
a label and disqualify a previous one. Each of the four additional cases
has support from one report and a disagreement with another. The final
row is a sensitivity check. There is no independent verdict on which
report is correct.

Some lookups depend on observations from other aircraft. In
[separate tests of individual removals](../../scripts/pia/replays.md#removing-selected-aircraft-from-the-real-search),
389 of 533 answers kept their target across all sampled dates,
complete profiles and other ordinary histories removed one at
a time. All 208 usable references among those 389 agreed. Of
the remaining 144 answers, 113 were new relative to the older
unseeded solver. Only 12 had a usable reference, and 11 agreed.

The [revised service tests](../../outputs/pia/extended-study/review/registration-periods/README.md)
use known ordinary sources. With the standard model, filings and any
remaining flights, the longer test gets **2,657 of 2,683** answers
right among 3,495 aircraft (76.77% coverage, 99.03% precision).
Training again without any of those sources gives **2,662 of 2,685**
(76.82% coverage, 99.14% precision). The standard model on the shorter
group gives 1,823 of 1,846 correct among 3,636 aircraft (50.77%
coverage, 98.75% precision). Losing an ordinary history or sharing a
service number with a competitor can make the assignment harder.
In [repeated tests on the longer group](../../scripts/pia/rule_checks.md#when-only-some-ordinary-histories-are-missing),
removing 10% of the remaining ordinary histories reduced coverage
to 73.11% and precision to 98.96%. Removing a quarter gave 67.72%
coverage and 98.77% precision. These controls cannot certify a
precision level on actual PIAs.

In [the matched service test](../../scripts/pia/rule_checks.md#matching-the-length-and-service-of-real-histories),
we hid blocks of ordinary flights that resembled 228 real PIA histories.
With remaining flights and numbers intact the solver gave 403 answers,
402 correct. When the source's matching flight number was hidden,
346 of 506 cases received an answer, all correct. When the source
history was missing entirely, only 63 of 65 answers were correct.
These are three tests on the same aircraft. How often an ordinary
history remains available for a real PIA is unknown.

[For 162 of 533 lookups](../../scripts/pia/rule_checks.md#which-real-assignments-have-a-comparable-test)
there is neither a usable reference nor a comparable result in the
schedule tests. Those cases account for 8,371 flight rows.

In a [replay hiding all PIA flight IDs and filing evidence](../../outputs/pia/extended-study/current/replay/README.md),
the solver returned 313 lookups. It agreed with the expanded references
on **116 of 117** comparable ones. Keeping service IDs raised the total
to 364 and the agreement to 127 of 128. In these tests only, the full
model before the lookup filters gave 122 of 123 and 133 of 134.

The following studies used the earlier version. The five main
controls on ordinary aircraft with known answers
gave **2,565 of 2,566** correct among 5,740 cases. Those controls informed
development. Short histories were especially likely to go unresolved.

In a separate [test outside the training address range](../../scripts/pia/controls.md#test-outside-the-training-address-range),
we fixed the code, models, selections and seeds before scoring. The solver
matched 3,705 of 5,324 masked aircraft (69.59%), with **3,699 correct
(99.84%)**. The result held above 99% with half the counterparts removed.
A different [test on active aircraft](../../scripts/pia/controls.md#more-aircraft-without-ladd)
fell to 98.90% under the same removal rate. Neither population tells us
how often the real counterpart is missing for a PIA.

[More results and limitations](../../scripts/pia/validation.md) include
tests with missing data, a separate population outside the training
address range and evidence observed after prediction.

## Run locally

Run in Bash from the repository root. Keep generated reports private. These scripts
only read local source data and leave gaps unfilled. The settings below
match this machine. For a fresh study, choose a new `out` directory and run
the [preparation steps](../../scripts/pia/study.md#build-a-new-study) first.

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

### Export just the lookups

Use this command if you have a prepared study and want the recommended
assignments. It reads the catalogue and the local inputs. It does not
read historical answers, previous predictions or the evaluation reports.

```bash
.venv/bin/python scripts/pia/resolve_local.py \
    --study "$out" --aircraft-register "$register" --trace-root "$traces" \
    --profile-cache "$out/daily_profiles.parquet" --output "$out/lookup.csv"
```

The command writes the same columns as `current/uncontested.csv`.
It replaces the destination file once inference succeeds. The console
reports coverage and the number of compatible timelines. Use
`in_catalogue=true` for the 741-address denominator. Keep the register
and trace options to reproduce this study. Omitting them disables
checks that depend on these inputs. Use `--as-of YYYY-MM-DD` for a
[dated run](../../scripts/pia/study.md#historical-cutoffs-and-independent-checks).

For this exact study, the subset in `$out/replay-inputs` allows a
full-window replay without access to the raw storage volumes. It
requires the same prepared study, code, models and catalogue.
The subset contains only the register columns and trace files
needed for this selection. Use the full local sources for changes
to the dates or inputs.

```bash
inputs="$out/replay-inputs"
PYTHONPATH=.:src .venv/bin/python "$inputs/save_inputs.py" check --folder "$inputs"
.venv/bin/python scripts/pia/resolve_local.py --study "$out" \
    --trace-root "$inputs/traces" --aircraft-register "$inputs/register.csv" \
    --output "$out/replayed-lookups.csv"
cmp "$out/replayed-lookups.csv" "$out/current/uncontested.csv"
```

We also repeated the solve with reversed and shuffled records, changing
batch sizes and thread counts. Both replays reproduced all 553 exported
rows byte for byte and the diagnostic fields for all 716 observed
addresses. See `replay-inputs/README.md` for the order checks.
A [third replay](../../outputs/pia/extended-study/current/replay/README.md#missing-flight-dates-in-an-older-manifest)
also added the two empty file dates to the older three-day list of
missing files. It reproduced the same assignments and diagnostics.

### Export the evaluated flights

For an existing evaluation, run this from the repository root using
the variables above. Use a new output directory. The prepared calendar,
per-address flight counts and assignment totals must match the evaluation.

```bash
.venv/bin/python scripts/pia/audit_flight_sources.py \
    --prepared "$prepared" --trace-root "$traces" --output "$out/radio-replay"
.venv/bin/python scripts/pia/flight_lookups.py \
    --prepared "$prepared" --results "$out/current" \
    --source-audit "$out/radio-replay/sources.parquet" --output "$out/per-flight-replay"
```

The first command reads local files. It considers all 24 neighbours
when a position was relayed. It uses the same interpolation checks as
`pia.rebroadcasts.matches`. A suspect flight loses its assignments.
There is no replacement. Mixed direct and matching relay observations
are flagged `mixed_relay` and retained for review. Missing positions
are inconclusive. To export without checking for rebroadcasts, skip the
first command and omit `--source-audit`. That leaves the three suspect
lookups in place and omits the four radio columns.

The [date rules](#evidence-for-individual-flights) also apply to
historical evaluations. The column `prepared_row` is the zero-based row
number in the original `pia.parquet` before any date filters. The export
preserves the order and the abstentions. It cannot verify whether
an alias was reused outside the evaluated data.

### Replay an existing study

To generate diagnostics and compare predictions with available
references, run the evaluator instead.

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
Use a new cache if the underlying traces change. Write it from one
process at a time. `--skip-sensitivity` omits
the policy sweeps, the check with preferred pairs blocked and the
combined travel report. It retains the interval audit and the comparisons
against reference labels.

```python
from pathlib import Path

import polars as pl

root = Path("outputs/pia/extended-study/replay")
data = pl.read_csv(root / "diagnostics.csv", infer_schema_length=None).filter("in_catalogue")
chosen = pl.read_csv(root / "uncontested.csv", infer_schema_length=None).filter("in_catalogue")
for group in (data, data.filter(pl.col("flight_count") > 0)):
    found = group.join(chosen, on="pia_icao", how="semi")
    print(len(found), len(group), len(found) / len(group))

timelines = chosen.filter("timeline_compatible")
one_serial = timelines.filter(pl.col("registered_serials") == 1)
review = timelines.filter(pl.col("registered_serials").fill_null(0) != 1)
```

## Solver interfaces

### Resolve a prepared study from Python

`pia.study.load_study` reads the prepared observations and fitted models.
It has no dependency on earlier predictions or evaluation labels. Use the
same register and trace directory as the CLI to include all local sources.
Loading once allows multiple solves with different policies. With a
register and no date bounds, `load_study` also reads the optional local
`tracked-signals/aircraft_types.parquet` reports.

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
identities = solver.resolve_identities(profiles)
catalogue = pl.read_csv(CATALOGUE)["icao"]
chosen = identities.filter(pl.col("pia_icao").is_in(catalogue.implode()))
timelines = chosen.filter("timeline_compatible")
print(len(chosen), len(timelines), len(catalogue))
```

`resolve_identities` uses the conservative thresholds and returns the
matches in `uncontested.csv`. Set `reject_registration_conflicts=False`
for `identities.csv`. The evaluator also adds the `in_catalogue` flag.
The `registered_serials` column helps identify addresses that could have
changed aircraft. To add that column to any decision table from the same
solve, call `solver.with_registered_serials(decisions)`.

To get one decision per observed address, including abstentions, use
`resolve`. The evaluator adds rows for catalogue addresses without any
observations. For timelines corresponding to `uncontested.csv`, pass both
policy flags and use only accepted decisions.

```python
policy = Policy(conservative=True, reject_registration_conflicts=True)
decisions = solver.resolve(policy, profiles)
accepted = decisions.filter("accepted")
```

Passing `as_of` to `load_study` selects the [dated inputs](../../scripts/pia/study.md#historical-cutoffs-and-independent-checks).
With `since` it uses direct filings only. Supply `history_model` to use
earlier weights. Neither date argument changes the training cutoff of an
existing model.

### Supply flight histories directly

Newly prepared manifests record missing dates and daily files with
no recorded departures. The original cache lists only the three
missing files. Its two empty days also appear in the evaluation's
flight calendar. Replays using that older manifest can use only
the three listed dates for sequence checks.

When constructing `IdentitySolver` directly,
pass `missing_flight_days` only for known outages of the entire feed.
Use UTC dates. Observing a departure on a listed day cancels that day's
outage. The default is empty. A quiet day for one aircraft is insufficient.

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
  directory of `data`. Both entry points accept
  `policy=Policy(conservative=True)`.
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
