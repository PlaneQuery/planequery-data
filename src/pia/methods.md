# How the PIA solver makes a decision

[Results and Python interface](pia.md) · [Preparing inputs](../../scripts/pia/study.md) · [Validation](../../scripts/pia/validation.md)

The same evidence can support an address lookup while leaving part of
the flight timeline uncertain. This guide explains how to read the
exports and how the evidence checks interact.

## What counts as a match

* `uncontested.csv` keeps the subset of `identities.csv` that survives an
  extra check against directly reported registrations. If a flight or
  radio callsign or a direct filing names a different registration, omit
  the match and any dependent matches. A registration inferred from a
  route cannot veto a decision here. This check uses the inputs supplied
  for inference. It never reads the historical reference labels. A typo
  in a registration can still cause a correct match to be withheld.

  A match based only on a registration callsign faces two extra checks.

  * If another ordinary address transmitted the same registration on at
    least two dates, require at least two same-airport changes. One can
    suffice if the histories share at least three routes and score at
    least 13 on their own.
  * If the register shows successive addresses for the same airframe and
    both flew, require at least one same-airport change. When the only
    change is at least 30 days away, require the same route and score
    checks. If the named address has no ordinary history, a second valid
    address for that airframe disqualifies the claim even when the
    register cannot establish the order.

  A physical check requires compatible timing and a plausible stop. A
  call that passes these checks can still name the wrong aircraft.

  A different check applies to `history`, `model_history` and
  `service_change` decisions
  when the register shows two successive addresses on one airframe.
  Flights before the first use of the newer address or after the last
  use of the older one might fit either period. Require the alternative
  address to have flown on at least two dates. Compare the gaps to both
  histories, adding an hour to each to soften the effect of very short
  intervals. The gap to the selected address must be at most half as
  long as the alternative gap when both ends of the alias support that
  choice in the register. Otherwise it must be at most one tenth as long.

  For the older address, the first alias flight must be no later than the
  last observation of the older registration and the last flight no later
  than the first observation of the new one to qualify for the twofold
  test. For the newer address both inequalities reverse. Snapshot dates
  establish order and can differ from the actual change in transmission.
  Reuse of an address also warrants review when the alias spans a
  change in registration and the proposed history leaves that end of
  the alias unaccounted for.

  A reused allocation can also make a match implausible when the
  entire alias history lies outside both ordinary records. Withhold
  an assignment to the new address if the alias ends on a UTC date
  before both its first registered observation and its first flight.
  For the older address, withhold it if the alias starts on a UTC
  date after both its last registered observation and its last flight.
  Apply this only if the registration change supplies that endpoint
  across **all** observed uses of the address. A missing date, unknown
  airframe or contradictory snapshot disables this extra test. A date
  on a boundary is insufficient. This rule does not transfer the
  answer to the other registration.

  Two [consecutive aliases](../../scripts/pia/rule_checks.md#consecutive-aliases-at-a-change-of-registration)
  can each fit a different ordinary address even when both belong to
  the same period. Check for this after the earlier exclusions. Use
  successive registrations with disjoint histories on at least two
  departure dates each. Require two compatible assignments in order
  between the ordinary histories, no more than 90 days apart.

  One alias can challenge the other only with a direct history score
  at least as high as the default threshold. Its own assignment must
  come from history or a registration supported by a callsign or a
  direct filing. Both connections must match at every change of
  address, share two or more routes or a specific callsign and pass
  the timing and stop checks. Do not use seed histories or assignments
  that require another alias for support.

  For an alias with no registration candidate, withhold a history,
  model or service match when the gap to the other alias is less
  than half the gap to its own ordinary history. Add one hour to
  each gap before comparison. A tie keeps
  the match. Evaluate both directions before removing any assignments.
  Both can be withheld. Remove dependent matches as well. Do not
  transfer these assignments to the other address.
* `identities.csv` includes every conservative timeline. Nine additional
  cases have overlapping flight records and `timeline_compatible=false`.
  Each requires evidence of a change in transmission, as described
  [below](#evidence-from-several-addresses). These additional links never support
  another assignment.
* `accepted.csv` contains the full set of accepted assignments. Three
  catalogue rows have `scope_start` and `scope_end`. Each covers all
  observed flights in that interval. There is conflicting evidence
  outside it. Never extend a dated assignment to another period.
  Keeping only unscoped assignments gives **532/741 (71.79%)**.
* `conservative.csv` excludes the dated rows. It also drops a registration
  established only by a callsign on fewer than two days, subject to
  two checks for independent support. A matching airport change between
  the original ordinary timeline and the PIA flights can supply that
  support. Another check uses a single certificate issue date exactly
  matching the first flight. The record must appear within 14 days, and
  the register must support a unique association in both directions.
  Require at least ten flights over 30 days or more, flights on at least
  three dates, and a flight with the registration at least a week after
  the first flight. A competing user of that name blocks this check.

  An isolated airport match can also be withheld when the gap exceeds
  the usual interval between flights for both histories. This applies to
  changes at least two weeks apart with fewer than ten flights on either
  side. It also applies after a week if the bases differ, the endpoints
  are far apart and there are fewer than two shared routes. This check
  applies to uncorroborated history matches only.
  Even a repeated callsign can be ambiguous when its apparent target has
  no flight history and a different ordinary aircraft uses the same
  registration on two or more dates. For pairs joined only by histories,
  a strong equipment mismatch or consistently different departure or
  arrival sites can disqualify repeated connections at the same base.
  A slow round trip can also be ambiguous if a rival shares a route and
  fits at least four changes without a miss. If long flights are scarce,
  the filter also compares travel speeds on shared routes in the same
  direction. It requires three common routes, eight comparable flights
  on each side, consistent differences and a typical ratio of at least
  1.2. The rank test in `history_review.py` is a screen for incompatible
  speeds. It does not give the probability of a match.
  Unexplained breaks also matter when two short histories meet at a
  busy airport. Weak model support or a conflicting pattern of stops
  can cause the conservative check to withhold the assignment.
  The filter drops dependent assignments too. It never promotes a runner-up.
* `diagnostics.csv` records every catalogue address, including
  abstentions, competing evidence and conservative exclusions. Rejected
  rows may still show a candidate. Check `accepted` before using it.
  `conservative_exclusion` and `registration_exclusion` explain later
  exclusions. Use `uncontested.csv` for the final address list because
  some overlap links qualify only for identity lookup.
* `overlap_links.csv` contains nine additional single-target links. Raw
  observations support a change in transmission, but the extracted flights
  overlap. `registration_changes.csv` separately links four more aliases to
  aircraft that changed registration. A separate check found one more
  alias that flew between registrations, in `changes/airframes.csv`.
  The three files together add 14 distinct cases. This gives evidence
  about **549 aliases (74.09%)**. All 14 stay outside
  `accepted.csv` and `conservative.csv`. All nine overlap links
  are already included in both `identities.csv` and `uncontested.csv`.
* `registration_days.csv`, `handoff_days.csv` and
  `unresolved_observations.csv` record dated evidence. The last file
  includes unverified claims and conflicts. Never use a day as a label
  for an entire history.
* `metrics.json` records denominators, comparison results, model hashes
  and policy settings. The interval audit compares original flight rows,
  including fragments merged during inference. In the full local run
  none of the 555 accepted assignments, including those outside the
  catalogue, resulted in overlapping flights under different addresses.
  This check covered 110,342 flight rows.
* With sensitivity checks enabled, `change_audit` examines adjacent
  flights under different addresses in the combined history. Of 2,253
  such changes, 171 were between two aliases and 2,069 involved the
  same airport. All changes had positions, and none exceeded the speed
  limit described below. This does not rule out a wrong match.
* `first_choices_blocked` repeats the search with every preferred pair
  forbidden at once. In this separate run the solver abstained on 554
  addresses and chose 1 substitute. The change in the set of
  available supporting aliases can affect other decisions.

## How the history solver decides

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
   Two aircraft passing near an airport can look like one making a stop.
   Without a shared identifier, the solver rejects a sole meeting
   within five minutes if moving between the endpoints requires both
   more than 3 km of travel and a speed above 180 km/h. Registration
   and raw track evidence can still establish a change independently.
3. Score matching changes, repairs to broken trips, gaps, route diversity
   and equipment. A single route is less persuasive when many alternatives
   also use it. The `competition_adjustment` column records the discount
   for a busy route or the bonus for scarce alternatives to a long history
   with a single common airport. Calculate flight number reuse only after
   counting every ordinary user across all batches, including aircraft
   whose flights overlapped the PIA.

   The batch builder counts these users before pruning comparisons.
   It can skip construction of an ordinary history when no nominated
   alias has a compatible category or timing. An unknown category keeps
   the pair eligible. It retains complete histories for direct names,
   changes of address, possible relays and overlapping service users
   needed by the other checks. No partial timeline is passed to the
   scorer. `History` computes airport counts, base and specific
   callsigns on first use.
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
   also mark a group of assignments that depend on one another. If a late
   conflict withdraws a witness, each match that requires it is withheld
   in turn. A witness can help distinguish two different aircraft, so the
   two addresses need not have the same prediction.

A direct registration can identify an ordinary allocation without a
flight under that address. If the address does appear, a conflicting
flight interval blocks the registration. A reported registration can be
mistyped, stale, reassigned to another aircraft, or the number allocated
to the PIA address itself. The solver checks for competing explanations
and can leave the result unresolved. A score on a registration row
describes the available history evidence. Some registrations have none.

## When a shared flight number is useful

A flight number can look exclusive because an ordinary history is
missing. For an alias with fewer than ten flights, a single contact
after a day or more cannot establish a history match using that number.
When either address has fewer than ten flights and there are more than
two address changes, most changes must agree on the airport.
The solver also checks whether the flight model prefers a competing
aircraft. A separate check for a scheduled leg under a one-bit address
error requires both endpoints, a gap in the schedule and at least three
earlier or later uses of the same number on the same route.

When two ordinary aircraft use the number, full credit requires a
repaired trip, an airport change away from both bases or two shared
routes. A unique candidate can get partial credit after a change of base
when direct tracks show the same flight number and equipment at the same
parking position within three metres. The recordings must include two
arrivals at least a week apart on **each** address.
For three or more users, a history with fewer than ten flights on
either side needs a block that explains a missing trip at both ends.
A prompt turn during that repair earns only the smaller bonus. Longer
histories can earn that bonus through repeated trips and two shared
routes if they already clear the score threshold without the number.

## Disagreement between the history score and model

When histories share at most two routes, a missed airport connection
can disqualify a match even for an aircraft on LADD. This happens when
the rankings disagree and no matched change occurred away from both
bases. If both rankings favor the same aircraft but the model score is
negative and its daily measurement score is at most −2, the solver also
withholds the match. The scores are uncalibrated.

Four or more changes at a shared base can appear to fit perfectly.
When none of the changes repair a gap or occur away from the base, an
alternative with at least one airport match can challenge the decision.
Require positive model and daily measurement scores for the alternative
and a lead of at least the policy margin. This check can trigger
abstention. It does not select the rival.

## Short histories and local shuttles

A high history score can come from repeatedly visiting the same pair of
airports. For an anonymous history match with no LADD flag, require model
agreement and at least the minimum model score when at most two airports
and one route are shared. With fewer than ten legs on either side and
fewer than three shared routes, require the full model margin and an
extra point on the score. Two quick changes or two different changes
away from the bases supply other evidence. A one-change case with fewer
than five legs on either side at just two shared airports needs the
extra point even on LADD when at most one route is shared.

The model can also confirm a trip that fills an otherwise unexplained
gap. Both ends must match, including a change away from both bases.
This requires close positions, at least five legs on each address,
similar speeds, supporting equipment measurements and neither gap over
14 days. The separate score and margin checks are in `history_review.py`.

## One change at a busy airport

Suppose the only connection is a wait of at least five hours at a
shared base. Count ordinary addresses in the same emitter category
with at least ten flights and that airport as their most frequent
departure point. Include schedules that overlap the PIA. With 100 or
more such residents, a history match in the conservative selection
requires agreement from the model when it has a ranking. Add
`min(2, log(residents / 100))` to both model thresholds. This
adjustment applies to a single change with no corroborating flight
number or other explanation for the stop.

Other checks compare the wait with the typical time between flights
on each side. Where the gap greatly exceeds both intervals, a negative
equipment adjustment, a remote contact or a lack of shared routes can
make the choice too uncertain. See `isolated_change` in `history_review.py`.

## A missing flight at a change of address

`route_gaps.py` considers a block of at least three PIA flights between
two flights of the same ordinary aircraft. Each gap must be at most
21 days. At one end the airport must match and the observed positions
must be within 15 km. At the other end the proposed missing flight must
follow a route in one of the two histories. Allow 18 minutes on the ground
and enough time for that flight, using a speed limit of 650 km/h in
category A1 and 1,000 km/h in the other eligible categories.

The two histories must share at least two routes. A return counts as the
same route. At least one shared route must have ten or fewer ordinary
users, counting even those excluded from the search by a time conflict.
If there are only two shared routes, the most frequent airport must agree.
The ordinary aircraft must broadcast its own registration on two days
without a conflicting registration. Both sides need a consistent matching
emitter category, compatible speeds and at least three days of measurements.
The equipment model must score the pair at least 2.

To avoid assigning a fleet mate, examine rivals with only one shared
route, an observation up to six weeks away or an equipment score as low
as 1. A rival can block a choice even if it has no usable registration,
is already assigned or was withheld by a test. A strong alternative in
the history ranking and contradictory measurements also block the match.
The rule adds at most one new alias per unused ordinary address. Its
`score` is the equipment model output.

## When an aircraft changes base

A registration record can help interpret a long gap between a last
arrival and a first departure. `relocations.py` uses two specific
patterns. Neither can replace an accepted decision.

* For `relocation`, an alias using an exclusive flight ID leaves its
  usual base on a flight of at least 500 km. It makes one short onward
  hop. The first ordinary flight reverses that hop within 60 days and
  returns to what becomes the ordinary aircraft's most frequent airport.
  The first ordinary flight must be on LADD and all its flights must
  use its own registration. Both histories must include at least 20
  flights over at least 90 days. The two stops must be their only
  shared airports. The aircraft must already be the leading proposal.
* For `service_transfer`, the last alias flight leaves the base and
  travels at least 500 km to a new airport. The first ordinary flight
  departs there within 60 days, still using the same service designator.
  The next ten use the aircraft's registration. A competing departure
  under that designator within 90 days prevents confirmation. Require
  at least five shared airports, different bases, matching speeds and a
  LADD flag on the first ordinary leg. Both sides need measurements on
  at least ten days. Their median altitude offsets must agree within
  15 feet, with no intervening ordinary measurements. A higher-ranked
  alternative must have inconsistent altitude evidence.

Both checks require a unique pairing, an unused ordinary address,
a consistent aircraft record, a certificate observed before the first
alias flight and a new certificate issued no earlier than the final
alias flight. Its issue date must fall within 14 days of the first
ordinary flight for the return trip or 30 days for the service transfer.
The new certificate must appear in the register within 14 days of issue.
The solver checks raw reports on the two legs before and after the gap,
including flight IDs, equipment settings and conflicting positions.

These are rare patterns. A match to one example in this study offers
little evidence of the rule's precision on new cases.

## Evidence from several addresses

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

  When the usual final connection check fails, the solver can try the
  same sequence with known gaps in the whole UTC departure feed.
  The intervals from first takeoff to last landing of the aliases must
  form a single connected period. A transition qualifies only if a
  missing day falls strictly between its landing and next takeoff dates.
  Count neither a good nor a bad connection over that gap, and never
  award a repair across an outage. Keep the original rankings, margins
  and physical conflict checks.

  At least one transition must be omitted. The remaining evidence must
  include at least 12 switches between the proposed aliases and the
  other flights. At least 90% of these switches must match at the
  airport. Repairs must outnumber missed switches by at least four.
  The group still needs at least three connections away from frequent
  airports, three distinct contact airports, at least half its matched
  switches within seven days and a match rate of at least 90% across
  all retained changes, including those between aliases.
  The [outage tests](../../outputs/pia/extended-study/review/surveillance/replays/outages/README.md)
  include both intact and interrupted calendars.

  A trip that leaves and returns to a frequent airport can fit another
  aircraft's idle time. When checking a group that relies on such trips,
  the solver verifies both ends of each visit. The two changes around
  one trip must each take at most a day, with at least one within six
  hours. The aliases must change at an away airport on that same trip.
  For trips farther afield, a return to the same away airport on two
  separate trips can also count. A missing endpoint or a gap of more
  than 14 days disqualifies the group. For a visit consisting entirely of local
  circuits, both gaps must be at most a day. A shuttle can have two
  regular stops. Count both when each has at least ten contacts and
  the number of contacts reaches half the number of flights.

  When more than half the endpoints are at the same base, a trip that
  changes aliases only at unfamiliar airports needs both home contacts
  within six hours. A separate check applies when an alias makes just
  two connections. If one involves waiting over 14 days at a frequent
  stop, a meeting only with another alias at an away airport needs
  either a gap of at most six hours or positions within 3 km. A turn
  in under five minutes over more than 500 metres between two flights
  of at least 200 km also disqualifies a two-contact alias.

  When both contacts are with other aliases and the ordinary schedule
  averages more than one flight per day, a stop of a day or more over
  3 km needs the other contact within six hours. If both are frequent
  stops, a gap over five times the usual interval requires a margin
  of at least eight points over the alternative.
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

  An overlap can qualify for a lookup through two observed changes,
  100 aligned position reports over at least two dates or an additional
  check on the history and equipment. The latter excludes the entire
  overlap dates, masks flight IDs and requires at least ten days of
  measurements on either address. A switch to a PIA supported by
  filings also requires the same exclusive flight ID before the change,
  filings on ten subsequent flight dates spanning at least 60 days,
  ten common airports and five common routes. Every pair of overlapping
  legs must show travel along the route through the four endpoints at
  150–1,100 km/h, with no more than 15% extra distance. None of these
  matches can join the two timelines without a review of the overlap.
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
  When the dated register establishes exactly two successive addresses
  and each flew on two or more days in disjoint periods, the solver
  challenges a history match to the wrong period. It leaves the gap
  between periods open. A filing that disagrees with the history still
  needs an independent check.

## History and equipment models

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

## Exact candidate graphs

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
