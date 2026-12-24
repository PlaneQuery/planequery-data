# FAAPIA.org · PIA Explorer

Browse the [2025–2026 PIA study](../../../src/pia/pia.md) in a Next.js app.
The source, lockfile and [study snapshot](snapshot/study.json) live in Git.
A checkout has all the flight, airport and owner data needed to run the server.

## Run the server

Use Node.js 20.9 or newer with npm. From the repository root, run

```sh
cd scripts/pia/web
npm ci
npm run build
npm start
```

Open [jonah-ubuntu-server:3000](http://jonah-ubuntu-server:3000) from another
device on the network. If the hostname does not resolve, use the server's
LAN IPv4 address with port 3000. [localhost:3000](http://localhost:3000)
also works on the server.

Both `npm start` and `npm run dev` listen on all IPv4 interfaces by default.
Use `npm start -- --hostname 127.0.0.1` for local-only access or
`npm start -- --port 3200` to change the port.

For development, use `npm run dev` after installing dependencies. Changes
appear without a production rebuild.

## Deploy on Vercel

Import the repository and set the [Vercel Root Directory](https://vercel.com/docs/monorepos)
to `scripts/pia/web`. Use the Next.js preset and the default build settings.
The build uses the checked-in snapshot and requires no Python data preparation.

Next.js prerenders the explorer, [About](http://localhost:3000/about) and
`GET /api/study` at build time. About includes the calculated match rate
and only requests the full study when you open **Download Data**. The explorer
opens with ten complete aircraft histories and loads the full study in the background.
The browser caches that file by content hash. Searches, filters and CSV
exports run locally once the full study arrives.

To refresh production, commit the updated `snapshot/study.json` and redeploy.
For a self-hosted production server, rebuild and restart. Anyone who can reach
the site can download the full snapshot.

## Map tiles

Leaflet requests [OpenStreetMap](https://www.openstreetmap.org/copyright)
tiles for the current viewport. The tile requests use the site origin as
referrer and contain no search text, aircraft IDs or owner data. Geographic
outlines and airport labels also work without tiles. To disable external
tile requests, run `NEXT_PUBLIC_MAP_TILES=off npm run build` before starting
the server, or `NEXT_PUBLIC_MAP_TILES=off npm run dev` for development.

## Arrange the view

- Click **FAAPIA.org** to return from About to your current view in the explorer.
- On desktop, drag the right edge of the results sidebar to resize it.
  Pull it toward the left edge to collapse it. The top-left button or `/`
  restores your previous width. You can also drag the left edge back out.
- Drag the map’s left edge to adjust the timeline split or its bottom handle
  to change the height. Focus a handle and use arrow keys for smaller
  adjustments. Double-click the handle or press Enter to reset it.
- On narrow screens, the results open in a drawer. Resize handles are hidden
  and **Map only** is still available.
- **Map only** fills the window. Use the aircraft button to open search
  and the arrows to step through flights or handoffs. Press Escape or
  **Exit map only** to return to the previous layout.

This browser remembers the panel sizes and collapsed sidebar across visits.

## Follow a handoff

- Press `/` to search for a real or privacy ICAO, registration, registered
  name, associated person, company or operator. Search ignores punctuation and case.
  Use the filters to find multiple PIAs, multiple names or records needing review.
- Start with `A87DAB` for an example with four PIAs. Click a numbered
  connector, use the arrow keys or select a handoff row. The map follows
  the arriving and departing flights. Blue represents the real ICAO and
  green represents a PIA. **All flights** gives a route overview.
- Select a route or flight row to inspect it. Lines connect estimated
  airports. They do not show measured tracks or aircraft positions.
  Missing endpoints leave a flight in the table with no invented route.
- Select a lane label to filter the flight list or a report dot to inspect
  that day's evidence. **Evidence** includes resolver reasons, dated links
  and warnings. **Download Data** saves CSV files for the filtered groups or
  the selected aircraft’s flights. On About, downloads cover the full study.
- **Download Data → All flights** saves one row per flight across all filtered
  groups in the selected period. `reported_icao` is the address used on the flight.
  `predicted_real_icao` is the group's real ICAO. It matches the reported address
  for flights under the real ICAO and stays blank for unresolved PIAs.

## Review flight history

- Change **Handoff** to **Flight** between the arrow buttons, including in
  **Map only**. This starts on the departure after the handoff. Switching
  back selects the nearest handoff.
- Use **←** and **→** to step through flights. Use **Shift + ←** and
  **Shift + →** to jump to the first flight on the previous or next day
  with departures. Choose a date or a leg directly from the menus.
- Use the slider to jump across the history, or press **Play** to step
  automatically. At 1× the view advances every two seconds. Playback
  steps through recorded flights using the estimated airport links.
- **Day** shows all legs departing that day. **All flights** keeps the
  map fixed as you step through the history. **Flight** follows the next
  leg if it falls outside the view. Use **Fit routes** for a closer look.

## Time settings

Use the clock in the header or between the two endpoints to choose **Local**
or **UTC** and a **12-hour** or **24-hour** clock. The explorer starts with
your local time zone and selects the clock format your device uses. This
browser remembers any changes when local storage is available.

The selected time zone applies to flight times, handoff times and the
departure day menu. A flight crossing midnight belongs to the day it took
off. Year filters, timeline month boundaries, report days, ownership
records and CSV exports retain their UTC dates.

## Dates and interpretation

The study spans **January 1, 2025 through December 22, 2026 UTC**. Of 754 PIAs,
379 have predictions for 268 real ICAOs and 375 are unresolved. The snapshot
includes 37,616 PIA flights and 37,034 flights under the real ICAOs. The
departure feed is missing May 5–6, 2026. Year filters use departures and
report days within the year and retain the two-year predictions. Cross-year
handoffs appear only in the full period.

The viewer infers 1,631 address changes between consecutive flights in
compatible histories. The gap runs from arrival to the next departure.
It can include missing flights. The actual switch time is unknown.
Three overlapping histories stay separate. A warning flags missing or
multiple registered serials because the address may have been reused.
Date-limited evidence stays separate from whole-period predictions.

### Owner history

The **Owners** tab separates FAA registrants from reported owner/operator
labels. Names are searchable for 266 of 268 matched real ICAOs. Try
`A00B1F` to compare two listings in early 2025, then select a name to
inspect the first corresponding flight under that address.

- [FAA registry](https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download)
  records come from [OpenAirframes](https://github.com/PlaneQuery/OpenAirframes).
  The builder checks the real ICAO against its registration, verifies
  the final FAA master file and matches cancellations by certificate.
  Only valid listings supply names. A later observation, issuance,
  cancellation or expiry can end an interval. A new name starts no earlier
  than its observation and issue date. Gaps and withheld names stay blank.
- The original flights' `owner` field is keyed by real ICAO and UTC departure
  day. Where that field has no name, an OpenAirframes ADS-B `ownOp` value
  can supplement it on the same day. Expand the day count to inspect exact
  observation dates. These labels do not extend across unobserved days.
- A registry listing may name a trustee or leasing company. A reported name
  may identify an operator. Different names can also reflect corrections
  or address reuse. Dates are estimates of when a listing applied in the
  study. They do not establish a sale, beneficial ownership or who was aboard.

### People, companies and operators

Search for `Elon Musk`, `Jeff Bezos` or `Executive Jet Management`. Select
**Associations & sources** or open **Owners**. Each entry lists the role,
aircraft, certificate issue date, available FAA registrant names and links
to the original sources. The filters **With associations** and **With operators**
limit the results. **Download Data → Associations and sources** includes one row
per source for all associations on the filtered aircraft.

The bundled study has sourced associations for **114 of 268** matched real ICAOs.
For example, N11AF lists TVPX Aircraft Solutions Inc Trustee in its FAA history.
The [Aircraft sheet](https://docs.google.com/spreadsheets/d/1SsdEMEs-ACQem2l1mox-hzlw8-bG1_rEKNYPP3bfpfg/edit#gid=1440833509&range=H73:I73)
associates it with Jeff Bezos. [Planespotters](https://www.planespotters.net/hex/A029E0)
also identifies Executive Jet Management as its operator.

- **Associated person** and **Associated organization** describe public links
  to the aircraft. They can include a user, lessee or corporate parent.
- **Reported operator** means a source specifically identifies an operator.
  **Authorized charter operator** means the aircraft appeared on that operator's
  [FAA Part 135 list](https://www.faa.gov/about/officeorg/headquartersoffices/avs/faa-certificated-aircraft-operators-legal-part-135-holders)
  on the displayed date. A charter authorization counts only in a period
  containing that day. The FAA replaces its online file periodically.
- For other sources, **Checked** is the date of review. Year filters require
  an overlapping valid listing for the same certificate. The source may be
  newer than the study and cannot establish a precise period of use.
  The associations do not identify passengers or assign operators to flights.
  The original FAA and reported names remain separate, including withheld names.

The [resolver](../../../src/aircraft/associations.py) uses the registration,
its ordinary ICAO and its FAA certificate issue date. It never matches on a
shared trustee alone, uses a date-limited PIA prediction as an identity, or
feeds external names back into the flight predictions.

### Refresh associations

The [reviewed rows](../../../resources/pia/associations.csv) are the offline
input to both the full builder and the following command. Run it from the
repository root after editing the CSV. Rebuild any production deployments.

```sh
.venv/bin/python scripts/pia/web/associations.py
```

To reproduce the directory matching, save the public exports locally and write a
new candidate file. This step leaves the reviewed file and study untouched.

```sh
sources=$(mktemp -d)
sheet=https://docs.google.com/spreadsheets/d/1SsdEMEs-ACQem2l1mox-hzlw8-bG1_rEKNYPP3bfpfg
curl -fL "$sheet/export?format=csv&gid=1440833509" -o "$sources/aircraft.csv"
curl -fL https://aeropattern.com/principals -o "$sources/directory.html"
.venv/bin/python scripts/pia/web/associations.py \
  --sheet "$sources/aircraft.csv" --directory "$sources/directory.html" \
  --checked "$(date -u +%F)" --candidates "$sources/candidates.csv"
```

For FAA charter records, install the optional XLSX reader with
`python -m pip install -e '.[operator-sources]'`. Supply `--part135 operators.xlsx`,
`--list-date YYYY-MM-DD` and `--master ReleasableAircraft_YYYY-MM-DD.zip`
with `--candidates`. Use the workbook's actual list date and a corresponding
FAA master. The bundled matches used the December 21, 2026 list and December 22
master. The importer checks the registration and serial, allowing numerical
leading zeros, and skips unexplained serial differences.

Review candidates against the original source and FAA history before including
them in the CSV. Check for aircraft transfers, mixed person/company labels,
and conflicts. Where multiple certificates exist the directory importer leaves
`issued` blank for review. For each supported link use one row per source with
the exact certificate date, a role (`person`, `organization`, `operator`, or
`charter`), display name, source label, direct HTTPS URL and reference date
(`as_of`). For corporate filings, include the relevant subsidiary in the label.
Keep only mappings with evidence for that specific registration. Spreadsheet
coordinates can change as the source is edited.

## Refresh the snapshot

This step is optional for serving the app. It needs the project's Python
environment, the prepared study and its original daily flight parquets.
The study root must contain `2025-2026/all_pias.csv`, `2026/flags.parquet`,
`2026/full/` (accepted, overlap, registration and handoff CSVs), and
`2026/study/flight/prepared/` (manifest, PIA parquet and ordinary flight
partitions). The manifest's `input_files` paths must still be readable.
The airport history defaults to `../raw/ourairports/history/airport_versions.parquet`
relative to that root. Use `--airports` to specify another path.

Download the following bulk files outside the repository. The
[December 22 release](https://github.com/PlaneQuery/OpenAirframes/releases/tag/openairframes-2026-12-22-main)
supplies FAA history and the FAA archive. The
[December 24 release](https://github.com/PlaneQuery/OpenAirframes/releases/tag/openairframes-2026-12-24-main)
supplies ADS-B labels. The builder filters all sources to the study dates.

```sh
# Run from the repository root. Set these paths for your machine.
study=/path/to/data/pia
sources=/path/to/downloads
base=https://github.com/PlaneQuery/OpenAirframes/releases/download
mkdir -p "$sources"
for file in openairframes_faa_2023-08-16_2026-12-22.csv ReleasableAircraft_2026-12-22.zip; do
  curl -fL "$base/openairframes-2026-12-22-main/$file" -o "$sources/$file"
done
file=openairframes_adsb_2024-01-01_2026-12-23.csv.gz
curl -fL "$base/openairframes-2026-12-24-main/$file" -o "$sources/$file"

.venv/bin/python scripts/pia/web/build.py --root "$study" \
  --register "$sources/openairframes_faa_2023-08-16_2026-12-22.csv" \
  --master "$sources/ReleasableAircraft_2026-12-22.zip" \
  --adsb "$sources/openairframes_adsb_2024-01-01_2026-12-23.csv.gz"
```

The builder reconciles the export, flags and prepared flights before
replacing `snapshot/study.json`. To compare against a separate file, pass
`--output /path/to/study.json`. Reload the development server's page to see
the new snapshot, or rebuild and redeploy for production.

## Tests

From the repository root, run

```sh
npm --prefix scripts/pia/web test
.venv/bin/python -m pytest -q tests/pia/test_web*.py
```

## Data credits

The flight results derive from ADSB.lol's [2025](https://github.com/adsblol/globe_history_2025)
and [2026](https://github.com/adsblol/globe_history_2026) data under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
The snapshot includes those derived records, FAA and OpenAirframes labels,
and [OurAirports](https://ourairports.com/data/) coordinates. Bundled map
outlines use Natural Earth via world-atlas and US Census boundaries via
us-atlas. Online map tiles are © OpenStreetMap contributors.
