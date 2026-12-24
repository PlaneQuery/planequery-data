# PlaneQuery PIA Explorer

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

The browser reads the entire study from `GET /api/study` once on page load.
Searches, filters and CSV exports run in the browser. Anyone who can reach
the server can download the snapshot. For a shared deployment, put the
server behind your access controls.

Leaflet requests [OpenStreetMap](https://www.openstreetmap.org/copyright)
tiles for the current viewport. The tile requests use the site origin as
referrer and contain no search text, aircraft IDs or owner data. Geographic
outlines and airport labels also work without tiles. To disable external
tile requests, run `NEXT_PUBLIC_MAP_TILES=off npm run build` before starting
the server, or `NEXT_PUBLIC_MAP_TILES=off npm run dev` for development.

## Arrange the view

- Use the top-left button to hide or show the results sidebar. Press `/`
  to reopen search from any layout.
- Drag the map’s left edge to adjust the timeline split. Drag the handle on
  its bottom edge to change the height. Narrow windows stack the panels and
  keep the height control. Focus a handle and use arrow keys for smaller
  adjustments. Double-click the handle or press Enter to reset it.
- **Map only** fills the window. Use the aircraft button to open search
  and the arrows to step through flights or handoffs. Press Escape or
  **Exit map only** to return to the previous layout.

This browser remembers the panel sizes and collapsed sidebar across visits.

## Follow a handoff

- Press `/` to search for a real or privacy ICAO, registration, registered
  name or reported owner/operator. Search ignores punctuation and case.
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
  and warnings. **Export CSV** saves results, handoffs or owner records for
  the filtered groups, or the flights of the selected group.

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
`--output /path/to/study.json`. Reload the web page to pick up a new snapshot.

## Tests

From the repository root, run

```sh
npm --prefix scripts/pia/web test
.venv/bin/python -m pytest -q tests/pia/test_web.py tests/pia/test_web_owners.py
```

## Data credits

The flight results derive from ADSB.lol's [2025](https://github.com/adsblol/globe_history_2025)
and [2026](https://github.com/adsblol/globe_history_2026) data under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
The snapshot includes those derived records, FAA and OpenAirframes labels,
and [OurAirports](https://ourairports.com/data/) coordinates. Bundled map
outlines use Natural Earth via world-atlas and US Census boundaries via
us-atlas. Online map tiles are © OpenStreetMap contributors.
