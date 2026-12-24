'use client';

import {
  memo,
  startTransition,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  CalendarDays,
  ChevronDown,
  CircleHelp,
  Download,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  SlidersHorizontal,
  ArrowUpDown,
  TriangleAlert,
  X,
} from 'lucide-react';
import { associationMatch, compareGroups, isoDay, makeStudy, normalize, roles, searchGroup } from '../model';
import { date, month, number, units } from './format';
import { download } from './download';
import Detail from './Detail';
import { TimeButton, TimeProvider } from './TimePreferences';
import { ResizableSidebar, useLayoutPreference } from './ResizableView';
import SiteNav from './SiteNav';

const filters = {
  all: ['All results', () => true],
  changes: ['With handoffs', (g) => g.events.length],
  multi: ['Multiple PIAs', (g) => g.pias.length > 1],
  linked: ['With associations', (g) => g.owners.associations.length],
  operators: [
    'With operators',
    (g) => g.owners.associations.some((a) => ['operator', 'charter'].includes(a.role)),
  ],
  owners: ['Multiple owner names', (g) => g.owners.names.size > 1],
  registrants: [
    'Multiple FAA names',
    (g) => new Set(g.owners.records.map((r) => normalize(r.name)).filter(Boolean)).size > 1,
  ],
  unknown: ['No owner name', (g) => g.real && !g.owners.names.size],
  conflict: ['Overlapping flights', (g) => g.conflict],
  serial: ['Missing or multiple serials', (g) => g.review],
  reports: ['Reports only', (g) => g.pias.some((l) => !l.flights.length)],
  flights: ['Flights only', (g) => g.pias.some((l) => !l.reports.length)],
  dated: ['Dated evidence', (g) => g.dated.length],
};
const ranks = {
  id: ['ICAO', () => 0],
  changes: ['Most handoffs', (g) => g.events.length],
  pias: ['Most PIAs', (g) => g.pias.length],
  total: ['Most flights', (g) => g.total],
  last: ['Last seen', (g) => g.last],
};

const Spark = memo(function Spark({ g, study }) {
  const start = month(study.start);
  const bins = Array.from({ length: month(study.end - 1) - start + 1 }, () => [0, 0]);
  if (g.total) {
    for (const f of g.flights) bins[month(f.takeoff) - start][f.id === g.real ? 0 : 1]++;
  } else {
    for (const [t, n] of g.pias[0].reports) bins[month(t) - start][1] += n;
  }
  const max = Math.max(1, ...bins.map(([r, p]) => r + p)),
    w = 96 / bins.length;
  let real = '',
    pia = '';
  bins.forEach(([r, p], i) => {
    const a = Math.ceil((24 * r) / max),
      b = Math.ceil((24 * p) / max),
      x = (i + 0.5) * w;
    if (a) real += 'M' + x + ' 26v-' + a;
    if (b) pia += 'M' + x + ' ' + (26 - a) + 'v-' + b;
  });
  return (
    <svg className="spark" viewBox="0 0 96 28" aria-hidden="true" strokeWidth={w - 1}>
      <path d="M0 27H96" stroke="#d9e1ec" strokeWidth="2" strokeDasharray={w - 1 + ' 1'} />
      <path d={real} stroke="#5287ed" />
      <path d={pia} stroke="#24b6a2" />
    </svg>
  );
});

const Result = memo(function Result({ g, study, selected, query, onSelect }) {
  const match = query && !g.id.includes(query) && g.pias.find((l) => l.id.includes(query));
  const records = [...g.owners.records, ...g.owners.reports];
  const ownerHit = query && records.find((r) => normalize(r.name).includes(query));
  const link =
    associationMatch(g, query) ||
    g.owners.associations.find((a) => !ownerHit || a.issued === ownerHit.issued);
  const record =
    ownerHit ||
    (link
      ? g.owners.records.findLast((r) => r.name && r.issued === link.issued)
      : g.owners.records.findLast((r) => r.name) || g.owners.reports.at(-1));
  const qualifier = !record
    ? ''
    : record.source !== 'FAA'
      ? 'Reported · '
      : record.last < isoDay(study.end - 1)
        ? 'Earlier · '
        : '';
  const tail = g.owners.records.at(-1)?.registration;
  const brief = g.real
    ? (match ? 'PIA ' + match.id : units(g.pias.length, 'PIA')) +
      ' · ' +
      (g.conflict ? 'Overlap' : units(g.events.length, 'handoff'))
    : g.total
      ? units(g.total, 'flight')
      : 'Reports only';
  return (
    <button className="result" data-id={g.id} aria-pressed={selected} onClick={() => onSelect(g.id)}>
      <span className="result-text">
        <span className="result-first">
          <strong>{g.id}</strong>
          <small>{g.real ? tail : 'Unresolved'}</small>
          {(g.conflict || g.review) && <TriangleAlert className="icon-warning" size={14} />}
        </span>
        {g.real && (
          <span
            className="owner-label"
            title={
              record &&
              [record.name, record.source, date(record.first) + ' – ' + date(record.last)].join(' · ')
            }
          >
            {qualifier}
            {record?.name || (link ? 'No FAA name listed' : 'No owner listed')}
          </span>
        )}
        {link && (
          <span className="linked-label" title={roles[link.role] + ' · ' + link.name}>
            {link.role === 'charter' ? 'Charter' : link.role === 'operator' ? 'Operator' : 'Linked'} ·{' '}
            {link.name}
          </span>
        )}
        <span>{brief}</span>
      </span>
      <Spark g={g} study={study} />
    </button>
  );
});

function Guide({ study, data }) {
  return (
    <>
      <h2>Reading the PIA results</h2>
      <p id="coverage">
        {study.aliases.length} PIAs · {study.groups.filter((g) => g.real).length} real ICAOs ·{' '}
        {number(study.aliases.reduce((sum, l) => sum + l.flights.length, 0))} PIA flights
      </p>
      <h3>Real and privacy addresses</h3>
      <p>
        Groups collect Privacy ICAO Addresses (PIAs) by their predicted real ICAO. A year filter selects PIAs
        with a departure or flagged report in that year. It keeps the two-year predictions. Study years,
        report days, ownership dates and CSV exports use UTC.
      </p>
      <p>
        Press <kbd>/</kbd> to search by person, company, operator, registration or ICAO. Results include
        historical names in the selected period. Open Owners to see dates and sources.
      </p>
      <h3>Arrange the view</h3>
      <p>
        On desktop, drag the sidebar’s right edge to resize it or pull it left to collapse. Use the top-left
        button or <kbd>/</kbd> to reopen it. Drag the map’s left or bottom handle to resize the map. You can
        also focus a handle and use the arrow keys. Double-click it or press <kbd>Enter</kbd> to reset. Map
        only fills the window until you press <kbd>Esc</kbd> or exit.
      </p>
      <h3>Following the handoffs</h3>
      <p>
        Use the arrows or click a connector to compare the flight before an address change with the flight
        after it. Each bar spans consecutive flights with one ICAO. Ticks mark departures. Dots show days with
        only reports.
      </p>
      <p>
        Switch from Handoff to Flight to step through individual flights with the left and right arrows. Hold{' '}
        <kbd>Shift</kbd> with an arrow to jump to the next or previous day with departures. Play advances one
        flight at a time. Choose Day on the map to see all legs departing that day.
      </p>
      <p>
        Flight times default to your local time zone and clock format. Use the clock button to change them.
        The day selector follows your time zone. Preferences are saved in this browser.
      </p>
      <p>
        A handoff is inferred between flights. The exact switch time is unknown. Overlapping matches stay
        separate. An ICAO can be reused, particularly where a warning indicates missing or multiple airframe
        serials.
      </p>
      <p>
        Map lines connect estimated airports. Actual flight paths may differ. Click a flight or route to focus
        on it. Flights missing airport estimates stay in the flight list.
      </p>
      <h3>Owner records</h3>
      <p>
        FAA registration records can list trustees or leasing companies. Flight owner fields can identify an
        operator. An address match does not establish beneficial ownership or who was aboard. A name change
        can reflect a correction or a different aircraft.
      </p>
      <h3>People and organizations</h3>
      <p>
        {study.groups.filter((g) => g.owners.associations.length).length} aircraft have external associations
        in this period. Search for a person or company, then open Owners for the original sources. These links
        follow the aircraft registration and certificate. They do not identify passengers or establish who
        operated a particular flight. FAA Part 135 lists show charter authorization on the list date.
      </p>
      <h3>Sources and coverage</h3>
      <p>
        {date(data.first)} – {date(data.last)}. Coverage may be incomplete. No departure feed on{' '}
        {data.missing.map(date).join(' and ')}.
      </p>
      <p>
        Flight history derived from <a href="https://github.com/adsblol/globe_history_2025">ADSB.lol 2025</a>{' '}
        and <a href="https://github.com/adsblol/globe_history_2026">2026</a> under{' '}
        <a href="https://opendatacommons.org/licenses/odbl/1-0/">ODbL 1.0</a>. Airport references from{' '}
        <a href="https://ourairports.com/data/">OurAirports</a>. Registration and owner data from{' '}
        <a href="https://github.com/PlaneQuery/OpenAirframes">OpenAirframes</a> and the{' '}
        <a href="https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download">
          FAA
        </a>
        .
      </p>
    </>
  );
}

export default function Explorer({ preview, studyUrl }) {
  const [data, setData] = useState(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    fetch(studyUrl, { signal: controller.signal, priority: 'low' })
      .then((response) => {
        if (!response.ok) throw new Error('Study unavailable');
        return response.json();
      })
      .then((study) => startTransition(() => setData(study)))
      .catch((error) => {
        if (error.name !== 'AbortError') setFailed(true);
      });
    return () => controller.abort();
  }, [studyUrl]);
  return (
    <TimeProvider>
      <Browser preview={preview} data={data} failed={failed} />
    </TimeProvider>
  );
}

function Browser({ preview, data, failed }) {
  const [year, setYear] = useState(0);
  const [q, setQuery] = useState('');
  const [filter, setFilter] = useState('all');
  const [status, setStatus] = useState('all');
  const [sort, setSort] = useState('id');
  const [selection, setSelection] = useState(preview.selection);
  const [drawer, setDrawer] = useState(false);
  const selectAircraft = useCallback((id) => {
    setDrawer(false);
    setSelection(id);
  }, []);
  const [collapsed, setCollapsed] = useLayoutPreference('sidebarHidden', 0);
  const [mapOnly, setMapOnly] = useState(false);
  const savedScroll = useRef(0);
  const sidebarLabel = collapsed ? 'Show sidebar' : 'Hide sidebar';
  const [extras, setExtras] = useState(false);
  const [modal, setModal] = useState('');
  const search = useRef(null),
    dialog = useRef(null),
    main = useRef(null),
    list = useRef(null);
  // Accept typing immediately, but never report a partial set of search results.
  const query = data ? normalize(q) : '';
  const opening = useMemo(() => makeStudy(preview.data), [preview]);
  const study = useMemo(() => (data ? makeStudy(data, year) : opening), [data, year, opening]);
  const visible = useMemo(() => {
    const score = ranks[sort][1];
    return study.groups
      .filter(
        (g) =>
          (status === 'all' || status === (g.real ? 'matched' : 'unresolved')) &&
          filters[filter][1](g) &&
          searchGroup(g, query),
      )
      .sort((a, b) => score(b) - score(a) || compareGroups(a, b));
  }, [study, sort, filter, status, query]);
  const g = visible.find((g) => g.id === selection) || visible[0];
  // Flight history and the map track flights by reference. Preserve those
  // objects when the full sidebar arrives, even during playback.
  const detail = (!year && opening.groups.find((row) => row.id === g?.id)) || g;
  const observed = data ? study.aliases.length : preview.counts.observed;
  const matched = data ? study.aliases.filter((l) => l.pia.real).length : preview.counts.matched;
  const period = date(study.start) + ' – ' + date(study.end - 1);
  const rows = [
    ['addresses', 'PIA results', visible.reduce((n, g) => n + g.pias.length, 0)],
    ['handoffs', 'Inferred handoffs', visible.reduce((n, g) => n + g.events.length, 0)],
    [
      'owners',
      'Owner records',
      visible.reduce((n, g) => n + g.owners.reports.length + g.owners.records.length, 0),
    ],
    [
      'associations',
      'Associations and sources',
      visible.reduce((n, g) => n + g.owners.associations.reduce((m, a) => m + a.sources.length, 0), 0),
    ],
    ['flights', 'Flights for ' + g?.id, g?.total],
  ];
  function reset() {
    setQuery('');
    setFilter('all');
    setStatus('all');
    setExtras(false);
  }
  useLayoutEffect(() => {
    const box = list.current;
    const el = box.querySelector('[aria-pressed="true"]');
    if (
      el &&
      box.clientHeight &&
      (el.offsetTop < box.scrollTop || el.offsetTop + el.offsetHeight > box.scrollTop + box.clientHeight)
    ) {
      const previous = el.previousElementSibling?.previousElementSibling;
      box.scrollTop = previous && box.clientHeight >= 3 * el.offsetHeight ? previous.offsetTop : el.offsetTop;
    }
  }, [g, drawer, visible, collapsed, mapOnly]);
  useEffect(() => {
    main.current.scrollTop = 0;
    savedScroll.current = 0;
  }, [detail]);
  const toggleMap = useCallback(() => {
    if (!mapOnly) savedScroll.current = main.current.scrollTop;
    setMapOnly(!mapOnly);
    requestAnimationFrame(() => {
      if (main.current) main.current.scrollTop = mapOnly ? savedScroll.current : 0;
    });
  }, [mapOnly]);
  useEffect(() => {
    const narrow = matchMedia('(max-width: 820px)');
    const closeDrawer = () => setDrawer(false);
    const key = (e) => {
      if (document.querySelector('dialog[open]')) return;
      if (e.key === 'Escape') {
        if (drawer || mapOnly) e.preventDefault();
        if (drawer) closeDrawer();
        else if (mapOnly) toggleMap();
      }
      if (e.key === '/' && !e.target.matches('input,select')) {
        e.preventDefault();
        if (narrow.matches || mapOnly) setDrawer(true);
        else setCollapsed(0);
        requestAnimationFrame(() => {
          search.current?.focus();
          search.current?.select();
        });
      }
    };
    document.addEventListener('keydown', key);
    narrow.addEventListener('change', closeDrawer);
    return () => {
      document.removeEventListener('keydown', key);
      narrow.removeEventListener('change', closeDrawer);
    };
  }, [drawer, mapOnly, setCollapsed, toggleMap]);
  function open(name) {
    setModal(name);
    dialog.current.showModal();
  }
  return (
    <>
      <div className="explorer-bar" hidden={mapOnly}>
        <header>
          <button
            className="icon-btn mobile"
            aria-label="Browse aircraft"
            aria-controls="sidebar"
            aria-expanded={drawer}
            onClick={() => setDrawer(true)}
          >
            <Menu />
          </button>
          <button
            className="icon-btn sidebar-toggle"
            aria-label={sidebarLabel}
            title={sidebarLabel}
            aria-controls="sidebar"
            aria-expanded={!collapsed}
            onClick={() => setCollapsed(collapsed ? 0 : 1)}
          >
            {collapsed ? <PanelLeftOpen /> : <PanelLeftClose />}
          </button>
          <SiteNav />
        </header>
        <div className="actions" role="group" aria-label="Explorer controls">
          <label className="period">
            <CalendarDays />
            {period}
            <ChevronDown />
            <select
              id="period"
              disabled={!data}
              aria-label="Observation period"
              value={year}
              onChange={(e) => setYear(+e.target.value)}
            >
              <option value="0">Full period</option>
              <option>2025</option>
              <option>2026</option>
            </select>
          </label>
          <TimeButton />
          <button id="guide-open" aria-label="Data guide" disabled={!data} onClick={() => open('guide')}>
            <CircleHelp />
            <span>Data guide</span>
          </button>
          <button
            id="export"
            className="primary"
            aria-label="Export CSV"
            disabled={!data || !g}
            onClick={() => open('downloads')}
          >
            <Download />
            <span>Export CSV</span>
          </button>
        </div>
      </div>
      <div
        className={
          'layout' +
          (drawer ? ' browsing' : '') +
          (collapsed ? ' collapsed' : '') +
          (mapOnly ? ' map-only' : '')
        }
      >
        {drawer && <div id="shade" onClick={() => setDrawer(false)} />}
        <ResizableSidebar collapsed={collapsed} setCollapsed={setCollapsed} mapOnly={mapOnly}>
          <div className="sidebar-top">
            <div className="heading">
              <h2>PIA results</h2>
              <button
                className="icon-btn"
                aria-label="Filters"
                disabled={!data}
                title="Filter results"
                aria-expanded={extras}
                onClick={() => {
                  if (extras) setFilter('all');
                  setExtras(!extras);
                }}
              >
                <SlidersHorizontal />
              </button>
              <button className="icon-btn mobile" aria-label="Close results" onClick={() => setDrawer(false)}>
                <X />
              </button>
            </div>
            <div className="search">
              <Search />
              <input
                type="search"
                id="query"
                ref={search}
                value={q}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Name, company, tail or ICAO"
                aria-label="Search owner, person, company, operator, tail or ICAO"
                spellCheck={false}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && data && g) {
                    e.target.blur();
                    setDrawer(false);
                  }
                }}
              />
              <kbd>/</kbd>
            </div>
            {extras && (
              <div id="filters">
                <select
                  id="condition"
                  value={filter}
                  aria-label="Filter results"
                  onChange={(e) => setFilter(e.target.value)}
                >
                  {Object.entries(filters).map(([k, [name]]) => (
                    <option key={k} value={k}>
                      {name}
                    </option>
                  ))}
                </select>
              </div>
            )}
            <div id="status">
              {[
                ['all', 'All PIAs', observed],
                ['matched', 'Matched', matched],
                ['unresolved', 'Unresolved', observed - matched],
              ].map(([k, label, n]) => (
                <button key={k} disabled={!data} aria-pressed={status === k} onClick={() => setStatus(k)}>
                  <b>{n}</b>
                  {label}
                </button>
              ))}
            </div>
          </div>
          <div id="list-controls">
            {failed ? (
              <span role="alert">
                Study unavailable. <button onClick={() => location.reload()}>Retry</button>
              </span>
            ) : (
              <span role="status">
                {data
                  ? units(visible.length, 'group')
                  : 'Loading ' + units(preview.counts.groups, 'group') + '…'}
              </span>
            )}
            <label>
              <ArrowUpDown size={15} />
              <select
                id="sort"
                disabled={!data}
                aria-label="Sort results"
                value={sort}
                onChange={(e) => {
                  setSort(e.target.value);
                  setSelection('');
                  list.current.scrollTop = 0;
                }}
              >
                {Object.entries(ranks).map(([k, [name]]) => (
                  <option key={k} value={k}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div id="results" ref={list} aria-busy={!data && !failed}>
            {visible.map((row) => (
              <Result
                key={row.id}
                g={row}
                study={study}
                query={query}
                selected={g === row}
                onSelect={selectAircraft}
              />
            ))}
            {!g && (
              <button data-clear onClick={reset}>
                Clear filters
              </button>
            )}
          </div>
        </ResizableSidebar>
        <main ref={main} inert={drawer}>
          {g ? (
            <Detail
              key={g.id + '-' + year}
              group={detail}
              study={study}
              airports={(data || preview.data).airports}
              query={query}
              mapOnly={mapOnly}
              toggleMap={toggleMap}
              browse={() => setDrawer(true)}
            />
          ) : (
            <div id="no-match">
              <Search />
              <h2>No results found</h2>
              <p>Try another name, registration or ICAO.</p>
              <button className="primary" onClick={reset}>
                Clear filters
              </button>
              {mapOnly && <button onClick={toggleMap}>Exit map only</button>}
            </div>
          )}
        </main>
      </div>
      <dialog ref={dialog} id={modal} aria-label={modal === 'guide' ? 'Data guide' : 'Export CSV'}>
        <form method="dialog">
          <button className="icon-btn" aria-label="Close">
            <X />
          </button>
        </form>
        {modal === 'guide' ? (
          <Guide study={study} data={data} />
        ) : (
          <>
            <h2>Export CSV</h2>
            <p>{period} · Filtered groups · UTC</p>
            <div id="export-options">
              {rows
                .filter((r) => r[2])
                .map(([k, label, n]) => (
                  <button
                    key={k}
                    onClick={() => {
                      download(k, visible, g, study, year);
                      dialog.current.close();
                    }}
                  >
                    <Download />
                    {label}
                    <span>{units(n, 'row')}</span>
                  </button>
                ))}
            </div>
          </>
        )}
      </dialog>
    </>
  );
}
