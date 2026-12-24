import dynamic from 'next/dynamic';
import { useEffect, useMemo, useState } from 'react';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  CircleCheck,
  Copy,
  History,
  Info,
  Link2,
  Plane,
  Radio,
} from 'lucide-react';
import { associationMatch, isoDay, ownerFocus, ownerOn, roles } from '../model';
import { airport, date, duration, kind, number, reason, stamp } from './format';
import Timeline from './Timeline';
import Records from './Records';
import ResizableView from './ResizableView';

const RouteMap = dynamic(() => import('./RouteMap'), {
  ssr: false,
  loading: () => <div className="loading">Loading map…</div>,
});

function Summary({ g, at, query, onOwners }) {
  const [copied, setCopied] = useState(false);
  const owner = ownerOn(g, at);
  const reported = !owner?.name && g.owners.reports.find((r) => r.dates.includes(isoDay(at)));
  const tail = owner?.registration || g.owners.records.at(-1)?.registration;
  const links = g.owners.associations;
  const matching = associationMatch(g, query);
  const link =
    matching && matching.issued === owner?.issued ? matching : links.find((a) => a.issued === owner?.issued);
  const names = new Set(links.map((a) => a.name));
  const metric = (n, label) => (
    <div>
      <b>{number(n)}</b>
      <span>{label}</span>
    </div>
  );
  async function copy() {
    try {
      await navigator.clipboard.writeText(g.id);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(document.querySelector('h1'));
      getSelection().removeAllRanges();
      getSelection().addRange(range);
    }
  }
  return (
    <div id="summary">
      <div className="identity">
        <span className="aircraft">{g.real ? <Plane /> : <Radio />}</span>
        <div className="title-block">
          <div className="id-line">
            <h1 title={g.real ? 'Predicted real ICAO' : 'Unresolved PIA'}>{g.id}</h1>
            <button className="icon-btn" id="copy" onClick={copy} aria-label="Copy ICAO">
              {copied ? <Check /> : <Copy />}
            </button>
            {tail && <b className="tail">{tail}</b>}
            <span className={'status-badge ' + (g.real ? 'matched' : '')}>
              {g.real ? (
                <>
                  <CircleCheck />
                  Matched
                </>
              ) : (
                'Unresolved'
              )}
            </span>
          </div>
          {g.real ? (
            <button
              className="owner-link"
              onClick={onOwners}
              title={
                (reported ? 'Reported owner or operator' : 'FAA register') +
                ' for ' +
                date(at) +
                ' · View ownership history'
              }
            >
              <History size={15} />
              <strong>
                {owner?.name || (reported ? 'Reported · ' + reported.name : 'Owner not listed')}
              </strong>
              <span>· {date(at)}</span>
              <ChevronRight size={14} />
            </button>
          ) : (
            <span className="unresolved-label">Privacy ICAO address</span>
          )}
          {!!links.length && (
            <button
              className="owner-link association-link"
              onClick={onOwners}
              title={link ? roles[link.role] + ' · ' + link.name : 'View associations across certificates'}
            >
              <Link2 />
              {link && <strong>{link.name}</strong>}
              {link && names.size > 1 && <span>+{names.size - 1}</span>}
              <span>{link && '· '}Associations &amp; sources</span>
              <ChevronRight />
            </button>
          )}
        </div>
      </div>
      <div className="metrics">
        {g.real ? (
          <>
            {metric(g.pias.length, 'PIA addresses')}
            {metric(g.events.length, 'Handoffs')}
          </>
        ) : (
          <>
            {metric(g.pias[0].days, 'Days seen')}
            {metric(g.pias[0].count, 'Reports')}
          </>
        )}
        {metric(g.total, 'Flights')}
      </div>
    </div>
  );
}

function Stepper({ g, step, flight, onStep, onFlight, flights, day, tab }) {
  if (day != null)
    return (
      <div className="no-changes">
        <Info />
        {tab === 'reports' ? 'Report day' : 'Registration record'} · {date(day)} UTC
      </div>
    );
  if (tab === 'flights' && !flight && flights.length)
    return (
      <button className="no-changes" onClick={() => onFlight(flights[0])}>
        <Plane size={17} /> Inspect first flight · {stamp(flights[0].takeoff)} UTC <ChevronRight size={16} />
      </button>
    );
  const n = g.events.length;
  if (!n && !flight)
    return (
      <div className="no-changes">
        <Info />
        {!g.real
          ? 'No real ICAO assigned in this study.'
          : g.conflict
            ? 'Select an address to inspect its flights separately.'
            : 'No address changes between consecutive flights in this period.'}
      </div>
    );
  const count = flight ? flights.length : n;
  const index = flight ? flights.indexOf(flight) : step;
  const jump = (i) => (flight ? onFlight(flights[i]) : onStep(i));
  const e = g.events[step];
  function endpoint(id, place, time, label) {
    return (
      <div className={'endpoint ' + kind(g, id)}>
        <b>{id}</b>
        <span>
          {label} {airport(place)} · {stamp(time)}
        </span>
      </div>
    );
  }
  return (
    <>
      <div className="stepping">
        <button
          aria-label={flight ? 'Previous flight' : 'Previous handoff'}
          disabled={index <= 0}
          onClick={() => jump(index - 1)}
        >
          <ChevronLeft />
        </button>
        <div>
          <span>{flight ? 'Flight' : 'Handoff'}</span>
          <b>
            {index + 1} <em>of {number(count)}</em>
          </b>
        </div>
        <button
          aria-label={flight ? 'Next flight' : 'Next handoff'}
          disabled={index >= count - 1}
          onClick={() => jump(index + 1)}
        >
          <ChevronRight />
        </button>
      </div>
      <div className="comparison" aria-live="polite">
        {flight
          ? endpoint(flight.id, flight.from, flight.takeoff, 'Dep.')
          : endpoint(e.arrival.id, e.arrival.to, e.arrival.landing, 'Arr.')}
        <div className="gap">
          <div />
          {flight ? duration(flight.landing - flight.takeoff) : duration(e.gap) + ' gap'}
        </div>
        {flight
          ? endpoint(flight.id, flight.to, flight.landing, 'Arr.')
          : endpoint(e.departure.id, e.departure.from, e.departure.takeoff, 'Dep.')}
      </div>
    </>
  );
}

export default function Detail({ group: g, study, airports, query, mapOnly, toggleMap, browse }) {
  const [step, setStep] = useState(0);
  const [flight, setFlight] = useState(null);
  const [tab, setTab] = useState(g.events.length ? 'handoffs' : g.total ? 'flights' : 'reports');
  const [lane, setLane] = useState(g.conflict ? g.pias[0].id : '');
  const [day, setDay] = useState(null);
  const [expanded, setExpanded] = useState(false);
  const flights = useMemo(() => (lane ? g.flights.filter((f) => f.id === lane) : g.flights), [g, lane]);
  const event = g.events[step];
  const active = day == null && tab !== 'flights' ? event : null;
  const selected = useMemo(
    () => (flight ? [flight] : active ? [active.arrival, active.departure] : []),
    [active, flight],
  );
  const at = day ?? flight?.takeoff ?? active?.departure.takeoff ?? flights.at(-1)?.takeoff ?? g.last;

  function openTab(name) {
    setTab(name);
    if (tab !== name) setDay(null);
    setExpanded(false);
    if (name === 'handoffs' || name === 'flights' || name === 'reports') {
      setFlight(null);
      setLane(g.conflict ? g.pias[0].id : '');
    }
  }
  function revealRecords(name) {
    openTab(name);
    requestAnimationFrame(() => document.querySelector('.records')?.scrollIntoView({ block: 'nearest' }));
  }
  function showFlightFromTable(f) {
    chooseFlight(f);
    requestAnimationFrame(() => document.querySelector('.map-pane')?.scrollIntoView({ block: 'nearest' }));
  }
  function chooseStep(i, expand = false) {
    if (!g.events[i]) return;
    setStep(i);
    setFlight(null);
    setDay(null);
    setTab('handoffs');
    setLane('');
    setExpanded(expand && !(expanded && step === i));
  }
  function chooseFlight(f) {
    if (!f) return;
    setFlight(f);
    setTab('flights');
    setDay(null);
    if (g.conflict || (lane && f.id !== lane)) setLane(f.id);
  }
  function chooseLane(l) {
    setLane(l.id);
    setFlight(null);
    setDay(null);
    setTab(l.flights.length ? 'flights' : 'reports');
  }
  function report(l, t) {
    setFlight(null);
    setLane(l.id);
    setTab('reports');
    setDay(t);
  }
  function changeLane(id) {
    setLane(id);
    setFlight(null);
    setDay(null);
  }
  useEffect(() => {
    if (!query) return;
    const index = g.events.findIndex((e) => e.arrival.id === query || e.departure.id === query);
    if (index >= 0) {
      setStep(index);
      setTab('handoffs');
      setFlight(null);
      setDay(null);
      setLane('');
      setExpanded(false);
    } else if (g.dated.some((r) => r.real === query) && query !== g.real) setTab('evidence');
    else if (query.length > 1 && !g.lanes.some((l) => l.id.includes(query))) {
      const focus = ownerFocus(g, query);
      if (!focus) return;
      setStep(focus.step);
      setFlight(focus.flight);
      setDay(focus.day);
      setLane(g.conflict ? g.real : '');
      setExpanded(false);
      setTab('owners');
    }
  }, [g, query]);
  useEffect(() => {
    function key(e) {
      if (
        document.querySelector('dialog[open],.browsing') ||
        e.target.closest('input,select,.route-map,[role="separator"]') ||
        e.altKey ||
        e.metaKey ||
        e.ctrlKey
      )
        return;
      if (!['ArrowRight', 'ArrowLeft'].includes(e.key)) return;
      const delta = e.key === 'ArrowRight' ? 1 : -1;
      if (flight) chooseFlight(flights[flights.indexOf(flight) + delta]);
      else if (tab === 'flights') chooseFlight(delta > 0 ? flights[0] : flights.at(-1));
      else chooseStep(step + delta);
    }
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  });
  const alerts = [];
  if (!g.real) alerts.push('No whole-period match. Resolver reason — ' + reason(g.pias[0].pia) + '.');
  if (g.review)
    alerts.push('Missing or multiple registered serials. These flights may involve different aircraft.');
  if (g.conflict) alerts.push('Flight intervals overlap. Address histories are shown separately.');
  if (g.real && !g.lanes[0].flights.length) alerts.push('No flights under the real ICAO in this period.');
  return (
    <section id="details" aria-label="Aircraft details">
      <Summary g={g} at={at} query={query} onOwners={() => revealRecords('owners')} />
      {!!alerts.length && (
        <div id="notice">
          <Info />
          <span>{alerts.join(' ')}</span>
          <button onClick={() => revealRecords('evidence')}>View evidence</button>
        </div>
      )}
      <section className="timeline">
        <ResizableView
          aircraft={g.id}
          mapOnly={mapOnly}
          toggleMap={toggleMap}
          browse={browse}
          timeline={
            <Timeline
              group={g}
              study={study}
              step={active ? step : -1}
              flight={flight}
              query={query}
              onStep={chooseStep}
              onFlight={chooseFlight}
              onLane={chooseLane}
              onReport={report}
            />
          }
        >
          <RouteMap
            flights={g.conflict || tab === 'flights' ? flights : g.flights}
            real={g.real}
            selected={selected}
            onSelect={chooseFlight}
            airports={airports}
          />
        </ResizableView>
        <div id="stepper">
          <Stepper
            g={g}
            step={step}
            flight={flight}
            day={day}
            tab={tab}
            flights={flights}
            onStep={chooseStep}
            onFlight={chooseFlight}
          />
        </div>
      </section>
      <Records
        g={g}
        at={at}
        step={step}
        flight={flight}
        lane={lane}
        flights={flights}
        day={day}
        expanded={expanded}
        tab={tab}
        query={query}
        onTab={openTab}
        onStep={chooseStep}
        onFlight={showFlightFromTable}
        onLane={chooseLane}
        onFilter={changeLane}
      />
      <footer>
        All times UTC · Flight data from <a href="https://www.adsb.lol/">ADSB.lol</a> under{' '}
        <a href="https://opendatacommons.org/licenses/odbl/1-0/">ODbL 1.0</a> · Airports from{' '}
        <a href="https://ourairports.com/data/">OurAirports</a>
      </footer>
    </section>
  );
}
