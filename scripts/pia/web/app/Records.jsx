import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, ArrowUpDown, ChevronDown, ChevronLeft, ChevronRight, ExternalLink } from 'lucide-react';
import { flightForOwner, normalize, ownerOn, roles, utcDay } from '../model';
import { airport, date, duration, kind, number, reason, units } from './format';
import { useTime } from './TimePreferences';

const pageSize = 40;

function Chip({ g, id }) {
  return <span className={'chip ' + kind(g, id)}>{id}</span>;
}
function Grid({ headers, children, mode, viewport }) {
  return (
    <div className="scroll-table" ref={viewport}>
      <table className={mode}>
        <thead>
          <tr>
            {headers.map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}

function Associations({ links, query }) {
  if (!links.length) return <p className="note">No sourced association for this period.</p>;
  return (
    <section className="note associations" aria-label="People and organizations">
      <h3>People and organizations</h3>
      <p>
        Sources link these names to the aircraft. The links do not establish ownership, operation of a
        particular flight or who was aboard.
      </p>
      {links.map((link) => (
        <div
          className={'association' + (query && normalize(link.name).includes(query) ? ' search-hit' : '')}
          key={[link.issued, link.role, link.name].join('/')}
        >
          <div>
            <small>{roles[link.role]}</small>
            <strong>{link.name}</strong>
          </div>
          <div>
            <small>
              FAA registrant · {link.registration} · Issued {date(link.issued)}
            </small>
            {link.registrants.join(' · ') || 'FAA name unavailable in this period'}
          </div>
          <div>
            {link.sources.map((s) => (
              <div key={s.url + s.asOf}>
                <a href={s.url} target="_blank" rel="noopener noreferrer">
                  {s.label} <ExternalLink />
                </a>
                <small>
                  {link.role === 'charter' ? 'List dated' : 'Checked'} {date(s.asOf)}
                </small>
              </div>
            ))}
          </div>
        </div>
      ))}
    </section>
  );
}

function Owners({ g, at, query, onFlight }) {
  const { records, reports } = g.owners;
  const selected = ownerOn(g, at);
  const highlight = (r) => query && normalize(r.name).includes(query);
  return (
    <div className="owners">
      <Associations links={g.owners.associations} query={query} />
      <div className="note">
        <h3>FAA registration history · {g.real}</h3>
        <p>
          Dates reflect registry observations in the selected period. An actual sale may have a different
          date. Listings can name trustees or leasing companies. Select a linked name to see the first flight
          under the real ICAO during that listing.
        </p>
      </div>
      {records.length ? (
        <Grid headers={['Registered owner', 'Registration', 'From', 'Through', 'Record']}>
          {records.map((r, i) => {
            const f = r.name && flightForOwner(g, r);
            return (
              <tr key={i} className={highlight(r) ? 'search-hit' : r === selected ? 'selected' : ''}>
                <td className="name">
                  {f ? (
                    <button onClick={() => onFlight(f)}>
                      {r.name} <ChevronRight size={14} />
                    </button>
                  ) : (
                    r.name || 'Name unavailable'
                  )}
                </td>
                <td>{r.registration}</td>
                <td>{date(r.first)}</td>
                <td>{date(r.last)}</td>
                <td>{r.status === 'Valid Registration' ? r.type || r.status : r.status}</td>
              </tr>
            );
          })}
        </Grid>
      ) : (
        <p className="note">No FAA listing for this period.</p>
      )}
      <div className="note">
        <h3>Reported owner or operator</h3>
        <p>
          These names appear in the real ICAO’s flight data or same-day ADS-B metadata. They apply only to
          observed days. Select a name to see the first corresponding flight.
        </p>
      </div>
      {reports.length ? (
        <Grid headers={['Reported name', 'Source', 'First report', 'Last report', 'Days']}>
          {reports.map((r, i) => {
            const f = flightForOwner(g, r);
            return (
              <tr key={i} className={highlight(r) ? 'search-hit' : ''}>
                <td className="name">
                  <button disabled={!f} onClick={() => onFlight(f)}>
                    {r.name} <ChevronRight size={14} />
                  </button>
                </td>
                <td>{r.source === 'Flight' ? 'Flight owner field' : 'ADS-B ownOp'}</td>
                <td>{date(r.first)}</td>
                <td>{date(r.last)}</td>
                <td>
                  <details>
                    <summary>{r.days}</summary>
                    {r.dates.map((d) => (
                      <span key={d}>{d}</span>
                    ))}
                  </details>
                </td>
              </tr>
            );
          })}
        </Grid>
      ) : (
        <p className="note">No reported names for this period.</p>
      )}
      <div className="note sources">
        Data from{' '}
        <a href="https://github.com/PlaneQuery/OpenAirframes/releases/tag/openairframes-2026-12-22-main">
          OpenAirframes and FAA
        </a>{' '}
        ·{' '}
        <a href="https://github.com/PlaneQuery/OpenAirframes/releases/tag/openairframes-2026-12-24-main">
          ADS-B archive
        </a>
      </div>
    </div>
  );
}

function Evidence({ g, onLane }) {
  return (
    <>
      <Grid
        headers={[
          'PIA',
          'Resolver reason',
          'First seen',
          'Last seen',
          'Days',
          'Flights',
          'Reports',
          'Timeline',
          'Serials',
        ]}
      >
        {g.pias.map((l) => (
          <tr key={l.id}>
            <td>
              <button onClick={() => onLane(l)}>
                <Chip g={g} id={l.id} />
              </button>
            </td>
            <td className="reason">{reason(l.pia)}</td>
            <td>{date(l.first)}</td>
            <td>{date(l.last)}</td>
            <td>{l.days}</td>
            <td>{l.flights.length}</td>
            <td>{number(l.count)}</td>
            <td>{l.pia.compatible === null ? '—' : l.pia.compatible ? 'Compatible' : 'Overlap'}</td>
            <td>{g.real ? (l.pia.serials ?? 'Unknown') : '—'}</td>
          </tr>
        ))}
      </Grid>
      {g.pias.map((l) => {
        const overlap = l.pia.overlap;
        const dated = g.dated
          .filter((e) => e.pia === l.id)
          .sort((a, b) => (a.day || a.first).localeCompare(b.day || b.first));
        if (!dated.length && !overlap) return null;
        return (
          <div className="note" key={l.id}>
            <h3>Additional evidence for {l.id}</h3>
            {overlap && (
              <p>
                Across the study, {units(overlap.overlaps, 'flight overlap')},{' '}
                {units(overlap.changes, 'observed change')} and {units(overlap.aligned, 'aligned report')} on{' '}
                {units(overlap.days, 'day')}.
              </p>
            )}
            {!!dated.length && (
              <>
                <p>These observations apply only to the UTC dates listed.</p>
                <Grid headers={['Date', 'Real ICAO', 'Evidence', 'Count']}>
                  {dated.map((e, i) => (
                    <tr key={i}>
                      <td>{e.day || e.first + ' – ' + e.last}</td>
                      <td>{e.real}</td>
                      <td>
                        {e.first
                          ? 'Date-limited link'
                          : e.source
                            ? e.source.replaceAll('_', ' ')
                            : 'Observed changes' + (e.delayed ? ' (delayed identification)' : '')}
                      </td>
                      <td>
                        {e.first ? '—' : e.source ? units(e.flights, 'flight') : units(e.changes, 'change')}
                      </td>
                    </tr>
                  ))}
                </Grid>
              </>
            )}
          </div>
        );
      })}
    </>
  );
}

function Handoff({ g, e, index, active, open, onStep }) {
  const { stamp, zoneLabel } = useTime();
  const { arrival: a, departure: b, gap } = e;
  const place = a.to && a.to === b.from ? a.to : airport(a.to) + ' → ' + airport(b.from);
  return (
    <>
      <tr
        className={'handoff' + (active ? ' selected' : '')}
        data-change={index}
        onClick={() => onStep(index, true)}
      >
        <td>{String(index + 1).padStart(2, '0')}</td>
        <td>
          <button
            className="pair"
            aria-expanded={open}
            aria-label={'Handoff ' + (index + 1) + ', ' + a.id + ' to ' + b.id}
          >
            <Chip g={g} id={a.id} />
            <ArrowRight />
            <Chip g={g} id={b.id} />
          </button>
        </td>
        <td>{stamp(a.landing)}</td>
        <td>{stamp(b.takeoff)}</td>
        <td className="airport">{place}</td>
        <td>{duration(gap)}</td>
        <td>{open ? <ChevronDown /> : <ChevronRight />}</td>
      </tr>
      {open && (
        <tr>
          <td colSpan={7} className="expanded">
            {[a, b].map((f) => (
              <div key={f.takeoff}>
                <Chip g={g} id={f.id} />
                <span>
                  {airport(f.from)} <ArrowRight /> {airport(f.to)}
                </span>
                <span>
                  {stamp(f.takeoff)} – {stamp(f.landing)} {zoneLabel}
                </span>
                <small>{ownerOn(g, f.takeoff)?.name || 'No FAA name'}</small>
              </div>
            ))}
          </td>
        </tr>
      )}
    </>
  );
}

function Flight({ g, f, selected, onFlight }) {
  const { stamp } = useTime();
  return (
    <tr className={selected ? 'selected' : ''} onClick={() => onFlight(f)}>
      <td>
        <button title="Show flight on map">
          <Chip g={g} id={f.id} />
        </button>
      </td>
      <td>{f.id === g.real ? 'Real' : 'PIA'}</td>
      <td className="airport">
        {airport(f.from)} → {airport(f.to)}
      </td>
      <td>{stamp(f.takeoff)}</td>
      <td>{stamp(f.landing)}</td>
      <td>{duration(f.landing - f.takeoff)}</td>
    </tr>
  );
}

export default function Records({
  g,
  at,
  step,
  flight,
  lane,
  flights,
  day,
  expanded,
  tab,
  query,
  onTab,
  onStep,
  onFlight,
  onLane,
  onFilter,
}) {
  const { zoneLabel } = useTime();
  const columns = {
    handoffs: [
      '#',
      'ICAO change',
      'Last arrival · ' + zoneLabel,
      'Next departure · ' + zoneLabel,
      'Airport',
      'Gap',
      '',
    ],
    flights: ['ICAO', 'Type', 'Route', 'Takeoff · ' + zoneLabel, 'Landing · ' + zoneLabel, 'Duration'],
    reports: ['PIA', 'Day · UTC', 'Flagged reports', 'Flights'],
  };
  const [newest, setNewest] = useState(false);
  const [manual, setManual] = useState(null);
  const viewport = useRef(null);
  const tabs = [
    ['handoffs', 'Handoffs', g.events.length],
    ['flights', 'Flights', g.total],
    ['owners', 'Owners', g.real ? null : 0],
    ['evidence', 'Evidence', g.pias.length],
    ['reports', 'Report days', g.pias.reduce((n, l) => n + l.reports.length, 0)],
  ];
  const lanes = g.lanes.filter((l) => (tab === 'flights' ? l.flights.length : l.reports.length));
  const rows = useMemo(() => {
    let items = [];
    if (tab === 'handoffs') items = g.events.map((e, index) => ({ e, index }));
    if (tab === 'flights') items = flights;
    if (tab === 'reports') {
      items = g.pias
        .filter((l) => !lane || l.id === lane)
        .flatMap((l) => {
          const counts = new Map();
          for (const f of l.flights) {
            const t = utcDay(f.takeoff);
            counts.set(t, (counts.get(t) || 0) + 1);
          }
          return l.reports.map(([t, n]) => ({ id: l.id, t, n, total: counts.get(t) || 0 }));
        })
        .sort((a, b) => a.t - b.t);
    }
    return newest ? items.toReversed() : items;
  }, [g, tab, flights, lane, newest]);
  const active = rows.findIndex((r) =>
    tab === 'handoffs' ? r.index === step : tab === 'reports' ? r.t === day : r === flight,
  );
  const page =
    manual?.rows === rows && manual.active === active
      ? manual.page
      : Math.floor(Math.max(0, active) / pageSize);
  const start = page * pageSize;
  useLayoutEffect(() => {
    const el = viewport.current;
    if (!el) return;
    const tr = el.querySelector('.selected');
    if (!tr) el.scrollTop = 0;
    else if (
      tr.offsetTop - el.scrollTop < 40 ||
      tr.offsetTop + tr.offsetHeight > el.scrollTop + el.clientHeight
    )
      el.scrollTop = tr.offsetTop - 40;
  }, [rows, active, page]);
  const move = (page) => setManual({ rows, active, page });
  return (
    <section className="records" aria-label="Flight and address records">
      <div className="record-tools">
        <div id="tabs">
          {tabs
            .filter((t) => t[2] !== 0)
            .map(([k, label, n]) => (
              <button
                key={k}
                data-tab={k}
                aria-pressed={tab === k}
                onClick={() => {
                  setManual(null);
                  onTab(k);
                }}
              >
                {label}
                {n !== null && <span>{number(n)}</span>}
              </button>
            ))}
        </div>
        {columns[tab] && (
          <div id="table-actions">
            {tab !== 'handoffs' && lanes.length > 1 && (
              <select
                id="lane-filter"
                value={lane}
                aria-label="Filter by ICAO"
                onChange={(e) => onFilter(e.target.value)}
              >
                {!(g.conflict && tab === 'flights') && <option value="">All ICAOs</option>}
                {lanes.map((l) => (
                  <option key={l.id}>{l.id}</option>
                ))}
              </select>
            )}
            <button id="order" onClick={() => setNewest(!newest)}>
              <ArrowUpDown />
              {newest ? 'Newest' : 'Oldest'} first
            </button>
          </div>
        )}
      </div>
      <div id="table">
        {tab === 'owners' ? (
          <Owners g={g} at={at} query={query} onFlight={onFlight} />
        ) : tab === 'evidence' ? (
          <Evidence g={g} onLane={onLane} />
        ) : (
          <Grid headers={columns[tab]} mode={tab} viewport={viewport}>
            {rows.slice(start, start + pageSize).map((r, i) => {
              const selected = i + start === active;
              if (tab === 'handoffs')
                return (
                  <Handoff
                    key={r.index}
                    {...r}
                    g={g}
                    active={selected}
                    open={expanded && selected}
                    onStep={onStep}
                  />
                );
              if (tab === 'flights')
                return (
                  <Flight key={r.id + '-' + r.takeoff} g={g} f={r} selected={selected} onFlight={onFlight} />
                );
              return (
                <tr key={r.id + '-' + r.t} className={selected ? 'selected' : ''}>
                  <td>
                    <Chip g={g} id={r.id} />
                  </td>
                  <td>{date(r.t)}</td>
                  <td>{number(r.n)}</td>
                  <td>{r.total}</td>
                </tr>
              );
            })}
          </Grid>
        )}
        {rows.length > pageSize && (
          <div className="paging">
            <button onClick={() => move(page - 1)} disabled={!page}>
              <ChevronLeft />
              Previous
            </button>
            {start + 1}–{Math.min(start + pageSize, rows.length)} of {number(rows.length)}
            <button onClick={() => move(page + 1)} disabled={start + pageSize >= rows.length}>
              Next
              <ChevronRight />
            </button>
          </div>
        )}
      </div>
    </section>
  );
}
