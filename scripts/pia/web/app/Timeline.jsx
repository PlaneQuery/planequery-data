import { useLayoutEffect, useRef, useState } from 'react';
import { Minus, Plus, Scan } from 'lucide-react';
import { DAY, utcDay } from '../model';
import { airport, date, duration, kind, month, units } from './format';
import { useTime } from './TimePreferences';

const color = (g, id) => (id === g.real ? '#659bff' : '#3bd5ba');
const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

export default function Timeline({
  group: g,
  study,
  step,
  flight,
  onStep,
  onLane,
  onFlight,
  onReport,
  query,
}) {
  const { stamp, flightDate, zoneLabel } = useTime();
  const plot = useRef(null);
  const [zoom, setZoom] = useState(1);
  const [size, setSize] = useState(480);
  const [plotHeight, setPlotHeight] = useState(0);
  const left = size < 450 ? 82 : 100;
  const width = Math.max(175, size - left) * zoom;
  const h = Math.max(44, Math.min(88, 220 / g.lanes.length));
  const height = 42 + h * g.lanes.length;
  const x = (t) => 14 + ((t - study.start) / (study.end - study.start)) * (width - 31);
  const y = (id) => 32 + (g.lanes.findIndex((l) => l.id === id) + 0.5) * h;
  const count = month(study.end - 1) - month(study.start) + 1;
  const stride = [1, 2, 3, 6, 12].find((n) => (n * (width - 31)) / count >= 78) || 12;
  const ticks = Array.from({ length: count }, (_, i) => {
    const d = new Date(Date.UTC(new Date(study.start).getUTCFullYear(), i));
    return { pos: x(d), label: months[i % 12] + (i % 12 ? '' : ' ' + d.getUTCFullYear()) };
  });
  const events = g.events.map(({ arrival: a, departure: b, gap }, i) => {
    const x1 = x(a.landing),
      x2 = x(b.takeoff),
      y1 = y(a.id),
      y2 = y(b.id);
    const mid = (x1 + x2) / 2,
      center = (y1 + y2) / 2;
    const cy = center + (Math.round(Math.abs(y2 - y1) / h) % 2 ? 0 : (Math.sign(y2 - y1) * h) / 2);
    return { a, b, gap, i, x1, x2, y1, y2, mid, center, cy };
  });
  const active = flight ? null : events[step];
  const focusX = flight ? x(flight.takeoff) : active?.mid;
  const focusY = flight ? y(flight.id) : active?.cy;

  useLayoutEffect(() => {
    const observer = new ResizeObserver(() => {
      if (!plot.current?.clientWidth) return;
      setSize(plot.current.clientWidth);
      setPlotHeight(plot.current.clientHeight);
    });
    observer.observe(plot.current);
    return () => observer.disconnect();
  }, []);
  useLayoutEffect(() => {
    const el = plot.current;
    const w = el.clientWidth - left;
    if (focusX != null && (focusX - el.scrollLeft < 14 || focusX - el.scrollLeft > w - 18))
      el.scrollLeft = focusX - w / 2;
    if (focusY != null && (focusY - el.scrollTop < 54 || focusY - el.scrollTop > el.clientHeight - 24))
      el.scrollTop = focusY - el.clientHeight / 2;
  }, [focusX, focusY, left, plotHeight]);

  return (
    <section className="time-pane" aria-label="ICAO timeline">
      <div className="chart-heading">
        <h2>ICAO timeline</h2>
        <div className="zoom">
          <button aria-label="Zoom timeline out" disabled={zoom === 1} onClick={() => setZoom(zoom / 2)}>
            <Minus />
          </button>
          <button aria-label="Zoom timeline in" disabled={zoom === 16} onClick={() => setZoom(zoom * 2)}>
            <Plus />
          </button>
          <button aria-label="Fit timeline" onClick={() => setZoom(1)}>
            <Scan />
          </button>
        </div>
      </div>
      <div id="legend">
        {g.real && (
          <span>
            <i className="real" />
            Real ICAO
          </span>
        )}
        <span>
          <i className="pia" />
          PIA
        </span>
        {!!events.length && (
          <span>
            <i className="dash" />
            Inferred handoff
          </span>
        )}
        {!g.total && <span>Report days</span>}
      </div>
      <div id="plot" ref={plot}>
        <div className="plot-inner" style={{ width: left + width }}>
          <div className="lane-labels" style={{ width: left }}>
            {g.lanes.map((l) => (
              <button
                key={l.id}
                style={{ height: h }}
                disabled={!l.days}
                className={kind(g, l.id) + (query === l.id || flight?.id === l.id ? ' found' : '')}
                onClick={() => onLane(l)}
                title={
                  l.id +
                  ' · ' +
                  units(l.flights.length, 'flight') +
                  (l.pia ? ' · ' + units(l.count, 'report') : '')
                }
              >
                <i />
                {l.id}
              </button>
            ))}
          </div>
          <div className="plot-body">
            <svg className="axis" width={width} height="30">
              {ticks.map(
                ({ pos, label }, i) =>
                  i % stride === 0 && (
                    <text key={i} x={pos} y="17" textAnchor={i ? 'middle' : 'start'}>
                      {label}
                    </text>
                  ),
              )}
            </svg>
            <svg className="graphic" width={width} height={height} aria-label="Flight activity by address">
              <defs>
                <linearGradient id="real" x2="0" y2="1">
                  <stop stopColor="#719fff" />
                  <stop offset="1" stopColor="#4884fb" />
                </linearGradient>
                <linearGradient id="pia" x2="0" y2="1">
                  <stop stopColor="#4ce0c5" />
                  <stop offset="1" stopColor="#20bfa5" />
                </linearGradient>
              </defs>
              {ticks.map(({ pos }, i) => (
                <line
                  key={i}
                  x1={pos}
                  x2={pos}
                  y1="32"
                  y2={height - 12}
                  stroke={i % 12 ? '#23364e' : '#3a516c'}
                />
              ))}
              {g.lanes.map((l) => {
                const departed = new Set(l.flights.map((f) => utcDay(f.takeoff)));
                const pos = y(l.id);
                return (
                  <g key={l.id} fill={color(g, l.id)}>
                    <path d={'M14 ' + pos + 'H' + (width - 18)} stroke="#34475e" strokeDasharray="3 5" />
                    {l.reports.map(
                      ([day, n]) =>
                        !departed.has(day) && (
                          <circle
                            key={day}
                            className="point"
                            cx={x(day + DAY / 2)}
                            cy={l.flights.length ? pos + 14 : pos}
                            r={l.flights.length ? 2.6 : 5}
                            onClick={() => onReport(l, day)}
                          >
                            <title>
                              {date(day)} UTC · {units(n, 'flagged report')}
                            </title>
                          </circle>
                        ),
                    )}
                    {!events.length &&
                      l.flights.map((f) => (
                        <rect
                          key={f.takeoff}
                          x={x(f.takeoff) - 1}
                          className="point"
                          y={pos - 10}
                          width={Math.max(3, x(f.landing) - x(f.takeoff))}
                          height="20"
                          rx="1.5"
                          onClick={() => onFlight(f)}
                        >
                          <title>
                            {stamp(f.takeoff)} {zoneLabel} · {airport(f.from)} → {airport(f.to)}
                          </title>
                        </rect>
                      ))}
                  </g>
                );
              })}
              {!!events.length &&
                g.runs.map((r, i) => {
                  const id = r.first.id,
                    pos = y(id),
                    a = x(r.first.takeoff);
                  return (
                    <g
                      className="run"
                      key={i}
                      onClick={(event) => {
                        if (!flight) return onStep(Math.max(0, i - 1));
                        const at =
                          event.clientX - event.currentTarget.ownerSVGElement.getBoundingClientRect().left;
                        const distance = (f) => Math.abs(x(f.takeoff) - at);
                        onFlight(r.flights.reduce((best, f) => (distance(f) < distance(best) ? f : best)));
                      }}
                    >
                      <title>
                        {id} · {units(r.flights.length, 'flight')} · {flightDate(r.first.takeoff)} –{' '}
                        {flightDate(r.last.landing)} {zoneLabel}
                      </title>
                      <rect
                        x={a}
                        y={pos - 9}
                        width={Math.max(x(r.last.landing) - a, 4)}
                        height="18"
                        rx="4"
                        fill={'url(#' + kind(g, id) + ')'}
                      />
                      <path
                        d={r.flights.map((f) => 'M' + x(f.takeoff) + ' ' + (pos - 7) + 'v14').join('')}
                        stroke="white"
                        opacity=".42"
                        strokeWidth="1.2"
                      />
                    </g>
                  );
                })}
              {events
                .toSorted((a, b) => Number(a === active) - Number(b === active))
                .map((e) => {
                  const { a, b, i, x1, x2, y1, y2, mid, center, cy } = e;
                  const d =
                    'M' +
                    x1 +
                    ' ' +
                    y1 +
                    ' C' +
                    mid +
                    ' ' +
                    y1 +
                    ' ' +
                    mid +
                    ' ' +
                    y1 +
                    ' ' +
                    mid +
                    ' ' +
                    center +
                    ' S' +
                    mid +
                    ' ' +
                    y2 +
                    ' ' +
                    x2 +
                    ' ' +
                    y2;
                  const show =
                    e === active ||
                    (events.length <= 14 &&
                      !events.some(
                        (o) =>
                          (o.i < i || o === active) && o !== e && o.cy === cy && Math.abs(o.mid - mid) < 23,
                      ));
                  return (
                    <g
                      key={i}
                      className={
                        'connector ' + (e === active ? 'active' : events.length * 25 > width ? 'dense' : '')
                      }
                      onClick={() => onStep(i)}
                    >
                      <title>
                        {a.id} → {b.id} · {duration(e.gap)} between flights
                      </title>
                      <path d={d} stroke="transparent" strokeWidth="14" />
                      <path d={d} className="link" />
                      <circle cx={x1} cy={y1} r="4" stroke={color(g, a.id)} />
                      <circle cx={x2} cy={y2} r="4" stroke={color(g, b.id)} />
                      {show && (
                        <>
                          <circle className="counter" cx={mid} cy={cy} r={i >= 99 ? 13 : 10} />
                          <text x={mid} y={cy + 3.5} textAnchor="middle">
                            {i + 1}
                          </text>
                        </>
                      )}
                    </g>
                  );
                })}
              {flight && (
                <circle
                  cx={x(flight.takeoff)}
                  cy={y(flight.id)}
                  r="6"
                  fill={color(g, flight.id)}
                  stroke="white"
                  strokeWidth="2"
                  pointerEvents="none"
                />
              )}
            </svg>
          </div>
        </div>
      </div>
    </section>
  );
}
