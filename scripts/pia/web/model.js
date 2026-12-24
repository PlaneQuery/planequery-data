// All intervals and year boundaries are UTC. The upper bound is exclusive.
const DAY = 86_400_000;
const isoDay = (ms) => new Date(ms).toISOString().slice(0, 10);
const utcDay = (ms) => Math.floor(ms / DAY) * DAY;

// Search full names, fragments, tail numbers and ICAOs without depending on punctuation.
const normalize = (s) =>
  (s || '')
    .normalize('NFKD')
    .toUpperCase()
    .replace(/[^A-Z0-9]/g, '');

const roles = {
  person: 'Associated person',
  organization: 'Associated organization',
  operator: 'Reported operator',
  charter: 'Authorized charter operator',
};

// A source identifies an aircraft on a particular certificate, never a flight.
// Only a dated Part 135 list is restricted to its actual observation day.
function associationsFor(links, records) {
  const result = [];
  for (const link of links) {
    const listings = records.filter(
      (r) => link.issued && r.issued === link.issued && r.status === 'Valid Registration',
    );
    if (!listings.length) continue;
    const sources = link.sources.filter(
      (s) => link.role !== 'charter' || listings.some((r) => r.first <= s.asOf && s.asOf <= r.last),
    );
    if (!sources.length) continue;
    const registrants = [...new Set(listings.map((r) => r.name).filter(Boolean))];
    result.push({ ...link, sources, registration: listings[0].registration, registrants });
  }
  const priority = Object.keys(roles);
  return result.sort(
    (a, b) => b.issued.localeCompare(a.issued) || priority.indexOf(a.role) - priority.indexOf(b.role),
  );
}

function associationMatch(g, query) {
  return query && g.owners.associations.find((r) => normalize(r.name).includes(query));
}

function ownerPeriods(data, id, start, end) {
  const registry = data.registry?.[id] || [];
  const records = [];
  for (const [i, r] of registry.entries()) {
    // A new observation, including a blank or pending entry, ends the previous name.
    // Do not extend a record backwards to the certificate issue date.
    const next = registry[i + 1];
    let until = next ? Date.parse(next.observed) : end;
    if (next?.issued && next.issued > r.observed) until = Math.min(until, Date.parse(next.issued));
    if (r.expires) until = Math.min(until, Date.parse(r.expires) + DAY);
    const first = Math.max(start, Date.parse(r.observed), r.issued ? Date.parse(r.issued) : 0);
    const last = Math.min(end, until) - DAY;
    if (last >= first)
      records.push({
        ...r,
        name: r.status === 'Valid Registration' ? r.name : null,
        first: isoDay(first),
        last: isoDay(last),
        source: 'FAA',
      });
  }
  const reports = [];
  for (const r of data.reported?.[id] || []) {
    const dates = r.dates.filter((d) => Date.parse(d) >= start && Date.parse(d) < end);
    if (dates.length) reports.push({ ...r, dates, first: dates[0], last: dates.at(-1), days: dates.length });
  }
  const names = new Set([...records, ...reports].map((r) => normalize(r.name)).filter(Boolean));
  const associations = associationsFor((id && data.associations?.[id]) || [], records);
  return { records, reports, names, associations };
}

function ownerOn(group, ms) {
  const day = isoDay(ms);
  return group.owners.records.find((r) => r.first <= day && day <= r.last);
}

// Only a flight under the ordinary address can have supplied a reported label.
function flightForOwner(g, record) {
  return g.lanes[0].flights.find((f) => {
    const day = isoDay(f.takeoff);
    return record.dates ? record.dates.includes(day) : record.first <= day && day <= record.last;
  });
}

function ownerFocus(g, query) {
  const matches = (r) => normalize(r?.name).includes(query);
  const step = g.events.findIndex((e) => matches(ownerOn(g, e.departure.takeoff)));
  if (step >= 0) return { step, flight: null, day: null };
  // A former registrant may predate the first handoff. In the absence of any
  // corresponding flight, point at the dated record without selecting a route.
  const records = [...g.owners.records, ...g.owners.reports].filter(matches);
  for (const record of records) {
    const flight = flightForOwner(g, record);
    if (flight) return { step: 0, flight, day: null };
  }
  if (records.length) return { step: 0, flight: null, day: Date.parse(records[0].first) };

  // An association-only search may focus its certificate, never a particular flight.
  const link = associationMatch(g, query);
  if (!link) return null;
  const certificate = g.owners.records.find(
    (r) => r.issued === link.issued && r.status === 'Valid Registration',
  );
  const day = link.role === 'charter' ? link.sources[0].asOf : certificate.first;
  return { step: 0, flight: null, day: Date.parse(day) };
}

function searchGroup(g, q) {
  if (!q) return true;
  return (
    g.lanes.some((l) => l.id.includes(q)) ||
    g.dated.some((r) => r.real.includes(q)) ||
    [...g.owners.names].some((name) => name.includes(q)) ||
    !!associationMatch(g, q) ||
    g.owners.records.some((r) => normalize(r.registration).includes(q))
  );
}

function compareGroups(a, b) {
  return Number(!!b.real) - Number(!!a.real) || a.id.localeCompare(b.id);
}

// Count each matched PIA once, by its primary reason. Dated evidence alone
// never assigns an address for the full period.
function summarizeMappings({ pias, flights }) {
  const matched = pias.filter((p) => p.real);
  const registrations = matched.filter((p) => p.reason === 'registration').length;
  const histories = matched.filter((p) => p.reason === 'history' || p.reason === 'model_history').length;
  const sequences = matched.filter((p) => p.reason === 'sequence').length;
  return {
    observed: pias.length,
    matched: matched.length,
    real: new Set(matched.map((p) => p.real)).size,
    unresolved: pias.length - matched.length,
    piaFlights: pias.reduce((n, p) => n + flights[p.id].length, 0),
    registrations,
    histories,
    sequences,
    other: matched.length - registrations - histories - sequences,
  };
}

function makeStudy(data, year) {
  const first = Date.parse(data.first);
  const start = year ? Math.max(first, Date.UTC(year, 0)) : first;
  const end = Math.min(Date.parse(data.last) + DAY, year ? Date.UTC(year + 1, 0) : Infinity);
  const within = (ms) => start <= ms && ms < end;

  function makeLane(id, pia = null) {
    const flights = data.flights[id]
      .filter((f) => within(f[0]))
      .map(([takeoff, landing, from, to]) => ({ id, takeoff, landing, from, to }));
    const reports = (pia?.reports ?? []).map(([d, n]) => [first + d * DAY, n]).filter(([ms]) => within(ms));
    const days = new Set(reports.map((r) => r[0]));
    for (const f of flights) days.add(utcDay(f.takeoff));
    return {
      id,
      pia,
      flights,
      reports,
      count: reports.reduce((n, r) => n + r[1], 0),
      days: days.size,
      first: Math.min(...days),
      last: Math.max(...days),
    };
  }

  const groups = new Map();
  const aliases = [];
  for (const pia of data.pias) {
    const lane = makeLane(pia.id, pia);
    if (!lane.days) continue;
    aliases.push(lane);
    const id = pia.real || pia.id;
    if (!groups.has(id)) groups.set(id, { id, real: pia.real, pias: [] });
    groups.get(id).pias.push(lane);
  }

  for (const g of groups.values()) {
    g.pias.sort((a, b) => a.first - b.first || a.id.localeCompare(b.id));
    g.lanes = g.real ? [makeLane(g.real), ...g.pias] : g.pias;
    g.conflict = g.pias.some((l) => l.pia.compatible === false);
    g.review = !!g.real && g.pias.some((l) => l.pia.serials !== 1);
    g.last = Math.max(...g.pias.map((l) => l.last));
    g.total = g.lanes.reduce((sum, lane) => sum + lane.flights.length, 0);
    g.owners = ownerPeriods(data, g.real, start, end);
    g.flights = g.lanes.flatMap((l) => l.flights);
    g.dated = [];
    for (const { pia } of g.pias) {
      const dated = [...(pia.handoffDays || []), ...(pia.registrationDays || [])];
      for (const r of dated) {
        if (within(Date.parse(r.day))) g.dated.push({ ...r, pia: pia.id });
      }
      if (pia.span && Date.parse(pia.span.first) < end && Date.parse(pia.span.last) >= start) {
        g.dated.push({ ...pia.span, pia: pia.id });
      }
    }
    g.runs = [];
    g.events = [];
    // An address lookup can be valid even when the flights cannot form a timeline.
    // Keep those histories (and unresolved aliases) in their own lanes.
    if (!g.real || g.conflict) continue;
    const legs = g.flights.sort((a, b) => a.takeoff - b.takeoff);
    for (const f of legs) {
      const last = g.runs.at(-1);
      if (!last || last.first.id !== f.id) {
        if (last) {
          const arrival = last.last;
          const gap = f.takeoff - arrival.landing;
          if (gap < 0) throw new Error('Overlapping flights for ' + g.id);
          g.events.push({ arrival, departure: f, gap });
        }
        g.runs.push({ first: f, last: f, flights: [f] });
      } else {
        last.flights.push(f);
        if (last.last.landing < f.landing) last.last = f;
      }
    }
  }
  return { start, end, aliases, groups: [...groups.values()], within };
}

module.exports = {
  makeStudy,
  compareGroups,
  summarizeMappings,
  isoDay,
  utcDay,
  DAY,
  normalize,
  roles,
  associationMatch,
  searchGroup,
  ownerOn,
  ownerFocus,
  flightForOwner,
};
