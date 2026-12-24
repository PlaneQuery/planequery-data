import { isoDay, roles } from '../model';

function results(groups, year) {
  const rows = [
    [
      'pia_icao',
      'predicted_icao',
      'status',
      'reason',
      'timeline_compatible',
      'registered_serials',
      'evidence',
      'first_seen',
      'last_seen',
      'seen_days',
      'flagged_reports',
      'flight_count',
      ...(!year ? ['flights_2025', 'flights_2026', 'flagged_in_2025', 'flagged_in_2026'] : []),
      'first_flagged',
      'last_flagged',
      'flagged_days',
    ],
  ];
  const split = Date.UTC(2026, 0);
  for (const g of groups)
    for (const l of g.pias) {
      const source = !l.count ? 'flights_only' : l.flights.length ? 'reports_and_flights' : 'reports_only';
      const first = l.reports[0]?.[0],
        last = l.reports.at(-1)?.[0];
      const before = l.flights.filter((f) => f.takeoff < split).length;
      rows.push([
        l.id,
        g.real,
        g.real ? 'matched' : 'unresolved',
        l.pia.reason,
        l.pia.compatible,
        l.pia.serials,
        source,
        isoDay(l.first),
        isoDay(l.last),
        l.days,
        l.count,
        l.flights.length,
        ...(!year ? [before, l.flights.length - before, first < split, last >= split] : []),
        first && isoDay(first),
        last && isoDay(last),
        l.reports.length,
      ]);
    }
  return rows;
}

export function download(type, groups, current, study, year) {
  const iso = (t) => new Date(t).toISOString();
  let rows;
  if (type === 'addresses') rows = results(groups, year);
  else if (type === 'handoffs') {
    rows = [
      [
        'predicted_real_icao',
        'from_icao',
        'to_icao',
        'arrival_utc',
        'departure_utc',
        'arrival_airport',
        'departure_airport',
        'gap_ms',
        'registered_serials',
      ],
    ];
    for (const g of groups)
      for (const e of g.events)
        rows.push([
          g.id,
          e.arrival.id,
          e.departure.id,
          iso(e.arrival.landing),
          iso(e.departure.takeoff),
          e.arrival.to,
          e.departure.from,
          e.gap,
          g.pias[0].pia.serials,
        ]);
  } else if (type === 'associations') {
    rows = [
      [
        'real_icao',
        'registration',
        'certificate_issued',
        'faa_names_in_period',
        'associated_name',
        'relationship',
        'source',
        'source_url',
        'checked_on',
        'list_date',
      ],
    ];
    for (const g of groups)
      for (const link of g.owners.associations)
        for (const source of link.sources)
          rows.push([
            g.real,
            link.registration,
            link.issued,
            link.registrants.join(' | '),
            link.name,
            roles[link.role],
            source.label,
            source.url,
            link.role === 'charter' ? '' : source.asOf,
            link.role === 'charter' ? source.asOf : '',
          ]);
  } else if (type === 'owners') {
    rows = [
      [
        'real_icao',
        'source',
        'registration',
        'name',
        'first_in_period',
        'last_in_period',
        'status',
        'observed_days',
      ],
    ];
    for (const g of groups)
      for (const r of [...g.owners.records, ...g.owners.reports]) {
        rows.push([g.real, r.source, r.registration, r.name, r.first, r.last, r.status, r.dates?.join(' ')]);
      }
  } else {
    const allFlights = type === 'all-flights';
    const columns = allFlights ? ['reported_icao', 'predicted_real_icao'] : ['icao'];
    rows = [
      [...columns, 'type', 'takeoff_utc', 'landing_utc', 'origin', 'destination', 'timeline_compatible'],
    ];
    for (const g of allFlights ? groups : [current]) {
      for (const lane of g.lanes) {
        const addresses = allFlights ? [lane.id, g.real] : [lane.id];
        for (const f of lane.flights)
          rows.push([
            ...addresses,
            lane.pia ? 'pia' : 'real',
            iso(f.takeoff),
            iso(f.landing),
            f.from,
            f.to,
            lane.pia?.compatible,
          ]);
      }
    }
  }
  const quote = (value) =>
    '"' +
    String(value ?? '')
      .replace(/^([=+@-])/, "'$1")
      .replaceAll('"', '""') +
    '"';
  const blob = new Blob([rows.map((r) => r.map(quote).join(',')).join('\r\n')], { type: 'text/csv' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download =
    ['pia', type, type === 'flights' ? current.id : '', isoDay(study.start), isoDay(study.end - 1)]
      .filter(Boolean)
      .join('-') + '.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
