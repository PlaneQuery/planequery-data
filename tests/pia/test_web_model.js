const test = require('node:test');
const assert = require('node:assert/strict');
const { makePreview } = require('../../scripts/pia/web/preview.js');
const {
  compareGroups,
  makeStudy,
  summarizeMappings,
  normalize,
  ownerOn,
  ownerFocus,
  searchGroup,
} = require('../../scripts/pia/web/model.js');

const windowDates = { first: '2025-12-31', last: '2026-01-01' };
const hour = 3_600_000;
const midnight = Date.UTC(2026, 0, 1);
const flight = (h, from, to) => [midnight + h * hour, midnight + (h + 1) * hour, from, to];
const match = { real: 'ABC123', compatible: true, serials: 1 };

test('consecutive flights form runs and handoffs across both PIAs and the real address', () => {
  const { groups } = makeStudy({
    ...windowDates,
    pias: [
      { ...match, id: '00000B' },
      { ...match, id: '00000A' },
    ],
    flights: {
      ABC123: [flight(-4, 'KAAA', 'KBBB'), flight(7, 'KEEE', 'KAAA')],
      '00000A': [flight(-2, 'KBBB', 'KCCC'), flight(0, 'KCCC', 'KDDD')],
      '00000B': [flight(3, 'KDDD', 'KEEE')],
    },
  });
  assert.equal(groups.length, 1);
  const [group] = groups;
  assert.equal(group.total, 5);
  assert.deepEqual(
    group.runs.map((r) => r.flights.length),
    [1, 2, 1, 1],
  );
  assert.deepEqual(
    group.events.map((e) => [e.arrival.id, e.departure.id, e.gap]),
    [
      ['ABC123', '00000A', hour],
      ['00000A', '00000B', 2 * hour],
      ['00000B', 'ABC123', 3 * hour],
    ],
  );
});

test('UTC year filters use departure date and retain report-only unresolved PIAs', () => {
  const data = {
    ...windowDates,
    pias: [
      {
        ...match,
        id: '00000A',
        reports: [
          [0, 8],
          [1, 5],
        ],
      },
      { id: '00000B', real: null, reports: [[1, 2]] },
    ],
    flights: { ABC123: [], '00000A': [flight(-1), flight(0)], '00000B': [] },
  };
  const before = makeStudy(data, 2025);
  assert.equal(before.groups.length, 1);
  assert.equal(before.aliases[0].count, 8);
  assert.equal(before.aliases[0].flights.length, 1);
  const after = makeStudy(data, 2026);
  const [matched, unresolved] = after.aliases;
  assert.equal(matched.days, 1);
  assert.equal(matched.count, 5);
  assert.deepEqual(
    matched.flights.map((f) => f.takeoff),
    [midnight],
  );
  assert.equal(unresolved.count, 2);
  const group = after.groups.find((g) => g.id === '00000B');
  assert.equal(group.real, null);
  assert.equal(group.total, 0);
  assert.deepEqual(group.events, []);
});

test('overlapping address lookups retain separate histories without inferred handoffs', () => {
  const {
    groups: [group],
  } = makeStudy({
    ...windowDates,
    pias: [{ ...match, id: '00000A', compatible: false }],
    flights: { ABC123: [flight(0)], '00000A': [flight(0.5)] },
  });
  assert.equal(group.conflict, true);
  assert.deepEqual(
    group.lanes.map((lane) => lane.id),
    ['ABC123', '00000A'],
  );
  assert.equal(group.total, 2);
  assert.deepEqual(group.runs, []);
  assert.deepEqual(group.events, []);
});

test('owner searches respect the selected year, blank registry updates and exact report dates', () => {
  const data = {
    ...windowDates,
    pias: [
      {
        ...match,
        id: '00000A',
        reports: [
          [0, 1],
          [1, 1],
        ],
      },
    ],
    flights: { ABC123: [flight(-4), flight(2)], '00000A': [] },
    registry: {
      ABC123: [
        { observed: '2025-10-10', status: 'Valid Registration', name: 'Café-Aero LLC', registration: 'N123' },
        { observed: '2026-01-01', status: 'Valid Registration', name: null, registration: 'N123' },
      ],
    },
    reported: {
      ABC123: [
        { source: 'Flight', name: 'West, Inc.', dates: ['2025-12-31'] },
        { source: 'ADS-B', name: 'East Air', dates: ['2026-01-01'] },
      ],
    },
  };
  const [before] = makeStudy(data, 2025).groups;
  const [after] = makeStudy(data, 2026).groups;
  for (const q of ['cafe aero', 'West inc']) {
    assert.ok(searchGroup(before, normalize(q)));
    assert.ok(!searchGroup(after, normalize(q)));
  }
  assert.ok(!searchGroup(before, normalize('East')));
  assert.ok(searchGroup(after, normalize('east')));
  assert.ok(searchGroup(after, normalize('N-123')));
  assert.ok(searchGroup(after, normalize('00000a')));
  assert.equal(ownerOn(before, midnight - 1).name, 'Café-Aero LLC');
  assert.equal(ownerOn(after, midnight).name, null);
  assert.equal(ownerOn(after, midnight - 1), undefined);
});

test('certificate dates and pending observations leave gaps without assigning a name', () => {
  const [group] = makeStudy({
    first: '2025-12-28',
    last: '2026-01-05',
    pias: [{ ...match, id: '00000A' }],
    flights: { ABC123: [], '00000A': [flight(0)] },
    registry: {
      ABC123: [
        { observed: '2025-12-28', status: 'Valid Registration', name: 'Old' },
        {
          observed: '2026-01-01',
          issued: '2025-12-30',
          expires: '2026-01-02',
          status: 'Valid Registration',
          name: 'New',
        },
        { observed: '2026-01-04', status: 'Registration pending', name: 'Pending' },
      ],
    },
  }).groups;
  assert.deepEqual(
    group.owners.records.map((r) => [r.first, r.last, r.name]),
    [
      ['2025-12-28', '2025-12-29', 'Old'],
      ['2026-01-01', '2026-01-02', 'New'],
      ['2026-01-04', '2026-01-05', null],
    ],
  );
  assert.equal(ownerOn(group, midnight - 1), undefined);
  assert.equal(ownerOn(group, Date.parse('2026-01-03')), undefined);
  assert.ok(!searchGroup(group, normalize('Pending')));
});

test('search focuses a handoff, an earlier flight or a registry-only day under the matching name', () => {
  const row = (observed, name) => ({ observed, status: 'Valid Registration', name });
  const [g] = makeStudy({
    first: '2025-12-28',
    last: '2026-01-05',
    pias: [{ ...match, id: '00000A' }],
    flights: { ABC123: [flight(-8), flight(-2)], '00000A': [flight(1)] },
    registry: { ABC123: [row('2025-12-28', 'One'), row('2025-12-30', 'Two'), row('2026-01-01', 'Three')] },
    reported: { ABC123: [{ source: 'Flight', name: 'Operator', dates: ['2025-12-31'] }] },
  }).groups;
  assert.deepEqual(ownerFocus(g, 'ONE'), { day: Date.parse('2025-12-28'), flight: null, step: 0 });
  assert.equal(ownerFocus(g, 'TWO').flight, g.flights[0]);
  assert.equal(ownerFocus(g, 'OPERATOR').flight, g.flights[0]);
  assert.deepEqual(ownerFocus(g, 'THREE'), { day: null, flight: null, step: 0 });
  assert.equal(ownerFocus(g, 'MISSING'), null);
});

test('dated links are searchable only in their window and never assign the suggested owner', () => {
  const data = {
    ...windowDates,
    pias: [
      {
        id: '00000A',
        real: null,
        reports: [
          [0, 1],
          [1, 1],
        ],
        registrationDays: [{ day: '2025-12-31', real: 'ABC123' }],
        span: { first: '2026-01-01', last: '2026-01-01', real: 'DEF456' },
      },
    ],
    flights: { '00000A': [] },
    registry: { ABC123: [{ observed: '2025-12-31', status: 'Valid Registration', name: 'Other' }] },
  };
  const [before] = makeStudy(data, 2025).groups;
  const [after] = makeStudy(data, 2026).groups;
  assert.ok(searchGroup(before, 'ABC123') && !searchGroup(after, 'ABC123'));
  assert.ok(searchGroup(after, 'DEF456') && !searchGroup(before, 'DEF456'));
  assert.ok(!searchGroup(before, normalize('Other')));
  assert.equal(before.real, null);
});

test('About counts each predicted PIA once by method across the full study', () => {
  const data = require('../../scripts/pia/web/snapshot/study.json');
  assert.deepEqual(summarizeMappings(data), {
    observed: 754,
    matched: 379,
    real: 268,
    unresolved: 375,
    piaFlights: 37616,
    registrations: 218,
    histories: 105,
    sequences: 33,
    other: 23,
  });
});

test('static explorer starts with complete histories, map endpoints and full-study counts', () => {
  const data = require('../../scripts/pia/web/snapshot/study.json');
  const preview = makePreview(data);
  const full = makeStudy(data).groups.sort(compareGroups);
  const opening = makeStudy(preview.data).groups.sort(compareGroups);
  assert.deepEqual(preview.counts, { observed: 754, matched: 379, groups: 643 });
  assert.equal(preview.selection, 'A87DAB');
  assert.equal(opening[2].id, preview.selection);
  const start = full.findIndex((g) => g.id === preview.selection) - 2;
  assert.deepEqual(opening, full.slice(start, start + 10));
  for (const group of opening) {
    for (const { from, to } of group.flights) {
      assert.deepEqual(preview.data.airports[from], data.airports[from]);
      assert.deepEqual(preview.data.airports[to], data.airports[to]);
    }
  }
  assert.ok(JSON.stringify(preview).length < JSON.stringify(data).length / 20);
});

test('a new snapshot without the example aircraft can open on an unresolved PIA', () => {
  const preview = makePreview({
    ...windowDates,
    pias: [{ id: '000001', reports: [[1, 2]] }],
    flights: { '000001': [] },
  });
  assert.equal(preview.selection, '000001');
  assert.deepEqual(preview.counts, { observed: 1, matched: 0, groups: 1 });
  assert.equal(makeStudy(preview.data).groups[0].pias[0].count, 2);
});

test('server snapshot reconciles with the combined and annual study exports', () => {
  const data = require('../../scripts/pia/web/snapshot/study.json');
  for (const [year, observed, matched, ordinary, departures, reports] of [
    [0, 754, 379, 268, 37616, 23187650],
    [2025, 417, 228, 170, 14911, 8759381],
    [2026, 562, 280, 225, 22705, 14428269],
  ]) {
    const { groups, aliases } = makeStudy(data, year);
    assert.equal(aliases.length, observed);
    assert.equal(aliases.filter((l) => l.pia.real).length, matched);
    assert.equal(groups.filter((g) => g.real).length, ordinary);
    assert.equal(
      aliases.reduce((n, l) => n + l.flights.length, 0),
      departures,
    );
    assert.equal(
      aliases.reduce((n, l) => n + l.count, 0),
      reports,
    );
    if (!year) {
      assert.equal(groups.filter((g) => g.conflict).length, 3);
      assert.equal(
        groups.reduce((n, g) => n + g.events.length, 0),
        1631,
      );
      assert.equal(groups.filter((g) => g.owners.names.size).length, 266);
    }
  }
});

test('associations follow certificates, preserve blank FAA names and do not imply a flight', () => {
  const listing = (issued, name) => ({
    registration: 'N1',
    observed: issued,
    issued,
    name,
    status: 'Valid Registration',
  });
  const source = { label: 'Directory', url: 'https://example.org', asOf: '2026-01-01' };
  const link = (issued, name, role) => ({ issued, name, role, sources: [source] });
  const data = {
    ...windowDates,
    pias: [
      {
        ...match,
        id: '00000A',
        reports: [
          [0, 1],
          [1, 1],
        ],
      },
      { id: '00000B', real: null, reports: [[1, 1]] },
    ],
    flights: { ABC123: [flight(-2), flight(2)], '00000A': [], '00000B': [] },
    registry: { ABC123: [listing('2025-12-31', 'Trustee'), listing('2026-01-01', null)] },
    associations: {
      ABC123: [
        link('2025-12-31', 'Previous Group', 'organization'),
        link('2025-12-31', 'Wrong Date', 'charter'),
        link('2026-01-01', 'New Person', 'person'),
        link('2026-01-01', 'Air Company', 'charter'),
      ],
      '00000B': [link('2026-01-01', 'Unresolved', 'person')],
    },
  };
  const [before] = makeStudy(data, 2025).groups;
  const [after, unresolved] = makeStudy(data, 2026).groups;
  assert.ok(searchGroup(before, 'PREVIOUSGROUP') && !searchGroup(after, 'PREVIOUSGROUP'));
  assert.ok(!searchGroup(before, 'NEWPERSON') && searchGroup(after, 'NEWPERSON'));
  assert.ok(!after.owners.names.size);
  assert.equal(ownerOn(after, midnight).name, null);
  assert.deepEqual(after.owners.associations[0].registrants, []);
  assert.deepEqual(ownerFocus(after, 'NEWPERSON'), { step: 0, flight: null, day: midnight });
  assert.equal(unresolved.owners.associations.length, 0);
  assert.ok(!searchGroup(before, 'WRONGDATE') && !searchGroup(after, 'WRONGDATE'));
  assert.ok(searchGroup(after, 'AIRCOMPANY'));
});

test('reviewed personal and corporate searches preserve original names and sources', () => {
  const data = require('../../scripts/pia/web/snapshot/study.json');
  const { groups } = makeStudy(data);
  const search = (q) => groups.filter((g) => searchGroup(g, normalize(q)));
  assert.deepEqual(
    search('ELON-musk')
      .map((g) => g.id)
      .sort(),
    ['A835AF', 'AA4C66', 'ABD9B5'],
  );
  assert.deepEqual(
    search('Jeff Bezos')
      .map((g) => g.id)
      .sort(),
    ['A029E0', 'A18D57', 'AA314F'],
  );
  const [g] = search('Falcon Landing LLC');
  assert.equal(g.id, 'A835AF');
  assert.ok(search('SpaceX').includes(g));
  const person = g.owners.associations.find((r) => r.name === 'Elon Musk');
  assert.ok(person.sources.some((s) => s.url.endsWith('range=H4:I4')));
  assert.deepEqual(person.registrants, ['FALCON LANDING LLC']);
  assert.deepEqual(
    search('Executive Jet Management')
      .map((g) => g.id)
      .sort(),
    ['A029E0', 'AA314F'],
  );
  for (const group of groups) {
    for (const link of group.owners.associations) {
      assert.ok(link.sources.length && link.sources.every((s) => s.label && s.url.startsWith('https://')));
    }
    assert.equal(group.owners.associations.length, data.associations[group.id]?.length || 0);
  }
  assert.ok(!makeStudy(data, 2025).groups.some((g) => searchGroup(g, 'SUNSETAVIATION')));
});
