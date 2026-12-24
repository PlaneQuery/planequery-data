const { compareGroups, makeStudy, summarizeMappings } = require('./model');

// The sidebar scrolls to two rows above the selected aircraft. Include that
// first screen of complete aircraft histories, not the entire study, in HTML.
function makePreview(data) {
  const groups = makeStudy(data).groups.sort(compareGroups);
  const selected = Math.max(
    0,
    groups.findIndex((g) => g.id === 'A87DAB'),
  );
  const start = Math.max(0, selected - 2);
  const rows = groups.slice(start, start + 10);
  const ids = new Set(rows.map((g) => g.id));
  const lanes = rows.flatMap((g) => g.lanes.map((l) => l.id));
  const airports = new Set(rows.flatMap((g) => g.flights.flatMap((f) => [f.from, f.to])));
  const pick = (records, keys) =>
    Object.fromEntries([...keys].filter((k) => records?.[k]).map((k) => [k, records[k]]));
  const { observed, matched } = summarizeMappings(data);
  return {
    selection: groups[selected]?.id ?? '',
    counts: { observed, matched, groups: groups.length },
    data: {
      first: data.first,
      last: data.last,
      pias: data.pias.filter((p) => ids.has(p.real || p.id)),
      flights: pick(data.flights, lanes),
      airports: pick(data.airports, airports),
      registry: pick(data.registry, ids),
      reported: pick(data.reported, ids),
      associations: pick(data.associations, ids),
    },
  };
}

module.exports = { makePreview };
