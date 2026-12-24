const { before, test } = require('node:test');
const assert = require('node:assert/strict');

let createTimeFormat, departureDays;
before(async () => {
  ({ createTimeFormat, departureDays } = await import('../../scripts/pia/web/app/timeFormat.mjs'));
});

const west = { locale: 'en-US', timeZone: 'America/Los_Angeles' };
const east = { locale: 'en-GB', timeZone: 'Asia/Tokyo' };
const midnight = Date.UTC(2026, 0, 1);

test('the browser supplies both defaults when no preferences are provided', () => {
  const format = createTimeFormat();
  const defaults = new Intl.DateTimeFormat(undefined, { hour: 'numeric' }).resolvedOptions();
  assert.equal(format.localZone, defaults.timeZone);
  assert.equal(format.hour12, defaults.hour12);
  assert.equal(format.zoneLabel, 'Local');
});

test('auto uses the browser clock and rolls the local flight date across New Year', () => {
  const us = createTimeFormat({}, west);
  assert.equal(us.hour12, true);
  assert.equal(us.flightDate(midnight), 'Dec 31, 2025');
  assert.equal(us.stamp(midnight), 'Dec 31, 2025 · 4:00 PM');
  const gb = createTimeFormat({}, east);
  assert.equal(gb.hour12, false);
  assert.equal(gb.stamp(midnight - 1), 'Jan 1, 2026 · 08:59');
});

test('UTC changes the display zone independently from the clock and retains the local zone', () => {
  const auto = createTimeFormat({ zone: 'utc' }, west);
  assert.equal(auto.zoneLabel, 'UTC');
  assert.equal(auto.localZone, west.timeZone);
  assert.equal(auto.stamp(midnight), 'Jan 1, 2026 · 12:00 AM');
  const military = createTimeFormat({ zone: 'utc', clock: '24' }, west);
  assert.equal(military.hour12, false);
  assert.equal(military.time(midnight), '00:00');
  assert.equal(military.time(Date.UTC(2025, 2, 14, 17, 46)), '17:46');
  const twelve = createTimeFormat({ clock: '12' }, east);
  assert.equal(twelve.hour12, true);
  assert.equal(twelve.time(Date.UTC(2025, 2, 14, 3)), '12:00 PM');
});

test('local flight times use the offset at each instant across both DST transitions', () => {
  const { time } = createTimeFormat({ clock: '24' }, west);
  const spring = Date.UTC(2025, 2, 9, 10);
  assert.equal(time(spring - 1), '01:59');
  assert.equal(time(spring), '03:00');
  const fall = Date.UTC(2025, 10, 2, 9);
  assert.equal(time(fall - 1), '01:59');
  assert.equal(time(fall), '01:00');
});

test('history groups by departure, skips empty days and preserves the leg across time zones', () => {
  const first = { takeoff: midnight - 60000, landing: midnight + 60000 };
  const second = { takeoff: midnight + 3600000 };
  const third = { takeoff: Date.UTC(2026, 0, 10) };
  const flights = [first, second, third];
  const local = departureDays(flights, createTimeFormat({}, west).flightDate);
  assert.deepEqual(local, [
    { date: 'Dec 31, 2025', legs: [first, second] },
    { date: 'Jan 9, 2026', legs: [third] },
  ]);
  const utc = departureDays(flights, createTimeFormat({ zone: 'utc' }, west).flightDate);
  assert.deepEqual(
    utc.map((d) => d.date),
    ['Dec 31, 2025', 'Jan 1, 2026', 'Jan 10, 2026'],
  );
  assert.equal(utc[1].legs[0], local[0].legs[1]);
  assert.deepEqual(departureDays([], createTimeFormat().flightDate), []);
});
