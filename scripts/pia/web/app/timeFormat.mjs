// Format flight instants only. Report days and study windows are UTC calendar dates.
export function createTimeFormat({ zone = 'local', clock = 'auto' } = {}, { locale, timeZone } = {}) {
  const defaults = new Intl.DateTimeFormat(locale, { hour: 'numeric', timeZone }).resolvedOptions();
  const localZone = defaults.timeZone;
  const displayZone = zone === 'utc' ? 'UTC' : localZone;
  const hour12 = clock === 'auto' ? defaults.hour12 : clock === '12';
  const flightDate = new Intl.DateTimeFormat('en-US', {
    timeZone: displayZone,
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  }).format;
  const clockFormat = new Intl.DateTimeFormat('en-US', {
    timeZone: displayZone,
    hour: hour12 ? 'numeric' : '2-digit',
    minute: '2-digit',
    // Use 00:00 at midnight, including in locales that default to 24:00.
    hourCycle: hour12 ? 'h12' : 'h23',
  });
  const time = (ms) => clockFormat.format(ms).replace(/\s/g, ' ');
  const stamp = (ms) => flightDate(ms) + ' · ' + time(ms);
  return { stamp, time, flightDate, zoneLabel: zone === 'utc' ? 'UTC' : 'Local', hour12, localZone };
}

// Flights are chronological within the current aircraft or isolated address.
// A flight crossing midnight belongs to its departure day only.
export function departureDays(flights, flightDate) {
  const days = [];
  for (const f of flights) {
    const date = flightDate(f.takeoff);
    if (date !== days.at(-1)?.date) days.push({ date, legs: [] });
    days.at(-1).legs.push(f);
  }
  return days;
}
