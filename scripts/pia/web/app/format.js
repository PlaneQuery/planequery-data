const fmt = new Intl.DateTimeFormat('en-US', {
  month: 'short',
  day: 'numeric',
  year: 'numeric',
  timeZone: 'UTC',
});
export const date = (t) => fmt.format(typeof t === 'string' ? Date.parse(t) : t);
export const stamp = (t) => date(t) + ' · ' + new Date(t).toISOString().slice(11, 16);
export const number = (n) => n.toLocaleString('en-US');
export const units = (n, unit) => number(n) + ' ' + unit + (n === 1 ? '' : 's');
export const reason = (p) => p.reason.replaceAll('_', ' ');
export const month = (t) => new Date(t).getUTCMonth() + 12 * new Date(t).getUTCFullYear();
export const airport = (code) => code || '—';
export const kind = (group, id) => (id === group.real ? 'real' : 'pia');
export function duration(ms) {
  const m = Math.floor(ms / 60000);
  if (m >= 1440) return Math.floor(m / 1440) + 'd ' + (Math.floor(m / 60) % 24) + 'h';
  if (m >= 60) return Math.floor(m / 60) + 'h ' + (m % 60) + 'm';
  return m ? m + 'm' : '<1m';
}
