import { createContext, useContext, useMemo, useRef } from 'react';
import { Clock3, X } from 'lucide-react';
import { createTimeFormat } from './timeFormat.mjs';
import { useHydratedState } from './useHydratedState';

const TimeContext = createContext(null);
export const useTime = () => useContext(TimeContext);

function readPreference(name, choices) {
  try {
    const value = localStorage.getItem('pia.time.' + name);
    if (choices.includes(value)) return value;
  } catch {}
  return choices[0];
}

const defaultFormat = createTimeFormat({ zone: 'utc', clock: '24' }, { locale: 'en-US', timeZone: 'UTC' });

export function TimeProvider({ children }) {
  const dialog = useRef(null);
  const [settings, setSettings] = useHydratedState(null, () => ({
    zone: readPreference('zone', ['local', 'utc']),
    clock: readPreference('clock', ['auto', '12', '24']),
  }));
  const format = useMemo(
    () => ({
      ...(settings ? createTimeFormat(settings) : defaultFormat),
      openSettings: () => dialog.current.showModal(),
    }),
    [settings],
  );

  function choose(name, value) {
    setSettings((s) => ({ ...s, [name]: value }));
    try {
      localStorage.setItem('pia.time.' + name, value);
    } catch {
      // In private sessions the in-memory preference still works.
    }
  }

  const selected = { zone: settings?.zone ?? 'utc', clock: format.hour12 ? '12' : '24' };
  function option(name, value, label) {
    return (
      <label>
        <input
          type="radio"
          name={name}
          value={value}
          checked={selected[name] === value}
          onChange={() => choose(name, value)}
        />
        {label}
      </label>
    );
  }
  return (
    <TimeContext.Provider value={format}>
      {children}
      <dialog id="time-settings" ref={dialog} aria-labelledby="time-title">
        <form method="dialog">
          <button className="icon-btn" aria-label="Close">
            <X />
          </button>
        </form>
        <h2 id="time-title">Time settings</h2>
        <fieldset>
          <legend>Time zone</legend>
          {option('zone', 'local', 'Local')}
          {option('zone', 'utc', 'UTC')}
        </fieldset>
        <p>Local time uses {format.localZone.replaceAll('_', ' ')}.</p>
        <fieldset>
          <legend>Clock format</legend>
          {option('clock', '12', '12-hour')}
          {option('clock', '24', '24-hour')}
        </fieldset>
        <p>
          Flight times and departure days follow these settings. Study dates, ownership records and CSV
          exports stay in UTC.
        </p>
        <button className="primary" onClick={() => dialog.current.close()}>
          Done
        </button>
      </dialog>
    </TimeContext.Provider>
  );
}

export function TimeButton({ compact = false }) {
  const { zoneLabel, hour12, openSettings } = useTime();
  const label = zoneLabel + ' · ' + (hour12 ? '12h' : '24h');
  return (
    <button
      className="time-button"
      aria-label={compact ? 'Flight time settings' : 'Time settings'}
      title={'Time settings · ' + label}
      aria-haspopup="dialog"
      onClick={openSettings}
    >
      <Clock3 />
      <span>{compact ? zoneLabel : label}</span>
    </button>
  );
}
