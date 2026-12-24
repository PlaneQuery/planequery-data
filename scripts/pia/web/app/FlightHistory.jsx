import { useEffect, useEffectEvent, useMemo, useState } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight, Pause, Play } from 'lucide-react';
import { airport, units } from './format';
import { useTime } from './TimePreferences';
import { departureDays } from './timeFormat.mjs';

export function useFlightHistory(flights, flight) {
  const { flightDate } = useTime();
  const days = useMemo(() => departureDays(flights, flightDate), [flights, flightDate]);
  const date = flight && flightDate(flight.takeoff);
  const dayIndex = days.findIndex((d) => d.date === date);
  const legs = days[dayIndex]?.legs;
  return { days, dayIndex, legs, index: flights.indexOf(flight) };
}

export function HistorySelect({ label, text, value, children, onChange }) {
  return (
    <label className="history-select" title={label}>
      {text}
      <ChevronDown />
      <select aria-label={label} value={value} onChange={(e) => onChange(e.target.value)}>
        {children}
      </select>
    </label>
  );
}

export default function FlightHistory({ history, flights, flight, onFlight }) {
  const { days, dayIndex, legs, index } = history;
  const { time, zoneLabel } = useTime();
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const dayOptions = useMemo(
    () =>
      days.map((d, i) => (
        <option key={d.date} value={i}>
          {d.date} · {units(d.legs.length, 'flight')}
        </option>
      )),
    [days],
  );
  const last = flights.length - 1;
  const advance = useEffectEvent(() => {
    if (document.hidden || document.querySelector('dialog[open],.browsing')) {
      setPlaying(false);
      return;
    }
    onFlight(flights[index + 1], { playback: true });
    if (index + 1 >= last) setPlaying(false);
  });
  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => advance(), 2000 / speed);
    return () => clearTimeout(timer);
  }, [playing, speed, flight]);

  function toggle() {
    if (!playing && index === last) onFlight(flights[0], { playback: true });
    setPlaying(!playing);
  }
  const leg = legs.indexOf(flight);
  return (
    <div className="flight-history" role="group" aria-label="Flight history">
      <div className="day-navigation">
        <button
          aria-label="Previous flight day"
          title="Previous flight day (Shift + ←)"
          disabled={dayIndex === 0}
          onClick={() => onFlight(days[dayIndex - 1].legs[0])}
        >
          <ChevronLeft />
        </button>
        <HistorySelect
          label="Departure day"
          value={dayIndex}
          text={days[dayIndex].date}
          onChange={(i) => onFlight(days[i].legs[0])}
        >
          {dayOptions}
        </HistorySelect>
        <button
          aria-label="Next flight day"
          title="Next flight day (Shift + →)"
          disabled={dayIndex === days.length - 1}
          onClick={() => onFlight(days[dayIndex + 1].legs[0])}
        >
          <ChevronRight />
        </button>
      </div>
      <HistorySelect
        label="Leg of the day"
        value={leg}
        text={'Leg ' + (leg + 1) + ' / ' + legs.length}
        onChange={(i) => onFlight(legs[i])}
      >
        {legs.map((f, i) => (
          <option key={i} value={i}>
            {i + 1} · {time(f.takeoff)} {zoneLabel} · {airport(f.from)} → {airport(f.to)}
          </option>
        ))}
      </HistorySelect>
      <div className="playback">
        <button
          className="play"
          aria-label={playing ? 'Pause flights' : 'Play flights'}
          disabled={!last}
          title={playing ? 'Pause' : 'Step through flights automatically'}
          onClick={toggle}
        >
          {playing ? <Pause /> : <Play />}
        </button>
        <input
          type="range"
          aria-label="Flight number"
          aria-valuetext={'Flight ' + (index + 1) + ' of ' + flights.length}
          min="1"
          max={flights.length}
          disabled={!last}
          value={index + 1}
          onChange={(e) => {
            setPlaying(false);
            onFlight(flights[e.target.value - 1]);
          }}
        />
        <HistorySelect
          label="Playback speed"
          value={speed}
          text={speed + '×'}
          onChange={(s) => setSpeed(Number(s))}
        >
          {[0.5, 1, 2, 4].map((s) => (
            <option key={s} value={s}>
              {s}× · {2 / s} s per flight
            </option>
          ))}
        </HistorySelect>
      </div>
    </div>
  );
}
