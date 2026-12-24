import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Maximize2, Minimize2, PanelLeftOpen } from 'lucide-react';

// Explorer mounts after the study has loaded on the client. Remember only layout
// preferences, and keep the controls usable when storage is disabled.
export function useLayoutPreference(key, fallback) {
  const name = 'pia.layout.' + key;
  const [value, setValue] = useState(() => {
    try {
      const stored = Number(localStorage.getItem(name) ?? NaN);
      if (Number.isFinite(stored)) return stored;
    } catch {}
    return fallback;
  });
  useEffect(() => {
    try {
      if (value === fallback) localStorage.removeItem(name);
      else localStorage.setItem(name, String(value));
    } catch {}
  }, [value, fallback, name]);
  return [value, setValue];
}

const clamp = (x, min, max) => Math.max(min, Math.min(x, max));

function Divider({ label, vertical, min, max, value, onChange, onReset }) {
  const drag = useRef(null);
  const coordinate = (e) => (vertical ? e.clientX : e.clientY);
  const adjust = (n) => onChange(clamp(n, min, max));
  function start(e) {
    if (!e.isPrimary || e.button !== 0) return;
    e.currentTarget.focus({ preventScroll: true });
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { id: e.pointerId, origin: coordinate(e), value };
  }
  function move(e) {
    const d = drag.current;
    if (d?.id === e.pointerId) adjust(d.value + coordinate(e) - d.origin);
  }
  function key(e) {
    const delta = e.shiftKey ? 60 : 16;
    if (e.key === (vertical ? 'ArrowLeft' : 'ArrowUp')) adjust(value - delta);
    else if (e.key === (vertical ? 'ArrowRight' : 'ArrowDown')) adjust(value + delta);
    else if (e.key === 'Home') adjust(min);
    else if (e.key === 'End') adjust(max);
    else if (e.key === 'Enter') onReset();
    else return;
    e.preventDefault();
    e.stopPropagation();
  }
  return (
    <div
      className="divider"
      role="separator"
      tabIndex={0}
      title={label + ' · Drag or use the arrow keys · Double-click to reset'}
      aria-label={label}
      aria-orientation={vertical ? 'vertical' : 'horizontal'}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={Math.round(value)}
      aria-valuetext={Math.round(value) + ' pixels'}
      onPointerDown={start}
      onPointerMove={move}
      onLostPointerCapture={() => {
        drag.current = null;
      }}
      onDoubleClick={onReset}
      onKeyDown={key}
    />
  );
}

const defaultSplit = 0.52;

export default function ResizableView({ timeline, children, aircraft, mapOnly, toggleMap, browse }) {
  const visuals = useRef(null);
  const pane = useRef(null);
  const [ratio, setRatio] = useLayoutPreference('timelineFraction', defaultSplit);
  const [height, setHeight] = useLayoutPreference('mapHeight', 0);
  const [width, setWidth] = useState(0);
  const [actualHeight, setActualHeight] = useState(0);

  useLayoutEffect(() => {
    const observer = new ResizeObserver(() => {
      setWidth(visuals.current.clientWidth);
      setActualHeight(pane.current.clientHeight);
    });
    observer.observe(visuals.current);
    observer.observe(pane.current);
    return () => observer.disconnect();
  }, []);

  // Store a fraction so hiding the sidebar or changing screens shares the extra space.
  const split = width >= 650 && !mapOnly;
  const timelineWidth = clamp(Math.round(ratio * width), 305, width - 290);
  const mapLabel = mapOnly ? 'Exit map only' : 'Map only';
  return (
    <div
      className="visuals"
      ref={visuals}
      style={{
        '--timeline-width': split ? timelineWidth + 'px' : undefined,
        '--map-height': height && !mapOnly ? clamp(height, 220, 1200) + 'px' : undefined,
      }}
    >
      {timeline}
      <div className="map-pane" ref={pane}>
        {children}
        {mapOnly && (
          <button
            className="map-aircraft"
            aria-label="Browse aircraft"
            aria-controls="sidebar"
            title="Browse aircraft (/)"
            onClick={browse}
          >
            <PanelLeftOpen />
            {aircraft}
          </button>
        )}
        <button
          className="map-toggle"
          aria-label={mapLabel}
          title={mapOnly ? 'Exit map only (Esc)' : 'Map only'}
          onClick={toggleMap}
        >
          {mapOnly ? <Minimize2 /> : <Maximize2 />}
          <span>{mapLabel}</span>
        </button>
        {split && (
          <Divider
            label="Resize timeline and map"
            vertical
            min={305}
            max={width - 290}
            value={timelineWidth}
            onChange={(px) => setRatio(px / width)}
            onReset={() => setRatio(defaultSplit)}
          />
        )}
        {!mapOnly && (
          <Divider
            label="Resize map height"
            min={220}
            max={1200}
            value={actualHeight}
            onChange={setHeight}
            onReset={() => setHeight(0)}
          />
        )}
      </div>
    </div>
  );
}
