import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react';
import { Maximize2, Minimize2, PanelLeftOpen } from 'lucide-react';
import { useHydratedState } from './useHydratedState';

export function useLayoutPreference(key, fallback) {
  const name = 'pia.layout.' + key;
  const [value, setValue] = useHydratedState(fallback, () => {
    try {
      const stored = Number(window.localStorage.getItem(name) ?? NaN);
      if (Number.isFinite(stored)) return stored;
    } catch {}
    return fallback;
  });
  // Only explicit changes may replace a saved value, never the server defaults.
  const save = useCallback(
    (next) => {
      setValue(next);
      try {
        if (next === fallback) window.localStorage.removeItem(name);
        else window.localStorage.setItem(name, String(next));
      } catch {}
    },
    [fallback, name, setValue],
  );
  return [value, save];
}

const clamp = (x, min, max) => Math.max(min, Math.min(x, max));

function subscribeWidth(resize) {
  window.addEventListener('resize', resize);
  return () => window.removeEventListener('resize', resize);
}

function useViewportWidth() {
  return useSyncExternalStore(
    subscribeWidth,
    () => window.innerWidth,
    () => 0,
  );
}

function Divider({ label, vertical, min, max, value, onChange, onReset, onPreview, controls, hint }) {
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
    if (d?.id !== e.pointerId) return;
    const next = clamp(d.value + coordinate(e) - d.origin, min, max);
    if (onPreview) onPreview(next);
    else onChange(next);
  }
  function finish(e) {
    const d = drag.current;
    if (d?.id !== e.pointerId) return;
    drag.current = null;
    if (!onPreview) return;
    onPreview(null);
    if (e.type === 'pointerup' && coordinate(e) !== d.origin) adjust(d.value + coordinate(e) - d.origin);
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
      title={(hint || label) + ' · Drag or use the arrow keys · Double-click to reset'}
      aria-label={label}
      aria-controls={controls}
      aria-orientation={vertical ? 'vertical' : 'horizontal'}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={Math.round(value)}
      aria-valuetext={value === 0 ? 'Collapsed' : Math.round(value) + ' pixels'}
      onPointerDown={start}
      onPointerMove={move}
      onPointerUp={finish}
      onPointerCancel={finish}
      onLostPointerCapture={finish}
      onDoubleClick={onReset}
      onKeyDown={key}
    />
  );
}

const minSidebar = 240;

export function ResizableSidebar({ children, collapsed, setCollapsed, mapOnly }) {
  const viewport = useViewportWidth();
  const desktop = viewport > 820 && !mapOnly;
  const [saved, setSaved] = useLayoutPreference('sidebarWidth', 0);
  const [preview, setPreview] = useState(null);
  const auto = viewport <= 1100 ? 266 : clamp(Math.round(viewport * 0.24), 296, 365);
  // Leave enough room for the stacked timeline and map on small desktops.
  const max = Math.max(minSidebar, Math.min(viewport - 540, Math.floor(viewport * 0.48), 720));
  const expanded = clamp(saved || auto, minSidebar, max);
  useEffect(() => {
    if (!desktop) setPreview(null);
  }, [desktop]);

  // Preview the snap without overwriting the width from before the drag.
  // Keep the handle mounted so the user can reverse direction before releasing.
  function snap(px) {
    if (px < (collapsed ? 12 : 160)) return 0;
    return clamp(Math.round(px), minSidebar, max);
  }
  const width = preview === null ? (collapsed ? 0 : expanded) : snap(preview);
  function commit(px) {
    const next = snap(px);
    if (next) setSaved(next);
    setCollapsed(next ? 0 : 1);
  }
  return (
    <div className="sidebar-panel" style={{ width: desktop ? width : undefined }}>
      <aside id="sidebar" aria-label="Browse PIA results" hidden={desktop && width === 0}>
        {children}
      </aside>
      {desktop && (
        <Divider
          label="Resize sidebar"
          controls="sidebar"
          hint={width ? 'Drag left to collapse the sidebar' : 'Drag right to open the sidebar'}
          vertical
          min={0}
          max={max}
          value={width}
          onPreview={setPreview}
          onChange={commit}
          onReset={() => {
            setSaved(0);
            setCollapsed(0);
          }}
        />
      )}
    </div>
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
  const resizable = useViewportWidth() > 820 && !mapOnly;
  const split = width >= 650 && resizable;
  const timelineWidth = clamp(Math.round(ratio * width), 305, width - 290);
  const mapLabel = mapOnly ? 'Exit map only' : 'Map only';
  return (
    <div
      className="visuals"
      ref={visuals}
      style={{
        '--timeline-width': split ? timelineWidth + 'px' : undefined,
        '--map-height': height && resizable ? clamp(height, 220, 1200) + 'px' : undefined,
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
        {resizable && (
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
