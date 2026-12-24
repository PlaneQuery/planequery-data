'use client';

import { useLayoutEffect, useMemo, useRef, useState, useEffectEvent } from 'react';
import { Minus, Plus, Scan } from 'lucide-react';
import L from 'leaflet';
import { feature, mesh } from 'topojson-client';
import world from 'world-atlas/countries-110m.json';
import us from 'us-atlas/states-10m.json';
import { enableMapZoom } from './mapZoom';
import { useTime } from './TimePreferences';
import './map.css';

const countries = feature(world, world.objects.countries);
const borders = mesh(us, us.objects.states, (a, b) => a !== b);
// Unwrap Natural Earth rings that straddle the antimeridian so they don't
// draw spurious edges across the world when rendered in Web Mercator.
for (const { geometry } of countries.features) {
  const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
  for (const polygon of polygons)
    for (const ring of polygon) {
      for (let i = 1; i < ring.length; i++) {
        const [x, y] = ring[i];
        if (y > -80) ring[i] = [x + 360 * Math.round((ring[i - 1][0] - x) / 360), y];
      }
    }
}
const REAL = '#2765e4',
  PIA = '#00a990';

function textNode(text) {
  const el = document.createElement('span');
  el.textContent = text;
  return el;
}

// Leaflet 1.9 clears every tile on viewprereset, even for overlapping fits.
// Keep the normal zoom/viewreset listeners that transform and prune the grid.
class StableTiles extends L.TileLayer {
  getEvents() {
    const events = super.getEvents();
    delete events.viewprereset;
    return events;
  }
}

function addBasemap(map) {
  // Keep a local, low-detail map under the optional network tiles. Only
  // viewport tile coordinates and the origin are sent to the tile server.
  map.createPane('atlas').style.zIndex = '150';
  const style = {
    pane: 'atlas',
    renderer: L.svg({ pane: 'atlas', padding: 0.5 }),
    interactive: false,
    color: '#b5c6d1',
    weight: 1,
  };
  for (const offset of [-360, 0, 360]) {
    L.geoJSON(countries, {
      ...style,
      fillColor: '#f2f4f3',
      fillOpacity: 1,
      coordsToLatLng: ([x, y]) => L.latLng(y, x + offset),
    }).addTo(map);
  }
  L.geoJSON(borders, { ...style, color: '#c6d0d9' }).addTo(map);
  if (process.env.NEXT_PUBLIC_MAP_TILES !== 'off') {
    new StableTiles('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 18,
      referrerPolicy: 'origin',
      updateWhenIdle: true,
      attribution:
        '© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a> contributors',
    }).addTo(map);
  }
}

function nearby(position, longitude) {
  const offset = 360 * Math.round((longitude - position.lng) / 360);
  return L.latLng(position.lat, position.lng + offset);
}

// A schematic bend in projected space distinguishes out-and-back flights.
// Neither the bend nor the directional marker represents a sampled position.
function arc(from, to) {
  const crs = L.CRS.EPSG3857;
  const a = crs.project(from);
  const b = crs.project(to);
  const { x, y } = b.subtract(a);
  const points = Array.from({ length: 25 }, (_, i) => {
    const t = i / 24,
      bend = t * (1 - t) * 0.34;
    return crs.unproject(L.point(a.x + x * t - y * bend, a.y + y * t + x * bend));
  });
  return { points, heading: (Math.atan2(x, y) * 180) / Math.PI };
}

function makeScene(flights, airports, real, reference) {
  const links = new Map(),
    points = new Map();
  let missing = 0;
  for (const f of flights) {
    const color = f.id === real ? REAL : PIA;
    const ends = [f.from, f.to].map((code) => {
      const coords = airports[code];
      if (!coords) return null;
      if (!points.has(code)) {
        points.set(code, {
          code,
          city: coords[2],
          position: L.latLng(coords[0], coords[1]),
          colors: new Set(),
          count: 0,
        });
      }
      const p = points.get(code);
      p.count++;
      p.colors.add(color);
      return p;
    });
    if (!ends[0] || !ends[1]) {
      missing++;
      continue;
    }
    if (f.from === f.to) continue;
    // Aggregate repeated routes in the overview and make the latest flight selectable.
    const key = [f.id, f.from, f.to].join('/');
    const prev = links.get(key);
    const latest = prev && prev.f.takeoff > f.takeoff ? prev.f : f;
    links.set(key, { f: latest, ends, color, count: (prev?.count || 0) + 1 });
  }
  const places = [...points.values()].sort((a, b) => b.count - a.count);
  // The background uses a stable world copy centered on the busiest airport.
  // Unwrap each selection around the changeover in that same world copy.
  const hub = points.get(flights[0]?.to) ?? places[0];
  const anchor = reference == null || !hub ? places[0]?.position.lng : nearby(hub.position, reference).lng;
  for (const p of places) p.position = nearby(p.position, anchor);
  const bounds = L.latLngBounds(places.map((p) => p.position));
  return { places, routes: [...links.values()], bounds, missing, anchor };
}

function fit(map, bounds, keepIfVisible) {
  if (!bounds.isValid()) {
    if (map.getZoom() == null) map.setView([39, -97], 3, { animate: false });
    return;
  }
  const canvas = map.getContainer();
  const overlay = canvas.closest('.map-only')?.querySelector('#stepper');
  const mode = canvas.parentElement.querySelector('.rm-mode');
  const { x: width, y: height } = map.getSize();
  const top = Math.max(75, mode ? mode.offsetTop + mode.offsetHeight + 18 : 0);
  const bottom = Math.min(overlay ? overlay.offsetHeight + 58 : 52, height / 2);
  if (keepIfVisible?.isValid()) {
    // Leave some slack near the fit padding, including for pixel rounding.
    const nw = map.latLngToContainerPoint(keepIfVisible.getNorthWest());
    const se = map.latLngToContainerPoint(keepIfVisible.getSouthEast());
    if (nw.x >= 20 && nw.y >= top - 10 && se.x <= width - 45 && se.y <= height - bottom + 15) return;
  }
  map.fitBounds(bounds, {
    paddingTopLeft: [42, top],
    paddingBottomRight: [64, bottom],
    // Following a new leg should never zoom in on a short hop. The fit
    // button still provides a close-up, even after a long-distance flight.
    maxZoom: keepIfVisible ? map.getZoom() : 9,
    animate: false,
  });
}

function drawRoutes(layer, scene, chosen, overview, choose, routeTitle) {
  const planes = [];
  const density = Math.min(1, Math.sqrt(90 / scene.routes.length));
  for (const { f, color, ends, count } of scene.routes) {
    const [from, to] = ends.map((p) => p.position);
    const { points, heading } = arc(from, nearby(to, from.lng));
    if (chosen) {
      L.polyline(points, { color: 'white', opacity: 0.9, weight: 6, interactive: false }).addTo(layer);
    }
    const line = L.polyline(points, {
      color,
      weight: chosen ? 3.2 : overview ? 1.7 : 1.2,
      opacity: chosen ? 1 : density * (overview ? 0.52 : 0.13),
      interactive: chosen || overview,
    }).addTo(layer);
    if (overview || chosen) {
      line.bindTooltip(() => textNode(routeTitle(f, count)), { sticky: true }).on('click', () => choose(f));
    }
    if (chosen) {
      const plane = document.createElement('span');
      plane.style.transform = 'rotate(' + heading + 'deg)';
      plane.style.color = color;
      plane.innerHTML =
        '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 1c1.5 0 2 2 2 4v4l8 5v2l-8-2v5l2.5 2v1L12 21l-4.5 1v-1l2.5-2v-5l-8 2v-2l8-5V5c0-2 .5-4 2-4Z"/></svg>';
      const marker = L.marker(points[12], {
        icon: L.divIcon({ className: 'rm-plane', html: plane, iconSize: [22, 22] }),
        title: routeTitle(f, count),
        zIndexOffset: 300,
      }).on('click', () => choose(f));
      planes.push({ marker, from, to });
    }
  }
  for (const p of [...scene.places].reverse()) {
    const color = p.colors.size > 1 ? '#1c365a' : [...p.colors][0];
    const radius = chosen ? 6 : overview ? 3.5 : 2.5;
    if (chosen) {
      L.circleMarker(p.position, {
        className: 'rm-airport',
        radius: 12,
        stroke: false,
        fillColor: color,
        fillOpacity: 0.16,
        interactive: false,
      }).addTo(layer);
    }
    const label = [p.code, p.city].filter(Boolean).join(' · ');
    L.circleMarker(p.position, {
      className: 'rm-airport',
      radius,
      color: 'white',
      weight: chosen ? 2.5 : 1,
      fillColor: color,
      fillOpacity: chosen || overview ? 1 : 0.4,
      opacity: chosen || overview ? 1 : 0.65,
    })
      .bindTooltip(textNode(label), { direction: 'bottom' })
      .addTo(layer);
  }
  return planes;
}

function drawLabels(map, layer, planes, selected, others, cities) {
  layer.clearLayers();
  const { x: width, y: height } = map.getSize();
  // Reserve space for controls and for labels already placed at this zoom.
  const canvas = map.getContainer();
  const { left, top } = canvas.getBoundingClientRect();
  const controls = canvas
    .closest('.timeline')
    .querySelectorAll('.rm-mode, .rm-tools, .map-toggle, .map-aircraft, #stepper');
  const occupied = Array.from(controls, (el) => {
    const box = el.getBoundingClientRect();
    return L.bounds([box.left - left - 4, box.top - top - 4], [box.right - left + 4, box.bottom - top + 4]);
  });
  function label(position, text, city) {
    const point = map.latLngToContainerPoint(position);
    const w = city ? text.length * 6 + 14 : text.length * 7.5 + 14;
    const offsets = city
      ? [[0, 0]]
      : [
          [0, -24],
          [0, 24],
          [w / 2 + 11, 0],
          [-w / 2 - 11, 0],
        ];
    for (const [x, y] of offsets) {
      const anchor = point.add([x, y]);
      const box = L.bounds(anchor.subtract([w / 2 + 3, 12]), anchor.add([w / 2 + 3, 12]));
      if (
        box.min.x < 2 ||
        box.max.x > width - 2 ||
        box.min.y < 2 ||
        box.max.y > height - 23 ||
        occupied.some((b) => b.intersects(box))
      )
        continue;
      occupied.push(city ? box.pad(0.5) : box);
      const icon = L.divIcon({
        className: city ? 'rm-city' : 'rm-code',
        html: textNode(text),
        iconSize: [w, 20],
        iconAnchor: [w / 2 - x, 10 - y],
      });
      L.marker(position, {
        icon,
        interactive: false,
        keyboard: false,
        pane: city ? 'atlas' : 'markerPane',
      }).addTo(layer);
      return true;
    }
    return false;
  }
  for (const { marker, from, to } of planes) {
    const a = map.latLngToContainerPoint(from),
      b = map.latLngToContainerPoint(to);
    if (a.distanceTo(b) < 46) continue;
    marker.addTo(layer);
    const center = map.latLngToContainerPoint(marker.getLatLng());
    occupied.push(L.bounds(center.subtract([11, 11]), center.add([11, 11])));
  }
  let visible = 0;
  const bounds = map.getBounds();
  const chosen = new Set(selected.map((p) => p.code));
  for (const p of [...selected, ...others.filter((p) => !chosen.has(p.code))]) {
    if (bounds.contains(p.position) && label(p.position, p.code, false)) visible++;
    if (visible >= 5) break;
  }
  for (const p of selected) {
    const xy = map.latLngToContainerPoint(p.position);
    occupied.push(L.bounds(xy.subtract([9, 9]), xy.add([9, 9])));
  }
  const seen = new Set();
  const center = map.getCenter().lng;
  for (const [lat, lon, name] of cities) {
    if (!name || seen.has(name) || lat < bounds.getSouth() || lat > bounds.getNorth()) continue;
    const position = nearby(L.latLng(lat, lon), center);
    if (!bounds.contains(position)) continue;
    seen.add(name);
    label(position, name, true);
    if (occupied.length > 18) break;
  }
}

export default function RouteMap({ flights, real, selected = [], dayFlights = null, onSelect, airports }) {
  const container = useRef(null);
  const mapRef = useRef(null);
  const zoomRef = useRef(null);
  const camera = useRef(null);
  const viewport = useRef(null);
  const [view, setView] = useState('selection');
  const canShowDay = dayFlights != null && selected.length === 1;
  const mode = !selected.length ? 'all' : view === 'day' && !canShowDay ? 'selection' : view;
  const overview = mode !== 'selection';
  const context = mode === 'day' ? dayFlights : flights;
  const { stamp, zoneLabel } = useTime();
  const cities = useMemo(() => Object.values(airports).sort((a, b) => b[3] - a[3]), [airports]);
  const background = useMemo(() => makeScene(context, airports, real), [context, airports, real]);
  const highlight = useMemo(
    () => makeScene(selected, airports, real, background.anchor),
    [selected, airports, real, background.anchor],
  );
  const scene = overview ? background : highlight;
  const choose = useEffectEvent((f) => onSelect(f));
  const routeTitle = useEffectEvent((f, count) =>
    [
      f.from + ' → ' + f.to,
      f.id,
      (count > 1 ? count + ' flights · latest ' : '') + stamp(f.takeoff) + ' ' + zoneLabel,
    ].join(' · '),
  );
  const refit = useEffectEvent((map) => fit(map, scene.bounds));

  useLayoutEffect(() => {
    const map = L.map(container.current, {
      zoomControl: false,
      minZoom: 1,
      maxZoom: 18,
      trackResize: false,
      renderer: L.svg({ padding: 0.5 }),
      zoomSnap: 0,
      zoomAnimation: false,
      fadeAnimation: false,
      scrollWheelZoom: false,
      doubleClickZoom: false,
      attributionControl: false,
    });
    mapRef.current = map;
    // Leaflet is recreated when the explorer becomes visible after About.
    if (viewport.current) map.setView(viewport.current.center, viewport.current.zoom);
    L.control.attribution({ prefix: false }).addTo(map);
    addBasemap(map);
    const zoom = enableMapZoom(map);
    zoomRef.current = zoom;
    let pendingFit;
    const cancelFit = () => clearTimeout(pendingFit);
    map.on('zoomstart dragstart', cancelFit);
    const resize = new ResizeObserver(() => {
      const size = map.getSize();
      if (size.x === container.current.clientWidth && size.y === container.current.clientHeight) return;
      map.invalidateSize({ debounceMoveend: true });
      // Avoid fetching tiles for every intermediate zoom level while dragging.
      cancelFit();
      pendingFit = setTimeout(() => refit(map), 80);
    });
    resize.observe(container.current);
    return () => {
      resize.disconnect();
      cancelFit();
      map.off('zoomstart dragstart', cancelFit);
      zoom.destroy();
      zoomRef.current = null;
      viewport.current = { center: map.getCenter(), zoom: map.getZoom() };
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // A change to the display time zone can regroup a day. It should update
  // its routes without moving the camera away from the selected flight.
  const selectionKey = selected.map((f) => [f.id, f.takeoff, f.landing].join('/')).join(';');
  useLayoutEffect(() => {
    const map = mapRef.current;
    const previous = camera.current;
    const force = !previous || previous.mode !== mode || previous.flights !== flights;
    const newDay = mode === 'day' && previous?.context !== context;
    camera.current = { mode, flights, selectionKey, context };
    const incomplete = highlight.missing && !highlight.routes.length;
    if (!force && (mode === 'all' || selectionKey === previous.selectionKey || incomplete)) return;
    zoomRef.current.finish();
    // "All flights" keeps a fixed viewport. In Day mode, follow the new
    // day's full route only when the departure day actually changes.
    const target = newDay ? scene.bounds : highlight.bounds;
    fit(map, !previous && !scene.bounds.isValid() ? background.bounds : scene.bounds, force ? null : target);
  }, [mode, flights, selectionKey, scene, highlight, background, context]);

  // The context can contain thousands of flights. Keep its SVG mounted
  // while stepping and replace only the selected legs and label markers.
  useLayoutEffect(() => {
    const routes = L.layerGroup().addTo(mapRef.current);
    drawRoutes(routes, background, false, overview, choose, routeTitle);
    return () => routes.remove();
  }, [background, overview]);

  useLayoutEffect(() => {
    const map = mapRef.current;
    const routes = L.layerGroup().addTo(map);
    const labels = L.layerGroup().addTo(map);
    const planes = drawRoutes(routes, highlight, true, overview, choose, routeTitle);
    const refresh = () =>
      drawLabels(map, labels, planes, highlight.places, overview ? background.places : [], cities);
    refresh();
    map.on('moveend', refresh);
    return () => {
      map.off('moveend', refresh);
      routes.remove();
      labels.remove();
    };
  }, [highlight, background, overview, cities, stamp, zoneLabel]);

  return (
    <div className="route-map">
      <div
        ref={container}
        className="rm-canvas"
        role="region"
        aria-label="Flight endpoints and address changes"
      />
      {selected.length > 0 && (
        <div className="rm-mode">
          <button type="button" aria-pressed={mode === 'selection'} onClick={() => setView('selection')}>
            {selected.length === 2 ? 'Handoff' : 'Flight'}
          </button>
          {canShowDay && (
            <button type="button" aria-pressed={mode === 'day'} onClick={() => setView('day')}>
              Day
            </button>
          )}
          <button type="button" aria-pressed={mode === 'all'} onClick={() => setView('all')}>
            All flights
          </button>
        </div>
      )}
      <div className="rm-tools">
        <button type="button" aria-label="Zoom map in" onClick={() => zoomRef.current.zoomBy(1)}>
          <Plus />
        </button>
        <button type="button" aria-label="Zoom map out" onClick={() => zoomRef.current.zoomBy(-1)}>
          <Minus />
        </button>
        <button
          type="button"
          aria-label="Fit routes to map"
          title="Fit routes"
          onClick={() => {
            zoomRef.current.finish();
            fit(mapRef.current, scene.bounds);
          }}
        >
          <Scan />
        </button>
      </div>
      {!scene.bounds.isValid() ? (
        <span className="rm-empty">
          {flights.length ? 'No mapped airports for this selection' : 'No flights to map'}
        </span>
      ) : (
        <span
          className="rm-caption"
          title="Lines connect estimated airports. Actual flight paths may differ."
        >
          Airport links{scene.missing ? ' · ' + scene.missing + ' incomplete' : ''}
        </span>
      )}
    </div>
  );
}
