'use client';

import { useEffect, useMemo, useRef, useState, useEffectEvent } from 'react';
import { Minus, Plus, Scan } from 'lucide-react';
import L from 'leaflet';
import { feature, mesh } from 'topojson-client';
import world from 'world-atlas/countries-110m.json';
import us from 'us-atlas/states-10m.json';
import { enableMapZoom } from './mapZoom';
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
const flightKey = (f) => [f.id, f.takeoff, f.landing].join('-');
const day = (f) => new Date(f.takeoff).toISOString().slice(0, 10);

function textNode(text) {
  const el = document.createElement('span');
  el.textContent = text;
  return el;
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
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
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

function makeScene(flights, airports, real, selected, overview) {
  const active = new Set(selected.map(flightKey));
  const links = new Map(),
    points = new Map();
  let missing = 0;
  for (const f of flights) {
    const color = f.id === real ? REAL : PIA;
    const chosen = active.has(flightKey(f));
    const focus = chosen || overview;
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
          focus: false,
          chosen: false,
        });
      }
      const p = points.get(code);
      p.count++;
      p.focus ||= focus;
      if (chosen && !p.chosen) p.colors.clear();
      p.chosen ||= chosen;
      if (!p.chosen || chosen) p.colors.add(color);
      return p;
    });
    if (!ends[0] || !ends[1]) {
      if (focus) missing++;
      continue;
    }
    if (f.from === f.to) continue;
    // Aggregate repeated routes in the overview and make the latest flight selectable.
    const key = chosen ? flightKey(f) : [f.id, f.from, f.to].join('/');
    const prev = links.get(key);
    const latest = prev && prev.f.takeoff > f.takeoff ? prev.f : f;
    links.set(key, { f: latest, ends, color, chosen, count: (prev?.count || 0) + 1 });
  }
  const places = [...points.values()].sort(
    (a, b) => Number(b.chosen) - Number(a.chosen) || b.count - a.count,
  );
  // Center longitudes on the changeover airport to keep Pacific routes local.
  const anchor = airports[selected[0]?.to]?.[1] ?? places[0]?.position.lng;
  for (const p of places) p.position = nearby(p.position, anchor);
  const bounds = L.latLngBounds(places.filter((p) => p.focus).map((p) => p.position));
  const routes = [...links.values()].sort((a, b) => Number(a.chosen) - Number(b.chosen));
  return { places, routes, bounds, missing };
}

function fit(map, bounds) {
  if (bounds.isValid()) {
    // In map-only mode the handoff controls float over the lower edge of the map.
    const overlay = map.getContainer().closest('.map-only')?.querySelector('#stepper');
    const top = overlay && map.getSize().x <= 370 ? 110 : 75;
    const bottom = overlay ? overlay.offsetHeight + 58 : 52;
    map.fitBounds(bounds, {
      paddingTopLeft: [42, top],
      paddingBottomRight: [64, Math.min(bottom, map.getSize().y / 2)],
      maxZoom: 9,
      animate: false,
    });
  } else {
    map.setView([39, -97], 3, { animate: false });
  }
}

function drawRoutes(layer, scene, overview, choose) {
  const density = Math.min(1, Math.sqrt(90 / scene.routes.length));
  for (const { f, color, ends, chosen, count } of scene.routes) {
    const [from, to] = ends.map((p) => p.position);
    const { points, heading } = arc(from, nearby(to, from.lng));
    const text = [
      f.from + ' → ' + f.to,
      f.id,
      count > 1 ? count + ' flights · latest ' + day(f) : day(f),
    ].join(' · ');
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
      line.bindTooltip(textNode(text), { sticky: true }).on('click', () => choose(f));
    }
    if (chosen) {
      const plane = document.createElement('span');
      plane.style.transform = 'rotate(' + heading + 'deg)';
      plane.style.color = color;
      plane.innerHTML =
        '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 1c1.5 0 2 2 2 4v4l8 5v2l-8-2v5l2.5 2v1L12 21l-4.5 1v-1l2.5-2v-5l-8 2v-2l8-5V5c0-2 .5-4 2-4Z"/></svg>';
      const marker = L.marker(points[12], {
        icon: L.divIcon({ className: 'rm-plane', html: plane, iconSize: [22, 22] }),
        title: text,
        zIndexOffset: 300,
      }).on('click', () => choose(f));
      scene.planes.push({ marker, from, to });
    }
  }
  for (const p of [...scene.places].reverse()) {
    const color = p.colors.size > 1 ? '#1c365a' : [...p.colors][0];
    const radius = p.chosen ? 6 : p.focus ? 3.5 : 2.5;
    if (p.chosen) {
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
      weight: p.chosen ? 2.5 : 1,
      fillColor: color,
      fillOpacity: p.focus ? 1 : 0.4,
      opacity: p.focus ? 1 : 0.65,
    })
      .bindTooltip(textNode(label), { direction: 'bottom' })
      .addTo(layer);
  }
}

function drawLabels(map, layer, scene, cities) {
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
  for (const { marker, from, to } of scene.planes) {
    const a = map.latLngToContainerPoint(from),
      b = map.latLngToContainerPoint(to);
    if (a.distanceTo(b) < 46) continue;
    marker.addTo(layer);
    const center = map.latLngToContainerPoint(marker.getLatLng());
    occupied.push(L.bounds(center.subtract([11, 11]), center.add([11, 11])));
  }
  let visible = 0;
  const bounds = map.getBounds();
  for (const p of scene.places) {
    if (p.focus && bounds.contains(p.position) && label(p.position, p.code, false)) visible++;
    if (visible >= 5) break;
  }
  for (const p of scene.places.filter((p) => p.chosen)) {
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

export default function RouteMap({ flights, real, selected = [], onSelect, airports }) {
  const container = useRef(null);
  const mapRef = useRef(null);
  const zoomRef = useRef(null);
  const [allFor, setAllFor] = useState(null);
  const overview = !selected.length || allFor === selected;
  const cities = useMemo(() => Object.values(airports).sort((a, b) => b[3] - a[3]), [airports]);
  const scene = useMemo(
    () => makeScene(flights, airports, real, selected, overview),
    [flights, airports, real, selected, overview],
  );
  const choose = useEffectEvent((f) => {
    setAllFor(null);
    onSelect(f);
  });
  const refit = useEffectEvent((map) => fit(map, scene.bounds));

  useEffect(() => {
    const map = L.map(container.current, {
      zoomControl: false,
      minZoom: 1,
      maxZoom: 18,
      trackResize: false,
      renderer: L.svg({ padding: 0.5 }),
      zoomSnap: 0,
      zoomAnimation: false,
      scrollWheelZoom: false,
      doubleClickZoom: false,
      attributionControl: false,
    });
    mapRef.current = map;
    L.control.attribution({ prefix: false }).addTo(map);
    addBasemap(map);
    const zoom = enableMapZoom(map);
    zoomRef.current = zoom;
    let pendingFit;
    const cancelFit = () => clearTimeout(pendingFit);
    map.on('zoomstart dragstart', cancelFit);
    const resize = new ResizeObserver(() => {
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
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    zoomRef.current.finish();
    const routes = L.layerGroup().addTo(map),
      labels = L.layerGroup().addTo(map);
    const drawing = { ...scene, planes: [] };
    const refresh = () => drawLabels(map, labels, drawing, cities);
    fit(map, scene.bounds);
    drawRoutes(routes, drawing, overview, choose);
    refresh();
    map.on('moveend', refresh);
    return () => {
      map.off('moveend', refresh);
      routes.remove();
      labels.remove();
    };
  }, [scene, overview, cities]);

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
          <button type="button" aria-pressed={!overview} onClick={() => setAllFor(null)}>
            {selected.length === 2 ? 'Handoff' : 'Flight'}
          </button>
          <button type="button" aria-pressed={overview} onClick={() => setAllFor(selected)}>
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
