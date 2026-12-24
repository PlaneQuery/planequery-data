// Leaflet's built-in wheel handler waits for a burst, then starts a CSS zoom
// that ignores new input until the transition ends. Share one moving target
// between wheel, trackpad, double-click and the on-screen controls instead.
export function enableMapZoom(map) {
  const element = map.getContainer();
  const markers = map.getPane('overlayPane');
  let frame = null;
  let target, anchor, offset, lastTime, renderedZoom;

  function redraw() {
    markers.style.removeProperty('--marker-scale');
    // End the pinch with a regular zoom event so the tile layer can prune
    // older levels. Leaflet defers that work during a continuous gesture.
    map.fire('zoom');
    map._moveEnd(true);
  }

  function finish() {
    if (frame === null) return;
    cancelAnimationFrame(frame);
    frame = null;
    redraw();
  }

  function tick(time) {
    const dt = Math.min(20, Math.max(1, time - lastTime));
    lastTime = time;
    const current = map.getZoom();
    const gap = target - current;
    const done = Math.abs(gap) < 0.007;
    // Bound the velocity of large wheel notches. Ease smaller trackpad deltas
    // toward the target independently of the monitor's refresh rate.
    const step = Math.min(dt / 96, Math.abs(gap) * (1 - Math.exp(-dt / 22)));
    const zoom = done ? target : current + Math.sign(gap) * step;
    const center = map.unproject(map.project(anchor, zoom).subtract(offset), zoom);

    // Use the same continuous move lifecycle as Leaflet 1.9's pinch handler.
    // setView here would rebuild every route and label on every frame.
    map._move(center, zoom, { pinch: true });
    if (done) return finish();
    if (Math.abs(zoom - renderedZoom) >= 1) {
      // Refresh clipped SVG geometry during long zooms, once per level.
      redraw();
      map._moveStart(true);
      renderedZoom = zoom;
    } else {
      markers.style.setProperty('--marker-scale', map.getZoomScale(renderedZoom, zoom));
    }
    frame = requestAnimationFrame(tick);
  }

  function zoomBy(delta, point = map.getSize().divideBy(2), maxLead = Infinity) {
    const current = map.getZoom();
    const base = frame === null ? current : target;
    const low = Math.max(map.getMinZoom(), current - maxLead);
    const high = Math.min(map.getMaxZoom(), current + maxLead);
    target = Math.max(low, Math.min(high, base + delta));
    if (target === base) return;
    const nextOffset = point.subtract(map.getSize().divideBy(2));
    if (frame === null || !offset.equals(nextOffset)) {
      offset = nextOffset;
      anchor = map.containerPointToLatLng(point);
    }
    if (frame !== null) return;
    map._stop();
    map._moveStart(true);
    renderedZoom = current;
    lastTime = performance.now() - 12;
    frame = requestAnimationFrame(tick);
  }

  function wheel(e) {
    if (!e.deltaY) return;
    e.preventDefault();
    e.stopPropagation();
    // WheelEvent deltas can be in pixels, lines, or pages.
    const units = e.deltaMode === 1 ? 3 : e.deltaMode === 2 ? 1 : 100;
    // A fast trackpad fling should not leave seconds of animation queued.
    zoomBy(-e.deltaY / units, map.mouseEventToContainerPoint(e), 2);
  }

  function doubleClick(e) {
    zoomBy(e.originalEvent.shiftKey ? -1 : 1, e.containerPoint);
  }

  element.addEventListener('wheel', wheel, { passive: false });
  element.addEventListener('pointerdown', finish);
  map.on('dblclick', doubleClick);
  map.on('resize viewprereset', finish);

  function destroy() {
    if (frame !== null) cancelAnimationFrame(frame);
    element.removeEventListener('wheel', wheel);
    element.removeEventListener('pointerdown', finish);
    map.off('dblclick', doubleClick);
    map.off('resize viewprereset', finish);
  }

  return { zoomBy, finish, destroy };
}
