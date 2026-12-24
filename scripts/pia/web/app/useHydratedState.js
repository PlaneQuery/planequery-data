import { useState, useSyncExternalStore } from 'react';

const subscribe = () => () => {};
const browser = () => true;
const server = () => false;

// Hydration must first show the same defaults as the static page. Later
// client-only mounts (including aircraft changes) can use saved values at once.
export function useHydratedState(fallback, read) {
  const hydrated = useSyncExternalStore(subscribe, browser, server);
  const [value, setValue] = useState(() => (typeof window === 'undefined' ? fallback : read()));
  return [hydrated ? value : fallback, setValue];
}
