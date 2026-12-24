'use client';

import { useLayoutEffect, useRef } from 'react';

// Switching routes can move scrollable panels in the DOM and reset their offsets.
export function usePanelScroll(panel, mapOnly = false) {
  const offset = useRef(null);
  useLayoutEffect(() => {
    if (mapOnly) panel.current.scrollTop = 0;
    else if (offset.current !== null) panel.current.scrollTop = offset.current;
  }, [panel, mapOnly]);

  return (event) => {
    if (!mapOnly && event.currentTarget.clientHeight) offset.current = event.currentTarget.scrollTop;
  };
}

export default function PageMain({ children, inert, mapOnly }) {
  const main = useRef(null);
  const rememberScroll = usePanelScroll(main, mapOnly);
  return (
    <main ref={main} inert={inert} onScroll={rememberScroll}>
      {children}
    </main>
  );
}
