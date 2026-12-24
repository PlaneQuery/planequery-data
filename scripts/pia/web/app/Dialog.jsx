import { useLayoutEffect } from 'react';
import { X } from 'lucide-react';

export default function Dialog({ ref, children, ...props }) {
  // Back and Forward can hide a page while its native dialog is still open.
  useLayoutEffect(() => {
    const element = ref.current;
    return () => element.close();
  }, [ref]);

  return (
    <dialog ref={ref} {...props}>
      <form method="dialog">
        <button className="icon-btn" aria-label="Close">
          <X />
        </button>
      </form>
      {children}
    </dialog>
  );
}
