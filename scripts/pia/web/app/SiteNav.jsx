import Link from 'next/link';
import { ArrowUpRight } from 'lucide-react';

export default function SiteNav({ about = false }) {
  const linkProps = about ? { target: '_blank', rel: 'noopener noreferrer' } : {};
  return (
    <>
      <Link className="brand" href="/" prefetch={false} {...linkProps}>
        <svg viewBox="0 0 42 40" width="42" height="40" fill="currentColor" aria-hidden="true">
          <path d="M5 24C4 11 19 0 32 9C20 4 9 15 10 24C10 32 19 38 31 31C21 42 5 37 5 24Z" />
          <path d="M3 30L20 19 13 11 17 10 28 15 36 11Q42 9 40 13L31 20 30 32 27 34 24 24 13 28 3 32Z" />
        </svg>
        <strong>FAAPIA.org</strong>
      </Link>
      <nav className="site-nav" aria-label="Main">
        <Link href="/" prefetch={false} aria-current={about ? undefined : 'page'} {...linkProps}>
          PIA Explorer
        </Link>
        <Link href="/about" prefetch={!about} aria-current={about ? 'page' : undefined} {...linkProps}>
          About
        </Link>
        <a href="https://github.com/PlaneQuery/planequery-data" target="_blank" rel="noopener noreferrer">
          GitHub <ArrowUpRight aria-hidden="true" />
        </a>
      </nav>
    </>
  );
}
