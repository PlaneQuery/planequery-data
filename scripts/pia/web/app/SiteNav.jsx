import Link from 'next/link';
import { ArrowUpRight } from 'lucide-react';

export default function SiteNav({ about = false }) {
  return (
    <nav className="site-nav" aria-label="Main">
      <Link
        className="brand"
        href="/"
        scroll={false}
        aria-label="FAAPIA.org home"
        aria-current={about ? undefined : 'page'}
      >
        <img src="/icon.svg" width="40" height="40" alt="" />
        <strong>FAAPIA.org</strong>
      </Link>
      <Link href="/about" scroll={false} aria-current={about ? 'page' : undefined}>
        About
      </Link>
      <a href="https://github.com/PlaneQuery/planequery-data" target="_blank" rel="noopener noreferrer">
        GitHub <ArrowUpRight aria-hidden="true" />
      </a>
    </nav>
  );
}
