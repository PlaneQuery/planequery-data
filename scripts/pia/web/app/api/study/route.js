import { readSnapshot } from '../../snapshot';

// The browser needs the full period to switch years and export filtered groups.
// Serve it separately so the Next.js page and JS bundles stay small.
export const dynamic = 'force-dynamic';

export async function GET() {
  const snapshot = await readSnapshot();
  return new Response(snapshot, {
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'private, no-cache' },
  });
}
