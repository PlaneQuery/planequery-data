import { readFile } from 'node:fs/promises';
import path from 'node:path';

// The browser needs the full period to switch years and export filtered groups.
// Serve it separately so the Next.js page and JS bundles stay small.
export const dynamic = 'force-dynamic';

export async function GET() {
  const snapshot = await readFile(path.join(process.cwd(), 'snapshot/study.json'));
  return new Response(snapshot, {
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'private, no-cache' },
  });
}
