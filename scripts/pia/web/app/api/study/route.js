import { readSnapshot } from '../../snapshot';

// Keep the stable download URL while the explorer uses a fingerprinted copy.
export const dynamic = 'force-static';

export async function GET() {
  const snapshot = await readSnapshot();
  return new Response(snapshot, {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
}
