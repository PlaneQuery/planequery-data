import { snapshot } from '../../snapshot';

// Keep the stable download URL while the explorer uses a fingerprinted copy.
export function GET() {
  return new Response(snapshot, {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
}
