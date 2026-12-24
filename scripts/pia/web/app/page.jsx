import { makePreview } from '../preview';
import Explorer from './Explorer';
import { readSnapshot } from './snapshot';

export const dynamic = 'force-static';

export default async function Page() {
  const preview = makePreview(JSON.parse(await readSnapshot()));
  // Next emits the JSON as a separate, content-hashed asset. Returning visitors
  // can reuse it until the snapshot changes, even after a code-only deploy.
  const studyUrl = new URL('../snapshot/study.json', import.meta.url).pathname;
  return (
    <>
      <link rel="preload" href={studyUrl} as="fetch" crossOrigin="anonymous" fetchPriority="low" />
      <Explorer preview={preview} studyUrl={studyUrl} />
    </>
  );
}
