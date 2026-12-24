import { makePreview } from '../preview';
import Explorer from './Explorer';
import { snapshot, studyUrl } from './snapshot';

export const ensureStatic = 'navigation';

export default function Page() {
  const preview = makePreview(JSON.parse(snapshot));
  return <Explorer key={studyUrl} preview={preview} studyUrl={studyUrl} />;
}
