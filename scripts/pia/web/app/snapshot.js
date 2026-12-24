import { readFile } from 'node:fs/promises';
import path from 'node:path';

export function readSnapshot() {
  return readFile(path.join(process.cwd(), 'snapshot/study.json'));
}
