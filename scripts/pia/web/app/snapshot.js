import { readFile } from 'node:fs/promises';
import path from 'node:path';

// Both pages can reuse the same content-hashed asset until the snapshot changes.
export const studyUrl = new URL('../snapshot/study.json', import.meta.url).pathname;

export const snapshot = await readFile(path.join(process.cwd(), 'snapshot/study.json'));
