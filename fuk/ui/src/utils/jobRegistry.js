/**
 * What this window knows about jobs beyond the server's record.
 *
 * - which jobs it started: those are the ones it alerts about. Blender's quick
 *   previews and jobs from another window stay quiet here.
 * - where a job sits in a batch, so a batch alerts once, at its end.
 * - which popups are on screen, or saw their job end: no message is needed.
 */

const STORAGE_KEY = 'fuk_jobs_started';
const KEEP = 50;

function readStarted() {
  try {
    return JSON.parse(sessionStorage.getItem(STORAGE_KEY)) || [];
  } catch {
    return [];
  }
}

let started = readStarted();    // survives a page reload, as the jobs do
const batches = new Map();      // id -> { index, total, startedAt }
const seenInPopup = new Set();

export function noteStarted(id) {
  started = [...started, id].slice(-KEEP);
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(started));
  } catch { /* storage unavailable: no alerts after a reload */ }
}

export const startedHere = (id) => started.includes(id);

export const noteBatchItem = (id, info) => batches.set(id, info);
export const batchItem = (id) => batches.get(id) || null;

/** The popup showing this job is open, with the job over. */
export const noteSeen = (id) => seenInPopup.add(id);
export const wasSeen = (id) => seenInPopup.has(id);
