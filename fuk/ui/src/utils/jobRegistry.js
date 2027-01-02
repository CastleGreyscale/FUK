/**
 * What this window knows about jobs beyond the server's record.
 *
 * - which jobs it started: those are the ones it alerts about. Blender's quick
 *   previews and jobs from another window stay quiet here.
 * - where a job sits in a batch, so a batch alerts once, at its end.
 * - which popups are on screen, or saw their job end: no message is needed.
 * - which results were shown, or their link dismissed: the strip drops those.
 */

import { useEffect, useState } from 'react';

const STORAGE_KEY = 'fuk_jobs_started';
const OPENED_KEY = 'fuk_jobs_opened';
const KEEP = 50;

function read(key) {
  try {
    return JSON.parse(sessionStorage.getItem(key)) || [];
  } catch {
    return [];
  }
}

function write(key, ids) {
  try {
    sessionStorage.setItem(key, JSON.stringify(ids));
  } catch { /* storage unavailable: forgotten on a reload */ }
}

let started = read(STORAGE_KEY);    // survives a page reload, as the jobs do
let opened = read(OPENED_KEY);
const batches = new Map();      // id -> { index, total, startedAt }
const seenInPopup = new Set();

export function noteStarted(id) {
  started = [...started, id].slice(-KEEP);
  write(STORAGE_KEY, started);
}

export const startedHere = (id) => started.includes(id);

export const noteBatchItem = (id, info) => batches.set(id, info);
export const batchItem = (id) => batches.get(id) || null;

/** The popup showing this job is open, with the job over. */
export function noteSeen(id) {
  if (seenInPopup.has(id)) return;
  seenInPopup.add(id);
  changed();
}
export const wasSeen = (id) => seenInPopup.has(id);

/** This job's result is on screen, or its link was dismissed. */
export function noteOpened(id) {
  if (!id || opened.includes(id)) return;
  opened = [...opened, id].slice(-KEEP);
  write(OPENED_KEY, opened);
  changed();
}

export const isUtilityJob = (type) => type === 'dataset' || type === 'training';
/** Jobs this window tells about when they end. */
export const isOurs = (job) => startedHere(job.id) || isUtilityJob(job.type);

const listeners = new Set();
const changed = () => listeners.forEach(fn => fn(n => n + 1));

/** Ended jobs whose result nobody has looked at yet, newest first. */
export function useUnopened(recent) {
  const [, redraw] = useState(0);
  useEffect(() => {
    listeners.add(redraw);
    return () => listeners.delete(redraw);
  }, []);
  return recent.filter((job) => {
    if (!isOurs(job) || opened.includes(job.id)) return false;
    // A failure has no result to open: its popup is all there is to see.
    if (job.status === 'failed') return !wasSeen(job.id);
    if (job.status !== 'complete') return false;
    const batch = batchItem(job.id);
    return !batch || batch.index >= batch.total - 1;     // a batch gets one link, at its end
  }).reverse();
}
