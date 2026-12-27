/**
 * useJobs Hook
 * What runs on this machine and on the pod (GET /api/jobs), for the job strip,
 * the Generate buttons and the alerts. One poller for the whole app.
 */

import { useEffect, useState } from 'react';

const IDLE_TICKS = 3;       // idle: every third second

let current = { slots: { local: null, pod: null }, recent: [], offset: 0, loaded: false };
let stopTicks = null;
let ticks = 0;
let fetching = false;
const listeners = new Set();

export async function refreshJobs() {
  if (fetching) return;
  fetching = true;
  try {
    const res = await fetch('/api/jobs');
    if (res.ok) {
      const data = await res.json();
      // offset: this browser's clock against the server's, for elapsed times
      current = { ...data, offset: Date.now() / 1000 - data.now, loaded: true };
      listeners.forEach(fn => fn(current));
    }
  } catch { /* server restarting: keep the last view and try again */ }
  finally {
    fetching = false;
  }
}

// Browsers slow a hidden page's timers down to one a minute, and a job usually
// ends while you look at something else. A worker's timer keeps its pace.
function startTicks(fn) {
  try {
    const url = URL.createObjectURL(
      new Blob(['setInterval(() => postMessage(0), 1000)'], { type: 'text/javascript' }));
    const worker = new Worker(url);
    worker.onmessage = fn;
    return () => { worker.terminate(); URL.revokeObjectURL(url); };
  } catch {
    const id = setInterval(fn, 1000);
    return () => clearInterval(id);
  }
}

function tick() {
  ticks += 1;
  const busy = current.slots.local || current.slots.pod;
  if (busy || ticks % IDLE_TICKS === 0) refreshJobs();
}

export function useJobs() {
  const [jobs, setJobs] = useState(current);

  useEffect(() => {
    listeners.add(setJobs);
    setJobs(current);
    if (!stopTicks) {
      refreshJobs();
      stopTicks = startTicks(tick);
    }
    return () => {
      listeners.delete(setJobs);
      if (listeners.size === 0) {
        stopTicks();
        stopTicks = null;
      }
    };
  }, []);

  return jobs;
}

/** Seconds a job has been running. */
export const jobElapsed = (job, jobs) =>
  Math.max(0, Math.floor(Date.now() / 1000 - jobs.offset - job.started_at));
