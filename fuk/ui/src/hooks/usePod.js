/**
 * usePod Hook
 * Shared view of the RunPod pod connection (GET /api/pod/status).
 *
 * One poller for the whole app however many components use it: every status
 * call runs nvidia-smi on the pod over SSH, so tabs must not each poll.
 */

import { useEffect, useState } from 'react';

const POLL_MS = 15000;

let current = { configured: false, connected: false, loading: true };
let timer = null;
const listeners = new Set();

async function refresh() {
  try {
    const res = await fetch('/api/pod/status');
    current = res.ok ? await res.json() : { configured: false, connected: false };
  } catch {
    current = { configured: false, connected: false };
  }
  listeners.forEach(fn => fn(current));
}

export function refreshPod() {
  return refresh();
}

export function usePod() {
  const [status, setStatus] = useState(current);

  useEffect(() => {
    listeners.add(setStatus);
    if (!timer) {
      refresh();
      timer = setInterval(() => { if (!document.hidden) refresh(); }, POLL_MS);
    }
    return () => {
      listeners.delete(setStatus);
      if (listeners.size === 0) {
        clearInterval(timer);
        timer = null;
      }
    };
  }, []);

  return status;
}
