/**
 * The sounds a finished or failed job makes. Synthesised, so there is no audio
 * file to ship. On or off is remembered per browser.
 */

import { useEffect, useState } from 'react';

const STORAGE_KEY = 'fuk_job_sound';
const listeners = new Set();
let context = null;

const enabled = () => {
  try {
    return localStorage.getItem(STORAGE_KEY) !== 'off';
  } catch {
    return true;
  }
};

export function useJobSound() {
  const [on, setOn] = useState(enabled);
  useEffect(() => {
    listeners.add(setOn);
    return () => listeners.delete(setOn);
  }, []);
  return [on, (value) => {
    try {
      localStorage.setItem(STORAGE_KEY, value ? 'on' : 'off');
    } catch { /* not remembered */ }
    listeners.forEach(fn => fn(value));
  }];
}

function audio() {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!context && Ctx) context = new Ctx();
  if (context?.state === 'suspended') context.resume();
  return context;
}

// Browsers only allow sound after a click or key press, so get ready on one.
export function armJobSound() {
  const arm = () => { audio(); };
  window.addEventListener('pointerdown', arm, { once: true });
  window.addEventListener('keydown', arm, { once: true });
  return () => {
    window.removeEventListener('pointerdown', arm);
    window.removeEventListener('keydown', arm);
  };
}

// [frequency in Hz, start in seconds]
const TUNES = {
  complete: [[659, 0], [988, 0.14]],
  failed: [[311, 0], [208, 0.2]],
};

export function playJobSound(kind) {
  if (!enabled()) return;
  const ctx = audio();
  if (!ctx) return;
  for (const [freq, at] of TUNES[kind] || TUNES.complete) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const t = ctx.currentTime + at;
    osc.type = 'triangle';
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.exponentialRampToValueAtTime(0.18, t + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.45);
    osc.connect(gain).connect(ctx.destination);
    osc.start(t);
    osc.stop(t + 0.5);
  }
}
