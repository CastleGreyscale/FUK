/**
 * UI defaults from defaults.json's `ui` section (served by /api/config/defaults).
 *
 * These are the defaults a browser starts from; a choice made in the browser
 * (the prompt text-size slider) is kept in localStorage and wins until it's
 * reset. Set once by App when the config loads, which is before any tab
 * renders.
 */

const FALLBACK = { prompt_font_px: 14 };
let current = { ...FALLBACK };

export function setUiDefaults(ui) {
  current = { ...FALLBACK, ...(ui && typeof ui === 'object' ? ui : {}) };
}

export function uiDefault(key) {
  return current[key] ?? FALLBACK[key];
}
