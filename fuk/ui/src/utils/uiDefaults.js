/**
 * UI defaults from defaults.json's `ui` section (served by /api/config/defaults).
 *
 * These are the defaults a browser starts from; a choice made in the browser
 * (theme via ?theme=, the prompt text-size slider) is kept in localStorage and
 * wins until it's reset. Set once by App when the config loads, which is
 * before any tab renders.
 */

export const THEMES = ['utility', 'cuss'];

const FALLBACK = { theme: 'utility', prompt_font_px: 14 };
let current = { ...FALLBACK };

export function setUiDefaults(ui) {
  current = { ...FALLBACK, ...(ui && typeof ui === 'object' ? ui : {}) };
  if (!THEMES.includes(current.theme)) current.theme = FALLBACK.theme;
  // No explicit choice stored in this browser: the config decides the theme.
  let chosen = null;
  try { chosen = localStorage.getItem('fuk_theme'); } catch { /* blocked */ }
  if (!THEMES.includes(chosen)) document.documentElement.dataset.theme = current.theme;
}

export function uiDefault(key) {
  return current[key] ?? FALLBACK[key];
}
