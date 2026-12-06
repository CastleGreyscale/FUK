import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './styles/index.css'

// Theme: "utility" (flat, compositing-app look) until the config loads, then
// defaults.json `ui.theme` (utils/uiDefaults.js). `?theme=cuss` (or
// ?theme=utility) switches and is remembered in this browser; `?theme=default`
// forgets that and follows the config again. See styles/cuss/theme-utility.css.
;(() => {
  let theme = 'utility'
  try {
    const asked = new URLSearchParams(window.location.search).get('theme')
    if (asked === 'cuss' || asked === 'utility') localStorage.setItem('fuk_theme', asked)
    if (asked === 'default') localStorage.removeItem('fuk_theme')
    theme = localStorage.getItem('fuk_theme') || theme
  } catch { /* storage blocked: default theme */ }
  document.documentElement.dataset.theme = theme
})()

// Keep slider fill (--fill CSS var) in sync with value for all .fuk-slider elements
function syncSliderFill(el) {
  const min = parseFloat(el.min) || 0;
  const max = parseFloat(el.max) || 100;
  const val = parseFloat(el.value) || 0;
  const pct = max === min ? 0 : ((val - min) / (max - min)) * 100;
  el.style.setProperty('--fill', `${pct}%`);
}

document.addEventListener('input', (e) => {
  if (e.target.matches('.fuk-slider, .fuk-range, .gallery-zoom-slider')) syncSliderFill(e.target);
});

new MutationObserver((mutations) => {
  for (const m of mutations) {
    for (const node of m.addedNodes) {
      if (node.nodeType !== 1) continue;
      if (node.matches('.fuk-slider, .fuk-range, .gallery-zoom-slider')) syncSliderFill(node);
      node.querySelectorAll('.fuk-slider, .fuk-range, .gallery-zoom-slider').forEach(syncSliderFill);
    }
  }
}).observe(document.documentElement, { childList: true, subtree: true });

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
