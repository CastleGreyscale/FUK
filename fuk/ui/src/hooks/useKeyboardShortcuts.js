import { useEffect, useRef } from 'react';

const INPUT_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT']);
const inInput = () => {
  const el = document.activeElement;
  if (INPUT_TAGS.has(el?.tagName)) return true;
  if (el?.contentEditable === 'true') return true;
  return false;
};
const dispatch = (name, detail) =>
  window.dispatchEvent(new CustomEvent(name, detail !== undefined ? { detail } : undefined));

// The `#marker` the caret sits in or right after, in the focused text field.
const markerAtCaret = () => {
  const el = document.activeElement;
  if (el?.tagName !== 'TEXTAREA' && el?.tagName !== 'INPUT') return null;
  const text = el.value || '';
  const caret = el.selectionStart ?? text.length;
  for (const m of text.matchAll(/#[A-Za-z0-9_-]+/g)) {
    if (caret >= m.index && caret <= m.index + m[0].length) return m[0];
  }
  return null;
};

// Tab order matches footer bar left-to-right
const TAB_KEYS = {
  '1': 'utilities',
  '2': 'storyboard',
  '3': 'preprocess',
  '4': 'image',
  '5': 'video',
  '6': 'postprocess',
  '7': 'layers',
  '8': 'export',
};

export function useKeyboardShortcuts({
  activeTab,
  setActiveTab,
  historyCollapsed,
  setHistoryCollapsed,
  historyFullscreen,
  setHistoryFullscreen,
}) {
  const optsRef = useRef({
    activeTab, setActiveTab,
    historyCollapsed, setHistoryCollapsed,
    historyFullscreen, setHistoryFullscreen,
  });
  useEffect(() => {
    optsRef.current = {
      activeTab, setActiveTab,
      historyCollapsed, setHistoryCollapsed,
      historyFullscreen, setHistoryFullscreen,
    };
  });

  useEffect(() => {
    const handler = (e) => {
      if (e.isComposing) return;
      const { key, code, shiftKey: shift, ctrlKey, metaKey } = e;
      const ctrl = ctrlKey || metaKey;
      const {
        activeTab, setActiveTab,
        historyCollapsed, setHistoryCollapsed,
        historyFullscreen, setHistoryFullscreen,
      } = optsRef.current;

      // 1–7: switch tabs
      if (!shift && !ctrl && !inInput() && TAB_KEYS[key]) {
        setActiveTab(TAB_KEYS[key]);
        return;
      }

      // T: toggle the tag manager popup. Alt+T works inside a prompt too and
      // opens straight onto the #marker under the caret.
      if (code === 'KeyT' && e.altKey && !ctrl && !shift) {
        e.preventDefault();
        dispatch('fuk-shortcut-tag-manager', { marker: markerAtCaret() });
        return;
      }
      if (key === 't' && !e.altKey && !ctrl && !inInput()) {
        dispatch('fuk-shortcut-tag-manager', { marker: null });
        return;
      }

      // Shift+G: generate
      if (key === 'G' && shift && !ctrl && !inInput()) {
        dispatch('fuk-shortcut-generate');
        return;
      }

      // Shift+Escape: cancel generation. Plain Escape only blurs a focused
      // input: it also closes the fullscreen gallery and other overlays, whose
      // own handlers see the same keypress, so a bare Escape that cancelled
      // killed a running job (a half-hour pod render) on the way out.
      if (key === 'Escape') {
        if (inInput()) {
          document.activeElement?.blur();
        } else if (shift && !ctrl) {
          dispatch('fuk-shortcut-cancel');
        }
        return;
      }

      // H: cycle history panel states — closed → compact → fullscreen → closed
      if (key === 'h' && !shift && !ctrl && !inInput()) {
        if (historyCollapsed) {
          // closed → compact
          setHistoryCollapsed(false);
          setHistoryFullscreen(false);
        } else if (!historyFullscreen) {
          // compact → fullscreen
          setHistoryFullscreen(true);
        } else {
          // fullscreen → closed
          setHistoryFullscreen(false);
          setHistoryCollapsed(true);
        }
        return;
      }

      // Shift+Delete: delete selected history items (only when panel open)
      if (key === 'Delete' && shift && !ctrl && !inInput()) {
        if (!historyCollapsed) {
          dispatch('fuk-history-delete-selected');
        }
        return;
      }

      // Numpad +/- : vote
      if (!inInput()) {
        if (code === 'NumpadAdd') { dispatch('fuk-history-vote', 'up'); return; }
        if (code === 'NumpadSubtract') { dispatch('fuk-history-vote', 'down'); return; }
      }

      // Image + Video shared shortcuts
      if (activeTab === 'image' || activeTab === 'video') {
        if (!inInput()) {
          if (key === 'p' && !shift && !ctrl) { dispatch('fuk-shortcut-focus-prompt'); return; }
          if (key === 'P' && shift && !ctrl) { dispatch('fuk-shortcut-focus-neg-prompt'); return; }
          if (key === 'R' && shift && !ctrl) { dispatch('fuk-shortcut-seed-mode', 'random'); return; }
          if (key === 'F' && shift && !ctrl) { dispatch('fuk-shortcut-seed-mode', 'fixed'); return; }
          if (key === 'I' && shift && !ctrl) { dispatch('fuk-shortcut-seed-mode', 'increment'); return; }
          if (key === 's' && !shift && !ctrl) { dispatch('fuk-shortcut-seed-mode', 'cycle'); return; }
        }
      }

      // Video-only shortcuts
      if (activeTab === 'video' && !inInput()) {
        if (key === ' ') { e.preventDefault(); dispatch('fuk-shortcut-video-play-pause'); return; }
        if (key === 'ArrowRight') { dispatch('fuk-shortcut-video-step-forward'); return; }
        if (key === 'ArrowLeft') { dispatch('fuk-shortcut-video-step-back'); return; }
      }
    };

    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, []); // mounted once; reads latest state via optsRef
}
