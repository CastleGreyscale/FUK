import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { compilePrompt, expandPrompt, fetchPromptTokens, PROMPT_TOKENS_CHANGED_EVENT } from '../utils/promptApi';
import { resolvePromptPreview } from '../utils/storyboardApi';
import MarkerTextarea from './MarkerTextarea';
import { useLocalStorage } from '../hooks/useLocalStorage';
import { uiDefault } from '../utils/uiDefaults';
import { assessPromptLength } from '../utils/promptLimits';

// Prompt text size (px). The rest of the UI is deliberately small; prompts are
// what you read and edit closely, so they get their own size. Default comes
// from defaults.json `ui.prompt_font_px`; moving the slider keeps a size in
// this browser (null = follow the config), double-click resets it.
const PROMPT_FONT_MIN = 11;
const PROMPT_FONT_MAX = 22;

export default function PromptPanel({
  prompt,
  negativePrompt,
  onChange,
  disabled,
  model,
  modelPipeline,   // models.json `pipeline` of `model`: picks the length limit
  loras,
  mode = 'image',
  framing,
}) {
  const promptRef = useRef(null);
  const negRef = useRef(null);

  // Stable, comparable representation of active LoRA keys for the deps array.
  const activeLoraKeys = useMemo(
    () => (loras || []).map(l => l?.key).filter(Boolean),
    [loras],
  );
  const activeLoraKey = activeLoraKeys.join(',');

  const [tokens, setTokens] = useState([]);
  const [categories, setCategories] = useState([]);
  const [compiling, setCompiling] = useState(false);
  const [compileError, setCompileError] = useState(null);
  const [expanding, setExpanding] = useState(false);
  const [expandNotes, setExpandNotes] = useState(null);
  const [slotsOpen, setSlotsOpen] = useState(false);
  const [slotCategory, setSlotCategory] = useState(null); // null = grid view, string = drilled-in
  // Slot chips: slot-picker insertions accumulate here and Compile places
  // each by its tag's category — framing, setting, subject, lighting, with
  // style tags in a trailing "Style: …" sentence (prompt_slots.py). Inline `#`
  // autocomplete writes markers directly to the textarea via MarkerTextarea.
  const [styleChips, setStyleChips] = useState([]);

  // Live "Expanded" reference panel. While the prompt textarea is focused we
  // resolve `#markers` (and the storyboard image/video mood) via /api/prompt/resolve and
  // show the result to the left — the same string the generator will actually
  // see. It's deterministic and debounced, so it's cheap to run per keystroke.
  const [promptFocused, setPromptFocused] = useState(false);
  const [expandedPreview, setExpandedPreview] = useState(null);

  // Tokens drive both the autocomplete (passed down to MarkerTextarea) and
  // the slot picker / category groupings. One fetch shared across both.
  // Refetches on the prompt-tokens-changed event so tag/subject CRUD
  // elsewhere updates the Slot Picker without a reload.
  const [refetchKey, setRefetchKey] = useState(0);
  useEffect(() => {
    const handler = () => setRefetchKey(k => k + 1);
    window.addEventListener(PROMPT_TOKENS_CHANGED_EVENT, handler);
    return () => window.removeEventListener(PROMPT_TOKENS_CHANGED_EVENT, handler);
  }, []);
  useEffect(() => {
    let cancelled = false;
    fetchPromptTokens({ model, activeLoras: activeLoraKeys })
      .then(data => {
        if (cancelled) return;
        setTokens(data?.tokens || []);
        setCategories(data?.categories || []);
      })
      .catch(() => {
        if (cancelled) return;
        setTokens([]);
        setCategories([]);
      });
    return () => { cancelled = true; };
  }, [model, activeLoraKey, refetchKey]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const focusPrompt = () => promptRef.current?.focus();
    const focusNeg = () => negRef.current?.focus();
    window.addEventListener('fuk-shortcut-focus-prompt', focusPrompt);
    window.addEventListener('fuk-shortcut-focus-neg-prompt', focusNeg);
    return () => {
      window.removeEventListener('fuk-shortcut-focus-prompt', focusPrompt);
      window.removeEventListener('fuk-shortcut-focus-neg-prompt', focusNeg);
    };
  }, []);

  // Track focus on the prompt textarea directly off the DOM node — the panel
  // only shows while the user is actively typing. (MarkerTextarea forwards its
  // ref to the underlying <textarea>, so promptRef.current is that element.)
  useEffect(() => {
    const el = promptRef.current;
    if (!el) return;
    const onFocus = () => setPromptFocused(true);
    const onBlur = () => setPromptFocused(false);
    el.addEventListener('focus', onFocus);
    el.addEventListener('blur', onBlur);
    return () => {
      el.removeEventListener('focus', onFocus);
      el.removeEventListener('blur', onBlur);
    };
  }, []);

  // Debounced resolve. It runs focused or not: the popup only shows while
  // typing, but the length readout counts the resolved text, which changes
  // too when Expand, a history load or a storyboard shot rewrites the prompt.
  // Cancel in-flight results on unmount / dep change so a slow response can't
  // clobber a newer edit.
  useEffect(() => {
    const text = prompt || '';
    if (!text.trim()) {
      setExpandedPreview(null);
      return;
    }
    let cancelled = false;
    const id = setTimeout(() => {
      resolvePromptPreview({ text, model, activeLoras: activeLoraKeys, framing, mode })
        .then(res => { if (!cancelled) setExpandedPreview(res); })
        .catch(() => { if (!cancelled) setExpandedPreview(null); });
    }, 250);
    return () => { cancelled = true; clearTimeout(id); };
  }, [prompt, model, activeLoraKey, framing, mode]); // eslint-disable-line react-hooks/exhaustive-deps

  // Framing only does anything for a marker that has variants, so the control
  // stays out of the way until one does (or a saved shot already carries one).
  const hasVariants = useMemo(
    () => tokens.some(t => t.variants && Object.keys(t.variants).length > 0),
    [tokens],
  );

  const handleCompile = async () => {
    if (compiling) return;
    if (!prompt && styleChips.length === 0) return;
    setCompileError(null);
    setCompiling(true);
    try {
      const res = await compilePrompt({
        text: prompt,
        model,
        activeLoras: activeLoraKeys,
        styleChips: styleChips.map(c => c.chip),
      });
      if (res?.compiled != null) {
        onChange('prompt', res.compiled);
      }
      if (res?.unknown_markers?.length) {
        setCompileError(`Unknown markers: ${res.unknown_markers.join(', ')}`);
      }
      // Bake-in succeeded — chips have been folded into the textarea.
      setStyleChips([]);
    } catch (err) {
      setCompileError(err.message || 'Compile failed');
    } finally {
      setCompiling(false);
    }
  };

  const handleExpand = async () => {
    if (expanding) return;
    if (!prompt && styleChips.length === 0) return;
    setCompileError(null);
    setExpandNotes(null);
    setExpanding(true);
    try {
      const res = await expandPrompt({
        text: prompt,
        model,
        activeLoras: activeLoraKeys,
        styleChips: styleChips.map(c => c.chip),
        mode,
      });
      // Build a single patch so the parent's setFormData applies both
      // updates in one shot. The tabs' setFormData snapshots formData from
      // a ref, not React state, so back-to-back onChange calls in the same
      // tick would otherwise overwrite each other.
      const patch = {};
      if (res?.positive) patch.prompt = res.positive;
      // Only overwrite negative if the LLM provided something substantive —
      // the author may have hand-tuned the negative and we don't want an
      // empty string from the model wiping it out.
      if (res?.negative) patch.negative_prompt = res.negative;
      if (Object.keys(patch).length > 0) {
        onChange(patch);
      }
      if (res?.notes) {
        setExpandNotes(res.notes);
      }
      setStyleChips([]);
    } catch (err) {
      setCompileError(err.message || 'Expand failed');
    } finally {
      setExpanding(false);
    }
  };

  // `#markers` resolve at generation time (live globals + tags + LoRA triggers),
  // so Compile only matters when there are style chips to drain into a sentence.
  const canCompile = styleChips.length > 0;
  const canExpand = (prompt && prompt.trim().length > 0) || styleChips.length > 0;

  // Only surface the reference panel when the resolved text actually differs
  // from what's typed — i.e. there's a marker or mood expansion worth showing.
  const expandedText = expandedPreview?.resolved?.trim() || '';
  const showExpanded = promptFocused && expandedText.length > 0
    && expandedText !== (prompt || '').trim();

  // Length readout. Count what the encoder will get: the resolved text
  // (markers expanded, mood appended) once it's in, the typed text until then.
  const promptLength = useMemo(
    () => assessPromptLength(expandedText || prompt || '', modelPipeline),
    [expandedText, prompt, modelPipeline],
  );
  const negLength = useMemo(
    () => assessPromptLength(negativePrompt || '', modelPipeline),
    [negativePrompt, modelPipeline],
  );

  // Group tokens by category for the slot picker. The category list comes
  // from prompt_tag_categories.json so the user can edit / extend it from
  // disk; anything outside that list (including tokens with no category)
  // collects into an "other" bucket at the end.
  const tokensByCategory = useMemo(() => {
    const groups = new Map();
    const ordered = [...categories, 'other'];
    ordered.forEach(c => groups.set(c, []));
    for (const t of tokens) {
      const c = t.category && groups.has(t.category) ? t.category : 'other';
      groups.get(c).push(t);
    }
    return ordered.map(c => ({ category: c, items: groups.get(c) || [] }));
  }, [tokens, categories]);

  // Slot-picker insertions become chips, not inline edits — so the textarea
  // stays the user's subject/action description and Compile can build the
  // prompt around it in slot order.
  const addStyleChip = useCallback((token) => {
    const chipText = token.marker || token.name || token.expansion;
    if (!chipText) return;
    setStyleChips(prev => {
      // Dedupe by id when available, otherwise by chip text.
      const key = token.id || chipText;
      if (prev.some(c => (c.id || c.chip) === key)) return prev;
      return [...prev, {
        id: token.id,
        source: token.source,
        name: token.name,
        chip: chipText,           // what we send to the backend
        expansion: token.expansion,
        category: token.category,
      }];
    });
  }, []);

  const [storedFontPx, setPromptFontPx] = useLocalStorage('fuk_prompt_font_px', null);
  const configFontPx = Number(uiDefault('prompt_font_px')) || 14;
  const promptFontPx = Math.min(PROMPT_FONT_MAX,
    Math.max(PROMPT_FONT_MIN, Number(storedFontPx) || configFontPx));

  const panelRef = useRef(null);

  const removeStyleChip = useCallback((idx) => {
    setStyleChips(prev => prev.filter((_, i) => i !== idx));
  }, []);

  return (
    <div className="prompt-panel" ref={panelRef} style={{ '--prompt-font-size': `${promptFontPx}px` }}>
      {showExpanded && (
        <ExpandedPreview
          text={expandedPreview.resolved}
          segments={expandedPreview.segments}
          expandedMarkers={expandedPreview.expanded_markers}
          unknownMarkers={expandedPreview.unknown_markers}
          moodApplied={expandedPreview.mood_applied}
          fontPx={promptFontPx}
          panelRef={panelRef}
        />
      )}
      <div className="prompt-panel-header">
        <span className="prompt-panel-title">Prompt</span>
        <label
          className="prompt-panel-size"
          title={`Prompt text size: ${promptFontPx}px${storedFontPx == null ? ' (config default)' : ''} · double-click to reset`}
          onDoubleClick={() => setPromptFontPx(null)}
        >
          <span className="prompt-panel-size-a" aria-hidden="true">A</span>
          <input
            type="range"
            className="fuk-slider prompt-panel-size-slider"
            min={PROMPT_FONT_MIN}
            max={PROMPT_FONT_MAX}
            step={1}
            value={promptFontPx}
            onChange={(e) => setPromptFontPx(Number(e.target.value))}
            aria-label="Prompt text size"
          />
          <span className="prompt-panel-size-a prompt-panel-size-a--big" aria-hidden="true">A</span>
        </label>
        <div className="prompt-panel-header-actions">
          {(hasVariants || framing) && (
            <select
              className="prompt-panel-framing"
              value={framing || ''}
              onChange={(e) => onChange('framing', e.target.value || null)}
              disabled={disabled}
              title="Which wording LoRA #markers expand to. A LoRA with no variant for this framing uses its default text; #marker:wide overrides it for one marker."
            >
              <option value="">Framing: default</option>
              {FRAMINGS.map(f => (
                <option key={f} value={f}>Framing: {f}</option>
              ))}
            </select>
          )}
          <button
            type="button"
            className={`prompt-panel-headerbtn ${slotsOpen ? 'prompt-panel-headerbtn--active' : ''}`}
            onClick={() => { setSlotsOpen(o => !o); setSlotCategory(null); }}
            disabled={disabled}
            title="Browse tags, LoRA triggers and caption phrases by category"
          >
            Slots
          </button>
          <button
            type="button"
            className="prompt-panel-headerbtn"
            onClick={handleExpand}
            disabled={disabled || expanding || !canExpand}
            title={canExpand
              ? 'LLM refines the draft, integrating style chips and LoRA vocabulary'
              : 'Write something to expand'}
          >
            {expanding ? '…' : 'Expand'}
          </button>
          <button
            type="button"
            className="prompt-panel-headerbtn"
            onClick={handleCompile}
            disabled={disabled || compiling || !canCompile}
            title={canCompile
              ? 'Place slot chips in order: framing, setting, your text with the subject, lighting, then a trailing "Style:" sentence (#markers resolve at generation)'
              : 'Pick chips from Slots to compile'}
          >
            {compiling ? '…' : 'Compile'}
          </button>
        </div>
      </div>
      {slotsOpen && (
        <SlotPicker
          groups={tokensByCategory}
          category={slotCategory}
          onPickCategory={setSlotCategory}
          onBack={() => setSlotCategory(null)}
          onInsert={addStyleChip}
          activeChipIds={new Set(styleChips.map(c => c.id).filter(Boolean))}
        />
      )}
      <div className="prompt-panel-body">
        <div className="prompt-panel-field">
          <MarkerTextarea
            ref={promptRef}
            className="fuk-textarea prompt-panel-textarea"
            resizeKey={promptFontPx}
            value={prompt}
            onChange={(next) => onChange('prompt', next)}
            placeholder="A cinematic video of... (type # for tags & LoRA triggers)"
            rows={3}
            disabled={disabled}
            tokens={tokens}
          />
        </div>
        {promptLength.chars > 0 && (
          <div className="prompt-panel-meta">
            <SlotWarnings warnings={expandedPreview?.slot_warnings} />
            <PromptLengthReadout length={promptLength} resolved={expandedText.length > 0} />
          </div>
        )}
        {styleChips.length > 0 && (
          <StyleChipTray chips={styleChips} onRemove={removeStyleChip} onClear={() => setStyleChips([])} />
        )}
        {compileError && (
          <div className="prompt-panel-warning">{compileError}</div>
        )}
        {expandNotes && (
          <div className="prompt-panel-note">
            <span>{expandNotes}</span>
            <button
              type="button"
              className="prompt-panel-note-dismiss"
              onClick={() => setExpandNotes(null)}
              aria-label="Dismiss note"
            >×</button>
          </div>
        )}
        <div className="prompt-panel-meta prompt-panel-meta--neg">
          <label className="prompt-panel-neg-label">Negative</label>
          <PromptLengthReadout length={negLength} />
        </div>
        <MarkerTextarea
          ref={negRef}
          className="fuk-textarea prompt-panel-textarea"
            resizeKey={promptFontPx}
          value={negativePrompt}
          onChange={(next) => onChange('negative_prompt', next)}
          placeholder="blurry, low quality..."
          rows={2}
          disabled={disabled}
          tokens={tokens}
        />
      </div>
    </div>
  );
}

// "1,234 chars · ~309 / 512 tok", tinted amber past the training length or
// near the cap and red past the cap; the tooltip says what that means. Empty
// text shows nothing.
function PromptLengthReadout({ length, resolved = false }) {
  const { chars, tokens, limit, level, message } = length;
  if (chars === 0) return null;
  // Out of the training length the cap is what matters, so show that instead.
  const shownLimit = limit && (level === 'over' || !limit.trained ? limit.max : limit.trained);
  const tokText = limit ? `~${tokens} / ${shownLimit} tok` : `~${tokens} tok`;
  const title = [
    message,
    resolved ? 'Counts the expanded prompt (#markers and mood included).' : null,
    limit
      ? `${limit.label}: ${limit.trained ? `trained on ${limit.trained} tokens, ` : ''}keeps ${limit.max}.`
      : null,
    'Tokens estimated at ~4 characters each.',
  ].filter(Boolean).join('\n');
  return (
    <span className={`prompt-length prompt-length--${level}`} title={title}>
      {level !== 'ok' && <span className="prompt-length-icon" aria-hidden="true">⚠</span>}
      {chars.toLocaleString()} chars · {tokText}
    </span>
  );
}

// Gaps /api/prompt/resolve finds in the prompt's slots (prompt_slots.py), as
// a short amber note beside the length readout; the full advice is in the
// tooltip. Unknown codes fall back to their message.
const SLOT_WARNING_LABELS = {
  subject_unlit: 'Subject unlit',
  light_buried: 'Light buried',
};

function SlotWarnings({ warnings }) {
  if (!warnings || warnings.length === 0) return null;
  return warnings.map(w => (
    <span key={w.code} className="prompt-length prompt-length--near prompt-slot-warning" title={w.message}>
      <span className="prompt-length-icon" aria-hidden="true">⚠</span>
      {SLOT_WARNING_LABELS[w.code] || w.message}
    </span>
  ));
}

// Mirrors FRAMINGS in llm_endpoints.py.
const FRAMINGS = ['close', 'medium', 'wide'];

// Deepest a segment can nest before we stop deepening the tint — keeps the
// depth palette bounded (matches the `--d1`…`--d4` CSS rules).
const MAX_DEPTH_TINT = 4;

// Read-only "what this actually resolves to" panel, shown to the left of the
// prompt while typing. Purely a reference — no interaction. Segments coming
// from a `#marker` expansion (or the appended mood) get a highlight so it's
// obvious where the expanded text lives; a marker chip + depth tint + ancestry
// tooltip make nested injections (a tag pulling in another tag) readable so
// it's clear where a chain trips up. Falls back to plain text pre-fetch.
// Column width in ems of the preview text, so columns widen with the prompt
// text-size slider; the gap to the prompt panel; the inset from the preview
// area's bottom and the window's left (the settings cards' 4px edge, so the
// popup lines up with them); and the clearance from the window top.
const EXPANDED_COLUMN_EMS = 14;
const EXPANDED_GAP_PX = 10;
const EXPANDED_DOCK_PX = 4;
const EXPANDED_TOP_PX = 8;

// Size and place the Expanded preview. It's portalled to <body> and fixed to
// the window: docked to the bottom of the preview area just left of the prompt
// panel, so it can use all the room above and to the left of the panel rather
// than only the preview area. It takes as many columns as the text needs at that height;
// only when even the full width isn't enough does it scroll sideways.
function useExpandedLayout(rootRef, bodyRef, panelRef, deps) {
  useLayoutEffect(() => {
    const root = rootRef.current;
    const body = bodyRef.current;
    const panel = panelRef.current;
    if (!root || !body || !panel) return undefined;

    const layout = () => {
      const vw = document.documentElement.clientWidth;
      const vh = document.documentElement.clientHeight;
      const cs = getComputedStyle(body);
      const font = parseFloat(cs.fontSize) || 12;
      const gap = parseFloat(cs.columnGap) || 16;
      const padX = parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight);
      const padY = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom);
      const lineH = parseFloat(cs.lineHeight) || font * 1.6;
      const border = root.offsetWidth - root.clientWidth;
      const colW = Math.round(font * EXPANDED_COLUMN_EMS);
      const pr = panel.getBoundingClientRect();
      const dockTo = (panel.offsetParent || panel).getBoundingClientRect().bottom;
      const bottom = Math.max(EXPANDED_DOCK_PX, vh - dockTo + EXPANDED_DOCK_PX);
      root.style.right = `${vw - pr.left + EXPANDED_GAP_PX}px`;
      root.style.bottom = `${bottom}px`;

      const chrome = root.offsetHeight - body.offsetHeight;   // header + footer
      const avail = Math.max(colW + padX, pr.left - EXPANDED_GAP_PX - EXPANDED_DOCK_PX - border);
      // Room for the body's text (its padding and the header/footer excluded).
      const cap = Math.max(font * 6, vh - bottom - EXPANDED_TOP_PX - chrome - padY);

      // Measure the text as one column of the target width, uncapped.
      Object.assign(body.style, {
        columnCount: '1', columnWidth: 'auto', maxHeight: 'none',
        overflowX: 'hidden', width: `${colW + padX}px`,
      });
      const total = body.scrollHeight - padY;
      // Balanced columns round up to whole lines; leave one line of slack.
      let n = Math.max(1, Math.ceil(total / Math.max(lineH, cap - lineH)));
      const widthFor = (k) => k * colW + (k - 1) * gap + padX;

      if (widthFor(n) <= avail) {
        // Fits: n balanced columns, no cap needed (≈ total / n tall). The
        // estimate can come up short (lines don't split evenly), so check the
        // real height and add columns while there's room.
        body.style.width = '';
        for (;;) {
          body.style.columnCount = String(n);
          root.style.width = `${widthFor(n) + border}px`;
          if (body.offsetHeight - padY <= cap || widthFor(n + 1) > avail) break;
          n += 1;
        }
        if (body.offsetHeight - padY > cap) {
          Object.assign(body.style, { maxHeight: `${cap + padY}px`, overflowX: 'auto' });
        }
      } else {
        Object.assign(body.style, {
          columnCount: '', columnWidth: `${colW}px`, maxHeight: `${cap + padY}px`,
          overflowX: 'auto', width: '',
        });
        root.style.width = `${avail + border}px`;
      }
    };

    // When it does scroll, it scrolls sideways; let a plain mouse wheel do it.
    const onWheel = (e) => {
      if (body.scrollWidth <= body.clientWidth || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
      body.scrollLeft += e.deltaY;
      e.preventDefault();
    };

    layout();
    // The panel moves when the layout around it does (history panel opened,
    // window resized); follow it.
    const ro = new ResizeObserver(layout);
    ro.observe(panel);
    if (panel.offsetParent) ro.observe(panel.offsetParent);
    window.addEventListener('resize', layout);
    body.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', layout);
      body.removeEventListener('wheel', onWheel);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}

function ExpandedPreview({ text, segments, expandedMarkers, unknownMarkers, moodApplied, fontPx, panelRef }) {
  const rootRef = useRef(null);
  const bodyRef = useRef(null);
  useExpandedLayout(rootRef, bodyRef, panelRef, [text, segments, unknownMarkers, moodApplied, fontPx]);
  const markerCount = expandedMarkers?.length || 0;
  const unknown = unknownMarkers || [];
  const segs = segments?.length ? segments : [{ text, kind: 'literal', marker: null, depth: 0, path: [] }];
  // Deepest injection level present — surfaced in the header so a runaway
  // nesting chain is obvious at a glance.
  const maxDepth = segs.reduce((d, s) => Math.max(d, s.depth || 0), 0);
  // Portalled out of the panel, so the size variable is set here directly.
  return createPortal(
    <div
      className="prompt-expanded-preview"
      aria-hidden="true"
      ref={rootRef}
      style={{ '--prompt-font-size': `${fontPx}px` }}
    >
      <div className="prompt-expanded-preview-header">
        <span className="prompt-expanded-preview-title">Expanded</span>
        <span className="prompt-expanded-preview-hint">
          {markerCount > 0
            ? `${markerCount} marker${markerCount === 1 ? '' : 's'}${maxDepth > 1 ? ` · depth ${maxDepth}` : ''}`
            : 'preview'}
        </span>
      </div>
      <div className="prompt-expanded-preview-body" ref={bodyRef}>
        {segs.map((s, i) => {
          if (s.kind === 'literal') return <span key={i}>{s.text}</span>;
          const path = s.path || [];
          const depthClass = s.marker ? ` prompt-expanded-seg--d${Math.min(s.depth || 1, MAX_DEPTH_TINT)}` : '';
          // Tooltip shows the full injection chain (outermost → innermost) so
          // hovering a nested span reveals exactly which tags pulled it in.
          const pathLabel = path.length ? path.join(' ▸ ')
            : (s.kind === 'mood' ? 'storyboard mood' : s.marker || undefined);
          return (
            <span
              key={i}
              className={`prompt-expanded-seg prompt-expanded-seg--${s.kind}${depthClass}`}
              title={pathLabel}
            >
              {s.marker && <span className="prompt-expanded-seg-tag">{s.marker}</span>}
              {s.text}
            </span>
          );
        })}
      </div>
      {(moodApplied || unknown.length > 0) && (
        <div className="prompt-expanded-preview-footer">
          {moodApplied && <span className="prompt-expanded-preview-tag">+ mood</span>}
          {unknown.length > 0 && (
            <span className="prompt-expanded-preview-tag prompt-expanded-preview-tag--warn">
              unknown: {unknown.join(', ')}
            </span>
          )}
        </div>
      )}
    </div>,
    document.body,
  );
}

const SOURCE_BADGE = {
  global: { label: 'global', className: 'prompt-token-badge--global' },
  tag: { label: 'tag', className: 'prompt-token-badge--tag' },
  lora: { label: 'lora', className: 'prompt-token-badge--lora' },
  caption: { label: 'phrase', className: 'prompt-token-badge--caption' },
};

function StyleChipTray({ chips, onRemove, onClear }) {
  return (
    <div className="prompt-style-tray">
      <div className="prompt-style-tray-header">
        <span className="prompt-style-tray-label">Slots</span>
        <button type="button" className="prompt-style-tray-clear" onClick={onClear} title="Remove all slot chips">
          clear
        </button>
      </div>
      <ul className="prompt-style-tray-chips">
        {chips.map((c, idx) => (
          <li key={c.id || `${c.source}:${c.chip}:${idx}`} className="prompt-style-chip" title={c.expansion || c.chip}>
            <span className="prompt-style-chip-name">{c.name || c.chip}</span>
            <button
              type="button"
              className="prompt-style-chip-x"
              onClick={() => onRemove(idx)}
              aria-label={`Remove ${c.name || c.chip}`}
            >
              ×
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

function SlotPicker({ groups, category, onPickCategory, onBack, onInsert, activeChipIds }) {
  // Grid view: chips per category showing how many tokens are available.
  if (!category) {
    const nonEmpty = groups.filter(g => g.items.length > 0);
    if (nonEmpty.length === 0) {
      return (
        <div className="prompt-slot-empty">
          No tokens yet. Add tags or activate a LoRA with caption phrases.
        </div>
      );
    }
    return (
      <div className="prompt-slot-grid">
        {nonEmpty.map(g => (
          <button
            key={g.category}
            type="button"
            className="prompt-slot-chip"
            onClick={() => onPickCategory(g.category)}
          >
            <span className="prompt-slot-chip-label">{g.category}</span>
            <span className="prompt-slot-chip-count">{g.items.length}</span>
          </button>
        ))}
      </div>
    );
  }

  // Drilled-in view: token list for one category.
  const group = groups.find(g => g.category === category);
  const items = group?.items || [];
  return (
    <div className="prompt-slot-list">
      <div className="prompt-slot-list-header">
        <button type="button" className="prompt-slot-back" onClick={onBack}>← {category}</button>
        <span className="prompt-slot-list-count">{items.length}</span>
      </div>
      <ul className="prompt-slot-items">
        {items.map(t => {
          const badge = SOURCE_BADGE[t.source] || SOURCE_BADGE.tag;
          const isActive = activeChipIds?.has(t.id);
          return (
            <li
              key={t.id || `${t.source}:${t.name}`}
              className={`prompt-slot-item ${isActive ? 'prompt-slot-item--active' : ''}`}
              onMouseDown={(e) => { e.preventDefault(); if (!isActive) onInsert(t); }}
              title={isActive ? 'Already in style' : 'Add to style'}
            >
              <span className={`prompt-token-badge ${badge.className}`}>{badge.label}</span>
              <span className="prompt-token-name">{t.marker || t.name}</span>
              {isActive && <span className="prompt-slot-item-check">✓</span>}
              {t.expansion && t.expansion !== t.name && (
                <span className="prompt-token-expansion">{t.expansion}</span>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
