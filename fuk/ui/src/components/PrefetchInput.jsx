/**
 * PrefetchInput — the Pod panel's FUK_PREFETCH field with autocomplete.
 *
 * The value stays a space-separated string ("ltx2 ltx2:loras tool:ltx_hdr").
 * The word under the caret is the query; matches come from this FUK's
 * /api/models/manage list and rank with the same scoreToken the #tag
 * dropdown uses, shown in the same dropdown.
 *
 *   <model_key>        any downloadable models.json entry
 *   <model_key>:loras  its add-on LoRAs (only models that have some)
 *   tool:<key>         a tool with downloadable weights
 *
 * ↑/↓ select, Enter/Tab insert, Esc dismiss. Items already in the list are
 * left out.
 *
 * Under the field: the list's total download size from
 * /api/models/manage/prefetch-size (shared files counted once; hover for the
 * per-item breakdown), and any word that isn't a prefetch item.
 */

import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { scoreToken, TokenDropdown, useDropdownStyle } from './MarkerTextarea';

const BADGE = {
  model: { label: 'model', className: 'prompt-token-badge--tag' },
  loras: { label: 'loras', className: 'prompt-token-badge--lora' },
  tool: { label: 'tool', className: 'prompt-token-badge--global' },
};

function optionsFrom(manage) {
  const out = [];
  for (const m of manage?.models || []) {
    if (m.downloadable !== false) {
      out.push({ id: m.key, name: m.key, category: m.category, expansion: m.description, badge: BADGE.model });
    }
    if ((m.addons || []).length) {
      out.push({
        id: `${m.key}:loras`, name: `${m.key}:loras`, category: m.category,
        expansion: `${m.addons.length} add-on LoRA${m.addons.length === 1 ? '' : 's'} for ${m.key}`,
        badge: BADGE.loras,
      });
    }
  }
  for (const t of manage?.tools || []) {
    // `downloads` is null for tools that install via setup.sh or fetch on first use.
    if (t.downloads == null) continue;
    out.push({ id: `tool:${t.key}`, name: `tool:${t.key}`, category: 'tool', expansion: t.name, badge: BADGE.tool });
  }
  return out;
}

const fmtGB = (bytes) => `${(bytes / 1e9).toFixed(1)} GB`;

// Total download size of the list, re-measured a moment after typing stops.
function usePrefetchSize(value) {
  const [size, setSize] = useState(null); // { total_bytes, complete, items } | { error }
  const [measuring, setMeasuring] = useState(false);
  const key = (value || '').split(/\s+/).filter(Boolean).join(' ');
  useEffect(() => {
    if (!key) { setSize(null); return; }
    let cancelled = false;
    const timer = setTimeout(() => {
      setMeasuring(true);
      fetch(`/api/models/manage/prefetch-size?items=${encodeURIComponent(key)}`)
        .then(r => (r.ok ? r.json() : Promise.reject(new Error(r.statusText))))
        .then(d => { if (!cancelled) setSize(d); })
        .catch(e => { if (!cancelled) setSize({ error: e.message }); })
        .finally(() => { if (!cancelled) setMeasuring(false); });
    }, 600);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [key]);
  return { size, measuring };
}

function SizeLine({ size, measuring }) {
  if (!size) return measuring ? <div className="mm-sub">Measuring…</div> : null;
  if (size.error) return <div className="mm-sub">Size unavailable: {size.error}</div>;
  const items = Object.entries(size.items || {});
  const bad = items.filter(([, v]) => !v.known).map(([k]) => k);
  const partial = items.filter(([, v]) => v.known && !v.complete).map(([k]) => k);
  const breakdown = items.filter(([, v]) => v.known)
    .map(([k, v]) => `${k}: ${fmtGB(v.bytes)}${v.complete ? '' : ' (partly unknown)'}`).join('\n');
  return (
    <div className="mm-sub" title={breakdown}>
      {partial.length ? 'At least ' : '≈ '}<b>{fmtGB(size.total_bytes)}</b> to download on an empty pod
      {' '}(shared files counted once){measuring && ' · updating…'}
      {partial.length > 0 && <> · size partly unknown for {partial.join(', ')}</>}
      {bad.length > 0 && <span style={{ color: 'var(--color-error-400)' }}> · not a prefetch item: {bad.join(', ')}</span>}
    </div>
  );
}

// The whitespace-delimited word around the caret: [start, end).
function wordAt(value, caret) {
  let start = caret;
  while (start > 0 && !/\s/.test(value[start - 1])) start--;
  let end = caret;
  while (end < value.length && !/\s/.test(value[end])) end++;
  return [start, end];
}

export default function PrefetchInput({ value, onChange, className = 'fuk-input', ...rest }) {
  const ref = useRef(null);
  const [options, setOptions] = useState([]);
  const [ac, setAc] = useState(null); // { query, start, end, selected }
  const style = useDropdownStyle(ref, ac);
  const { size, measuring } = usePrefetchSize(value);

  useEffect(() => {
    let cancelled = false;
    fetch('/api/models/manage')
      .then(r => r.json())
      .then(d => { if (!cancelled) setOptions(optionsFrom(d)); })
      .catch(() => {});
    return () => { cancelled = true; };
  }, []);

  const matches = useMemo(() => {
    if (!ac) return [];
    const v = value || '';
    // Everything else in the list, so a picked item doesn't show again.
    const taken = new Set((v.slice(0, ac.start) + ' ' + v.slice(ac.end)).split(/\s+/).filter(Boolean));
    const pool = options.filter(o => !taken.has(o.name));
    if (!ac.query) return pool.slice(0, 30);
    return pool
      .map(t => ({ t, score: scoreToken(t, ac.query) }))
      .filter(x => x.score >= 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 30)
      .map(x => x.t);
  }, [ac, options, value]);

  const detect = (el) => {
    const v = el.value;
    const caret = el.selectionStart ?? v.length;
    if (caret !== (el.selectionEnd ?? caret)) { setAc(null); return; }
    const [start, end] = wordAt(v, caret);
    setAc(a => ({ query: v.slice(start, caret), start, end,
                  selected: a && a.start === start ? Math.min(a.selected, 29) : 0 }));
  };

  const pick = (opt) => {
    if (!ac || !opt) return;
    const v = value || '';
    const before = v.slice(0, ac.start);
    const after = v.slice(ac.end).replace(/^\s+/, '');
    const next = `${before}${opt.name} ${after}`;
    onChange(next);
    setAc(null);
    const caret = before.length + opt.name.length + 1;
    requestAnimationFrame(() => {
      const el = ref.current;
      if (el) { el.focus(); el.setSelectionRange(caret, caret); }
    });
  };

  const onKeyDown = (e) => {
    if (!ac || matches.length === 0) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setAc(a => ({ ...a, selected: Math.min(a.selected + 1, matches.length - 1) }));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setAc(a => ({ ...a, selected: Math.max(a.selected - 1, 0) }));
    } else if (e.key === 'Enter' || (e.key === 'Tab' && ac.query)) {
      // Tab on an empty word keeps normal focus movement.
      e.preventDefault();
      pick(matches[Math.min(ac.selected, matches.length - 1)]);
    } else if (e.key === 'Escape') {
      e.preventDefault();
      setAc(null);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
      <input
        {...rest}
        ref={ref}
        className={className}
        value={value || ''}
        autoComplete="off"
        spellCheck={false}
        onChange={e => { onChange(e.target.value); detect(e.target); }}
        onKeyDown={onKeyDown}
        onSelect={e => { if (ac) detect(e.target); }}
        onFocus={e => detect(e.target)}
        onBlur={() => setTimeout(() => setAc(null), 120)}
      />
      {ac && matches.length > 0 && style && createPortal(
        <TokenDropdown
          tokens={matches}
          selected={Math.min(ac.selected, matches.length - 1)}
          onPick={pick}
          onHover={(idx) => setAc(a => ({ ...a, selected: idx }))}
          style={style}
        />,
        document.body,
      )}
      <SizeLine size={size} measuring={measuring} />
    </div>
  );
}
