/**
 * PrefetchInput — the Pod panel's FUK_PREFETCH picker.
 *
 * The value stays a space-separated string ("ltx2 ltx2:loras tool:ltx_hdr");
 * it's shown as chips with a search box after them. Options come from this
 * FUK's /api/models/manage list:
 *
 *   <model_key>        any downloadable models.json entry
 *   <model_key>:loras  its add-on LoRAs (only models that have some)
 *   tool:<key>         a tool with downloadable weights
 *
 * Search matches every typed word against key, aliases, description and
 * category ("qwen edit", "upscale"). Focusing the box lists everything.
 * ↑/↓ select, Enter/Tab add (the list stays open for the next one),
 * Backspace on an empty search removes the last chip, Esc closes.
 *
 * Under the box: the list's total download size from
 * /api/models/manage/prefetch-size (shared files counted once); each chip
 * shows its own share. Words that aren't prefetch items stay, as red chips.
 */

import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { TokenDropdown, useDropdownStyle } from './MarkerTextarea';

const BADGE = {
  model: { label: 'model', className: 'prompt-token-badge--tag' },
  loras: { label: 'loras', className: 'prompt-token-badge--lora' },
  tool: { label: 'tool', className: 'prompt-token-badge--global' },
};

const fmtGB = (bytes) => `${(bytes / 1e9).toFixed(1)} GB`;

export function optionsFrom(manage) {
  const out = [];
  const add = (o, ...words) => out.push({ ...o, haystack: [o.name, o.category, o.expansion, ...words].join(' ').toLowerCase() });
  for (const m of manage?.models || []) {
    const est = m.size_gb_estimate ? ` · ~${m.size_gb_estimate} GB` : '';
    if (m.downloadable !== false) {
      add({ id: m.key, name: m.key, category: m.category, expansion: `${m.description || ''}${est}`, badge: BADGE.model },
          ...(m.aliases || []));
    }
    if ((m.addons || []).length) {
      add({
        id: `${m.key}:loras`, name: `${m.key}:loras`, category: m.category,
        expansion: `${m.addons.length} add-on LoRA${m.addons.length === 1 ? '' : 's'} for ${m.key}`,
        badge: BADGE.loras,
      }, 'lora loras', ...(m.aliases || []), ...m.addons.map(a => a.name || ''));
    }
  }
  for (const t of manage?.tools || []) {
    // `downloads` is null for tools that install via setup.sh or fetch on first use.
    if (t.downloads == null) continue;
    add({ id: `tool:${t.key}`, name: `tool:${t.key}`, category: 'tool', expansion: t.name, badge: BADGE.tool },
        t.description || '');
  }
  return out;
}

// Every query word must appear somewhere; the name decides the order.
export function search(options, query) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return options;
  const rank = (o) => {
    const name = o.name.toLowerCase();
    if (name.startsWith(words[0])) return 3;
    if (name.includes(words[0])) return 2;
    return 1;
  };
  return options
    .filter(o => words.every(w => o.haystack.includes(w)))
    .map((o, i) => ({ o, r: rank(o), i }))
    .sort((a, b) => b.r - a.r || a.i - b.i)
    .map(x => x.o);
}

// Total download size of the list, re-measured a moment after it changes.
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
  const partial = items.filter(([, v]) => v.known && !v.complete).map(([k]) => k);
  return (
    <div className="mm-sub">
      {partial.length ? 'At least ' : '≈ '}<b>{fmtGB(size.total_bytes)}</b> to download on an empty pod
      {' '}(shared files counted once){measuring && ' · updating…'}
      {partial.length > 0 && <> · size partly unknown for {partial.join(', ')}</>}
    </div>
  );
}

function Chip({ item, option, info, onRemove }) {
  const unknown = !option || (info && !info.known);
  const badge = option?.badge;
  return (
    <span
      className={`prefetch-chip ${unknown ? 'prefetch-chip--unknown' : ''}`}
      title={unknown ? `"${item}" isn't a model, <model>:loras or tool:<key> — it would be skipped`
                     : option.expansion}
    >
      {badge && <span className={`prompt-token-badge ${badge.className}`}>{badge.label}</span>}
      <span className="prefetch-chip-name">{item}</span>
      {info?.known && info.bytes > 0 && <span className="prefetch-chip-size">{fmtGB(info.bytes)}</span>}
      <button type="button" className="prefetch-chip-remove" title={`Remove ${item}`}
              onMouseDown={e => e.preventDefault()} onClick={onRemove}>×</button>
    </span>
  );
}

export default function PrefetchInput({ value, onChange, placeholder, title }) {
  const boxRef = useRef(null);
  const inputRef = useRef(null);
  const [options, setOptions] = useState([]);
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState(false);
  const [selected, setSelected] = useState(0);
  const { size, measuring } = usePrefetchSize(value);

  const items = useMemo(() => (value || '').split(/\s+/).filter(Boolean), [value]);
  const byName = useMemo(() => new Map(options.map(o => [o.name, o])), [options]);
  // A string, so the dropdown re-measures when the box grows a row, not every render.
  const style = useDropdownStyle(boxRef, open ? `${items.length}` : null);

  useEffect(() => {
    let cancelled = false;
    fetch('/api/models/manage')
      .then(r => r.json())
      .then(d => { if (!cancelled) setOptions(optionsFrom(d)); })
      .catch(() => {});
    return () => { cancelled = true; };
  }, []);

  const matches = useMemo(() => {
    const taken = new Set(items);
    return search(options.filter(o => !taken.has(o.name)), query);
  }, [options, items, query]);

  useEffect(() => { setSelected(0); }, [query]);

  // Keep the highlighted row visible while arrowing through a long list.
  useEffect(() => {
    if (!open) return;
    document.querySelector('.prefetch-dropdown .prompt-token-item--selected')
      ?.scrollIntoView({ block: 'nearest' });
  }, [selected, open]);

  const setItems = (next) => onChange(next.join(' '));
  const add = (opt) => {
    if (!opt) return;
    setItems([...items, opt.name]);
    setQuery('');
    setSelected(s => Math.max(0, Math.min(s, matches.length - 2)));
    inputRef.current?.focus();
  };
  const removeAt = (idx) => setItems(items.filter((_, i) => i !== idx));

  const onKeyDown = (e) => {
    if (e.key === 'Backspace' && !query && items.length) {
      e.preventDefault();
      removeAt(items.length - 1);
      return;
    }
    if (e.key === 'Escape') {
      setOpen(false);
      return;
    }
    if (!matches.length) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setOpen(true);
      setSelected(s => Math.min(s + 1, matches.length - 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSelected(s => Math.max(s - 1, 0));
    } else if (open && (e.key === 'Enter' || (e.key === 'Tab' && query))) {
      // Tab on an empty search keeps normal focus movement.
      e.preventDefault();
      add(matches[Math.min(selected, matches.length - 1)]);
    }
  };

  return (
    <div className="prefetch-picker" title={title}>
      <div className="fuk-input prefetch-box" ref={boxRef} onMouseDown={e => {
        if (e.target === boxRef.current) { e.preventDefault(); inputRef.current?.focus(); setOpen(true); }
      }}>
        {items.map((item, idx) => (
          <Chip key={`${idx}:${item}`} item={item} option={byName.get(item)} info={size?.items?.[item]}
                onRemove={() => removeAt(idx)} />
        ))}
        <input
          ref={inputRef}
          className="prefetch-search"
          value={query}
          placeholder={items.length ? 'add…' : placeholder}
          autoComplete="off"
          spellCheck={false}
          onChange={e => { setQuery(e.target.value); setOpen(true); }}
          onKeyDown={onKeyDown}
          onFocus={() => setOpen(true)}
          onClick={() => setOpen(true)}
          onBlur={() => setTimeout(() => setOpen(false), 120)}
        />
      </div>
      {open && style && createPortal(
        matches.length > 0
          ? <div className="prefetch-dropdown">
              <TokenDropdown
                tokens={matches}
                selected={Math.min(selected, matches.length - 1)}
                onPick={add}
                onHover={setSelected}
                style={style}
              />
            </div>
          : <ul className="prompt-token-dropdown prefetch-dropdown-empty" style={style}>
              <li className="mm-sub">
                {!options.length ? 'Loading the model list…'
                  : query ? `Nothing matches “${query}”` : 'Everything is already in the list'}
              </li>
            </ul>,
        document.body,
      )}
      <SizeLine size={size} measuring={measuring} />
    </div>
  );
}
