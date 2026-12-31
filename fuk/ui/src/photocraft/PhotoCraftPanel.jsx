/**
 * PhotoCraft panel: the pop-out window (/photocraft) that sits beside
 * PhotoCraft, as the Blender addon's panel sits beside the viewport.
 *
 * Everything lives on the server (fuk/ui/photocraft_session.py): the run, the
 * hotkey watcher and the settings, which are a shot's image-model slot: the
 * shot open in FUK, or one picked here so it stays put while FUK moves on.
 * This page polls GET /api/photocraft/session and sends edits and buttons;
 * closing it stops nothing, and the PhotoCraft hotkeys work without it.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import MarkerTextarea from '../components/MarkerTextarea';
import { useLocalStorage } from '../hooks/useLocalStorage';
import { fetchConfig } from '../utils/api';
import { buildImageUrl } from '../utils/constants';
import { listProjectFiles } from '../utils/projectApi';
import { parseProjectFilename } from '../utils/projectManager';
import { fetchPromptTokens } from '../utils/promptApi';
import { setUiDefaults, uiDefault } from '../utils/uiDefaults';
import {
  cancelPanelRun, getPanelState, installPanelActions, launchPhotoCraft,
  savePanelPreview, setPanelRerun, setPanelShot, setPanelWatch, startPanelRun, updatePanelSettings,
} from '../utils/photocraftApi';

const INPUTS = [
  ['auto', 'Auto'],
  ['composite', 'Composite → control'],
  ['inpaint', 'Inpaint (selection / _mask)'],
  ['eligen', '@ layers → EliGen'],
  ['text', 'Text only'],
];
const KIND_LABEL = { control: 'composite → control', inpaint: 'inpaint', eligen: 'EliGen', text: 'text only' };
// The naming conventions photocraft_bridge.py reads (README: Layer conventions).
const LAYER_LEGEND = [
  ['_ref', 'Reference picture for an edit model, sent as image 2. _ref2, _ref3 follow; _ref container works too. Say _ref or image 2 in the prompt.'],
  ['_mask', 'Inpaint area: painted or white is repainted. A selection wins over it.'],
  ['_mask door', 'A separate edit, "door", with its own prompt. Pair it with _ref door, _ref2 door. Pick it under Edit.'],
  ['@a red car', 'EliGen region: the name is its prompt, the paint is where it goes.'],
  ['_anything', 'Notes and guides: never sent.'],
  ['other names', 'Part of the picture (image 1) while visible, earlier FUK results included.'],
];
const TEXT_KEYS = new Set(['prompt', 'negative_prompt']);
const PROMPT_FONT_MIN = 11;
const PROMPT_FONT_MAX = 22;

const isActive = (run) => !!run && !['done', 'failed', 'cancelled'].includes(run.status);

function shotLabel(filename) {
  const p = parseProjectFilename(filename);
  return p ? `${p.projectName} · ${p.shotNumber} · ${p.version}` : filename;
}

function numberOrNull(v) {
  if (v === '' || v == null) return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function withVersion(url, version) {
  const full = buildImageUrl(url);
  if (!full) return null;
  return `${full}${full.includes('?') ? '&' : '?'}v=${version}`;
}

export default function PhotoCraftPanel() {
  const [state, setState] = useState(null);
  const [offline, setOffline] = useState(null);     // FUK server unreachable
  const [models, setModels] = useState([]);
  const [tokens, setTokens] = useState([]);
  const [draft, setDraft] = useState({});           // edits not yet confirmed by the server
  const [shots, setShots] = useState([]);           // the open project's shot files
  const [message, setMessage] = useState(null);     // {kind, text}
  const [busy, setBusy] = useState(null);
  const [conflicts, setConflicts] = useState(null);
  const [storedFontPx] = useLocalStorage('fuk_prompt_font_px', null);
  const [legendOpen, setLegendOpen] = useLocalStorage('fuk_pc_legend_open', true);
  const [, setConfigLoaded] = useState(false);

  const pending = useRef({});
  const flushTimer = useRef(null);
  const shotRef = useRef(null);

  useEffect(() => { document.title = 'FUK · PhotoCraft'; }, []);

  useEffect(() => {
    fetchConfig()
      .then(({ defaults, models: m }) => {
        setUiDefaults(defaults?.ui);
        setModels(m?.image_models || []);
        setConfigLoaded(true);
      })
      .catch(() => {});
  }, []);

  // Poll the session: faster while a run is going, slower in the background.
  const runActive = isActive(state?.run);
  useEffect(() => {
    let stop = false;
    let timer = null;
    const tick = async () => {
      try {
        const s = await getPanelState();
        if (stop) return;
        setState(s);
        setOffline(null);
        const shot = s.shot?.filename || null;
        if (shot !== shotRef.current) {
          shotRef.current = shot;
          setDraft({});
          pending.current = {};
        }
      } catch (e) {
        if (!stop) setOffline(e.message || String(e));
      }
      if (!stop) {
        const ms = document.hidden ? 3000 : runActive ? 400 : 1000;
        timer = setTimeout(tick, ms);
      }
    };
    tick();
    return () => { stop = true; clearTimeout(timer); };
  }, [runActive]);

  const loadShots = useCallback(() => {
    listProjectFiles().then(d => setShots((d.files || []).map(f => f.name))).catch(() => {});
  }, []);
  const openShot = state?.open_shot;
  useEffect(loadShots, [loadShots, openShot]);      // also when FUK opens or creates one

  const settings = state?.settings ? { ...state.settings, ...draft } : null;
  const model = settings?.model;

  useEffect(() => {
    if (!model) return;
    fetchPromptTokens({ model }).then(d => setTokens(d?.tokens || [])).catch(() => setTokens([]));
  }, [model]);

  const flush = useCallback(async () => {
    clearTimeout(flushTimer.current);
    const values = pending.current;
    if (!Object.keys(values).length) return true;
    pending.current = {};
    try {
      const res = await updatePanelSettings(values);
      setState(s => (s ? { ...s, settings: res.settings } : s));
      setDraft(d => {
        const next = { ...d };
        for (const [k, v] of Object.entries(values)) {
          if (next[k] === v && !(k in pending.current)) delete next[k];
        }
        return next;
      });
      return true;
    } catch (e) {
      setMessage({ kind: 'error', text: e.message });
      setDraft(d => {
        const next = { ...d };
        for (const k of Object.keys(values)) if (!(k in pending.current)) delete next[k];
        return next;
      });
      return false;
    }
  }, []);

  const edit = (key, value) => {
    setDraft(d => ({ ...d, [key]: value }));
    pending.current = { ...pending.current, [key]: value };
    clearTimeout(flushTimer.current);
    flushTimer.current = setTimeout(flush, TEXT_KEYS.has(key) ? 600 : 0);
  };

  // Fixed means "that one again": the selected result layer's seed, else the last run's.
  const setSeedMode = (mode) => {
    const seed = state?.doc?.result?.seed ?? settings?.lastUsedSeed;
    if (mode === 'fixed' && seed != null) edit('seed', seed);
    edit('seedMode', mode);
  };

  // Don't lose a half-typed prompt when the window closes.
  useEffect(() => {
    const onHide = () => {
      if (!Object.keys(pending.current).length) return;
      navigator.sendBeacon?.('/api/photocraft/session/settings',
        new Blob([JSON.stringify({ values: pending.current })], { type: 'application/json' }));
    };
    window.addEventListener('pagehide', onHide);
    return () => window.removeEventListener('pagehide', onHide);
  }, []);

  const act = async (label, fn) => {
    setBusy(label);
    setMessage(null);
    try {
      return await fn();
    } catch (e) {
      setMessage({ kind: 'error', text: e.message });
      return null;
    } finally {
      setBusy(null);
    }
  };

  const run = (mode) => act(mode, async () => {
    if (!(await flush())) return;
    const res = await startPanelRun(mode);
    setState(s => (s ? { ...s, run: res.run } : s));
  });

  const cancel = () => act('cancel', async () => { await cancelPanelRun(); });

  // A half-typed prompt belongs to the edit being left, so it is saved first.
  const switchEdit = (name) => act('edit', async () => {
    if (!(await flush())) return;
    const res = await updatePanelSettings({ edit: name });
    setState(s => (s ? { ...s, settings: res.settings } : s));
  });

  // A half-typed prompt belongs to the shot being left, so it is saved first.
  const pickShot = (filename) => act('shot', async () => {
    if (!(await flush())) return;
    const s = await setPanelShot(filename || null);
    shotRef.current = s.shot?.filename || null;
    setDraft({});
    setState(s);
  });

  const rerunLayer = (on) => act('rerun', async () => {
    if (!(await flush())) return;
    const res = await setPanelRerun(on);
    setState(s => (s ? { ...s, settings: res.settings } : s));
  });

  const savePreview = () => act('save', async () => {
    const res = await savePanelPreview();
    setMessage({ kind: 'ok', text: `Saved to History as ${res.entry || 'a new entry'}` });
  });

  const install = () => act('install', async () => {
    const res = await installPanelActions();
    setConflicts(res.conflicts || {});
    setState(s => (s ? { ...s, actions: res } : s));
  });

  const toggleWatch = (on) => act('watch', async () => {
    const res = await setPanelWatch(on);
    setState(s => (s ? { ...s, watch: res.watch } : s));
  });

  const launch = () => act('launch', async () => {
    const res = await launchPhotoCraft();
    setMessage({ kind: 'ok', text: res.already_running ? 'Already running' : 'Starting PhotoCraft…' });
  });

  const configFontPx = Number(uiDefault('prompt_font_px')) || 14;
  const promptFontPx = Math.min(PROMPT_FONT_MAX, Math.max(PROMPT_FONT_MIN, Number(storedFontPx) || configFontPx));

  if (offline && !state) {
    return (
      <div className="fuk-pc-panel">
        <div className="fuk-pc-section">
          <div className="fuk-pc-head">FUK · PhotoCraft</div>
          <p className="fuk-pc-error">Can't reach the FUK server: {offline}</p>
        </div>
      </div>
    );
  }
  if (!state) {
    return <div className="fuk-pc-panel"><p className="fuk-help-text">Loading…</p></div>;
  }

  const doc = state.doc;
  const rerun = settings?.rerun;
  const edits = doc?.edits || [];
  const editName = settings?.edit || '';
  const editHere = edits.find(e => e.name === editName);
  const references = rerun ? rerun.references || []
    : (editName ? editHere?.references : doc?.references) || [];
  const takesReferences = !!models.find(m => m.key === model)?.supports?.includes('edit_image');
  const usesMask = rerun ? rerun.kind === 'inpaint'
    : settings?.input === 'inpaint' || (settings?.input === 'auto' && (!!editName || doc?.has_selection || doc?.has_mask));
  const r = state.run;
  const active = isActive(r);
  const actions = state.actions?.actions;
  const keys = state.keys || {};
  const canRun = state.reachable && !!doc && !!state.shot && !active && !busy;
  const image = r && (r.status === 'done' ? r.result_url : r.preview_url || r.result_url);
  const docHints = doc ? [
    doc.has_selection && 'selection',
    doc.has_mask && '_mask',
    doc.references?.length > 0 && `${doc.references.length} _ref`,
    doc.entities > 0 && `${doc.entities} @ layer${doc.entities === 1 ? '' : 's'}`,
  ].filter(Boolean) : [];

  return (
    <div className="fuk-pc-panel" style={{ '--prompt-font-size': `${promptFontPx}px` }}>
      {/* 1. Connection and shot */}
      <div className="fuk-pc-section">
        <div className="fuk-pc-head">
          <span className={`fuk-photocraft-dot ${state.reachable ? 'on' : 'off'}`} />
          PhotoCraft
          <span className="fuk-pc-sub">
            {offline ? 'FUK server lost' : state.reachable ? (doc ? `${doc.width}×${doc.height}` : 'no document') : 'not connected'}
          </span>
        </div>
        {state.reachable ? (
          <p className="fuk-pc-sub">
            {doc ? <>{doc.name}{docHints.length ? ` · ${docHints.join(' · ')}` : ''}</> : 'Open a document in PhotoCraft.'}
          </p>
        ) : (
          <>
            {state.error && <p className="fuk-pc-sub">{state.error}</p>}
            <button type="button" className="fuk-btn fuk-btn-secondary fuk-btn-full" onClick={launch} disabled={!!busy}>
              {busy === 'launch' ? 'Launching…' : 'Launch PhotoCraft'}
            </button>
          </>
        )}
        {state.shot ? (
          <>
            <div className="fuk-pc-row">
              <label htmlFor="pc-shot">Shot</label>
              <select id="pc-shot" className="fuk-select" value={state.shot.picked ? state.shot.filename : ''}
                      onFocus={loadShots} onChange={e => pickShot(e.target.value)} disabled={!!busy}
                      title="The shot whose prompt and settings this panel uses, and whose History gets the results">
                <option value="">{openShot ? `Follow FUK (${shotLabel(openShot)})` : 'Follow FUK'}</option>
                {[...new Set([...(state.shot.picked ? [state.shot.filename] : []), ...shots])].sort().map(f => (
                  <option key={f} value={f}>{shotLabel(f)}</option>
                ))}
              </select>
            </div>
            {state.shot.picked && (
              <p className="fuk-pc-sub">The panel and hotkeys stay on this shot, whatever FUK has open.</p>
            )}
          </>
        ) : (
          <p className="fuk-pc-sub fuk-pc-warn">No shot open in FUK. Open or create one in the main window.</p>
        )}
      </div>

      {settings && (
        <>
          {/* 2. Which edit, and its prompt */}
          <div className="fuk-pc-section fuk-pc-prompt">
            {rerun ? (
              <>
                <div className="fuk-pc-head">
                  Re-running {rerun.entry}
                  <button type="button" className="fuk-photocraft-send fuk-pc-end" disabled={!!busy || active}
                          onClick={() => rerunLayer(false)} title="Back to the document and your own settings">
                    Stop
                  </button>
                </div>
                <p className="fuk-pc-sub">
                  Same picture, mask and references as {rerun.layer}. Change the prompt, seed or model, then
                  Generate: the new take lands above it and the old one is hidden.
                </p>
              </>
            ) : (
              <>
                {doc?.result && (
                  <div className="fuk-pc-row">
                    <span className="fuk-pc-sub">Selected: {doc.result.layer}</span>
                    <button type="button" className="fuk-photocraft-send fuk-pc-end" disabled={!!busy || active}
                            onClick={() => rerunLayer(true)}
                            title="Load this layer's prompt, seed, model, mask and references to make another take">
                      Re-run
                    </button>
                  </div>
                )}
                {(edits.length > 0 || editName) && (
                  <div className="fuk-pc-row">
                    <label htmlFor="pc-edit">Edit</label>
                    <select id="pc-edit" className="fuk-select" value={editName} disabled={!!busy}
                            onChange={e => switchEdit(e.target.value)}
                            title="Each _mask <name> layer is an edit with its own prompt and _ref <name> layers">
                      <option value="">Main (selection or _mask)</option>
                      {edits.map(e => <option key={e.name} value={e.name}>{e.name}</option>)}
                      {editName && !editHere && <option value={editName}>{editName} (not in this document)</option>}
                    </select>
                  </div>
                )}
              </>
            )}
            <MarkerTextarea
              value={settings.prompt}
              onChange={v => edit('prompt', v)}
              placeholder={editName && !rerun ? `Prompt for ${editName} (#tags work)` : 'Prompt (#tags work)'}
              rows={5}
              model={model}
              tokens={tokens}
              autoResize
              resizeKey={promptFontPx}
            />
            <MarkerTextarea
              value={settings.negative_prompt}
              onChange={v => edit('negative_prompt', v)}
              placeholder="Negative prompt"
              rows={2}
              model={model}
              tokens={tokens}
              autoResize
              resizeKey={promptFontPx}
            />
            {settings.loras > 0 && (
              <p className="fuk-pc-sub">{settings.loras} LoRA{settings.loras === 1 ? '' : 's'} from the Image tab apply.</p>
            )}
          </div>

          {/* 3. Model, seed, steps */}
          <div className="fuk-pc-section">
            <div className="fuk-pc-row">
              <label htmlFor="pc-model">Model</label>
              <select id="pc-model" className="fuk-select" value={model || ''}
                      onChange={e => edit('model', e.target.value)}>
                {!models.some(m => m.key === model) && model && <option value={model}>{model}</option>}
                {models.map(m => <option key={m.key} value={m.key}>{m.description || m.key}</option>)}
              </select>
            </div>
            <div className="fuk-pc-row">
              <label htmlFor="pc-seed">Seed</label>
              <select className="fuk-select" value={settings.seedMode || 'random'}
                      onChange={e => setSeedMode(e.target.value)}
                      title="Fixed takes the selected FUK layer's seed, or the last run's">
                <option value="random">random</option>
                <option value="fixed">fixed</option>
                <option value="increment">increment</option>
              </select>
              <input id="pc-seed" className="fuk-input" type="number" min="0"
                     placeholder={settings.seedMode === 'fixed' ? settings.lastUsedSeed ?? '' : ''}
                     value={settings.seed ?? ''} disabled={settings.seedMode === 'random'}
                     onChange={e => edit('seed', numberOrNull(e.target.value))} />
            </div>
            {settings.lastUsedSeed != null && (
              <p className="fuk-pc-sub">
                Last used: {settings.lastUsedSeed}{' '}
                <button type="button" className="fuk-photocraft-send"
                        onClick={() => { edit('seed', settings.lastUsedSeed); edit('seedMode', 'fixed'); }}
                        title="Keep this seed (sets the seed mode to fixed)">
                  reuse
                </button>
              </p>
            )}
            {doc?.result && !(settings.seedMode === 'fixed' && settings.seed === doc.result.seed) && (
              <p className="fuk-pc-sub">
                Selected {doc.result.entry}: {doc.result.seed}{' '}
                <button type="button" className="fuk-photocraft-send"
                        onClick={() => { edit('seed', doc.result.seed); edit('seedMode', 'fixed'); }}
                        title="Use the selected layer's seed (sets the seed mode to fixed)">
                  use
                </button>
              </p>
            )}
            <div className="fuk-pc-row">
              <label htmlFor="pc-steps">Steps / CFG</label>
              <input id="pc-steps" className="fuk-input" type="number" min="1" placeholder="steps"
                     value={settings.steps ?? ''} onChange={e => edit('steps', numberOrNull(e.target.value))} />
              <input className="fuk-input" type="number" min="0" step="0.1" placeholder="cfg"
                     value={settings.guidance_scale ?? ''}
                     onChange={e => edit('guidance_scale', numberOrNull(e.target.value))} title="Guidance scale" />
            </div>
          </div>

          {/* 4. Input and preview */}
          <div className="fuk-pc-section">
            <div className="fuk-pc-row" hidden={!!rerun}>
              <label htmlFor="pc-input">Input</label>
              <select id="pc-input" className="fuk-select" value={settings.input || 'auto'}
                      onChange={e => edit('input', e.target.value)}
                      title="Auto: @ layers → EliGen, a selection or _mask layer → inpaint, otherwise the composite as control (whatever the model supports)">
                {INPUTS.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
              </select>
            </div>
            {doc && takesReferences && (rerun ? references.length > 0 : !['text', 'eligen'].includes(settings.input)) && (
              references.length > 0 ? (
                <p className="fuk-pc-sub">
                  In the prompt: <strong>image 1</strong> = the document
                  {references.map((name, i) => (
                    <span key={i}>, <strong>image {i + 2}</strong> = {name}</span>
                  ))}
                </p>
              ) : (
                <p className="fuk-pc-sub">Name a layer _ref{editName && ` ${editName}`} to send it as image 2 (_ref2{editName && ` ${editName}`} for more).</p>
              )
            )}
            {references.length > 0 && !takesReferences && (
              <p className="fuk-pc-sub fuk-pc-warn">This model doesn't take reference images; _ref layers are ignored.</p>
            )}
            {usesMask && (
              <div className="fuk-pc-row">
                <label htmlFor="pc-reach">Mask reach</label>
                <input id="pc-reach" className="fuk-input" type="number" min="0" max="256" step="8"
                       value={settings.mask_reach ?? ''} onChange={e => edit('mask_reach', numberOrNull(e.target.value))}
                       title="How many pixels past the mask the model may work. Only what it really changes there is kept, so the edge follows the picture. 0 keeps strictly to the mask." />
                <label htmlFor="pc-feather">Feather</label>
                <input id="pc-feather" className="fuk-input" type="number" min="0" max="128" step="4"
                       value={settings.inpaint_feather ?? ''} onChange={e => edit('inpaint_feather', numberOrNull(e.target.value) ?? 0)}
                       title="Softness of the mask's edge in pixels (the Image tab's Mask Feather)" />
              </div>
            )}
            <div className="fuk-checkbox-group">
              <input id="pc-diff" type="checkbox" className="fuk-checkbox"
                     checked={!!settings.diffusion_preview}
                     onChange={e => edit('diffusion_preview', e.target.checked)} />
              <label htmlFor="pc-diff" className="fuk-checkbox-label">Diffusion preview in PhotoCraft</label>
            </div>
            <div className="fuk-pc-row">
              <label htmlFor="pc-pscale">Quick preview</label>
              <select id="pc-pscale" className="fuk-select" value={String(settings.preview_scale ?? 0.5)}
                      onChange={e => edit('preview_scale', Number(e.target.value))} title="Quick Preview resolution">
                <option value="0.25">25% size</option>
                <option value="0.5">50% size</option>
                <option value="0.75">75% size</option>
                <option value="1">full size</option>
              </select>
              <input className="fuk-input" type="number" min="1" placeholder="steps"
                     value={settings.preview_steps ?? ''} title="Quick Preview steps (blank: the model's)"
                     onChange={e => edit('preview_steps', numberOrNull(e.target.value))} />
            </div>
          </div>
        </>
      )}

      {/* 5. Run */}
      <div className="fuk-pc-section">
        <div className="fuk-pc-buttons">
          <button type="button" className={`fuk-btn fuk-btn-primary fuk-pc-wide${active ? ' fuk-btn-generating' : ''}`}
                  onClick={() => run('full')} disabled={!canRun}>
            {active && r.mode === 'full' ? 'Generating…' : 'Generate'}
          </button>
          <button type="button" className="fuk-btn fuk-btn-secondary" onClick={() => run('preview')} disabled={!canRun}>
            {active && r.mode === 'preview' ? 'Previewing…' : 'Quick Preview'}
          </button>
          <button type="button" className="fuk-btn fuk-btn-secondary" onClick={cancel} disabled={!active || r.cancelling}>
            {r?.cancelling ? 'Cancelling…' : 'Cancel'}
          </button>
          <button type="button" className="fuk-btn fuk-btn-secondary fuk-pc-wide" onClick={savePreview}
                  disabled={!state.parked || active || !!busy}
                  title="Keep the last Quick Preview as a History entry">
            {busy === 'save' ? 'Saving…' : 'Save preview to History'}
          </button>
        </div>

        {r && (
          <>
            {active && (
              <div className="fuk-pc-progress"><div style={{ width: `${Math.round((r.progress || 0) * 100)}%` }} /></div>
            )}
            <p className={`fuk-pc-sub ${r.status === 'failed' ? 'fuk-pc-error' : r.status === 'done' ? 'fuk-pc-ok' : ''}`}>
              {r.mode === 'preview' ? 'Quick preview' : 'Generate'}
              {r.origin === 'hotkey' ? ' (hotkey)' : ''} · {r.status === 'running' ? r.phase || 'running' : r.status}
              {r.kind ? ` · ${KIND_LABEL[r.kind] || r.kind}` : ''}
              {r.seed != null ? ` · seed ${r.seed}` : ''}
              {r.elapsed != null ? ` · ${r.elapsed}s` : ''}
            </p>
            {r.error && <p className="fuk-pc-sub fuk-pc-error">{r.error}</p>}
            {(r.warnings || []).map((w, i) => <p key={i} className="fuk-pc-sub fuk-pc-warn">{w}</p>)}
            {image && <img className="fuk-pc-image" src={withVersion(image, state.version)} alt="" />}
          </>
        )}
        {message && (
          <p className={`fuk-pc-sub ${message.kind === 'error' ? 'fuk-pc-error' : 'fuk-pc-ok'}`}>{message.text}</p>
        )}
      </div>

      {/* 6. Layer names */}
      <details className="fuk-pc-section" open={legendOpen}
               onToggle={e => setLegendOpen(e.currentTarget.open)}>
        <summary className="fuk-pc-summary">Layer names</summary>
        <div className="fuk-pc-keys">
          {LAYER_LEGEND.map(([name, use]) => [
            <kbd key={`${name}-k`}>{name}</kbd>,
            <span key={`${name}-u`}>{use}</span>,
          ])}
        </div>
        <p className="fuk-pc-sub">Layers named with _ or @ are left out of the picture, and are read even when hidden.</p>
      </details>

      {/* 7. PhotoCraft hotkeys */}
      <div className="fuk-pc-section">
        <div className="fuk-pc-head">
          Hotkeys in PhotoCraft
          <span className="fuk-pc-sub">
            {state.actions == null ? '' : state.actions.installed ? 'installed' : 'not installed'}
          </span>
        </div>
        <div className="fuk-pc-keys">
          {Object.entries(state.actions_names || {}).map(([verb, name]) => {
            const bound = actions?.[verb]?.key;
            return [
              <kbd key={`${verb}-k`}>{bound || keys[verb] || '—'}</kbd>,
              <span key={`${verb}-n`}>
                {name}
                {conflicts?.[verb] ? <span className="fuk-pc-warn"> · {keys[verb]} is PhotoCraft's “{conflicts[verb]}”; no key</span> : null}
                {actions && !actions[verb]?.installed ? <span className="fuk-pc-sub"> · missing</span> : null}
              </span>,
            ];
          })}
        </div>
        <button type="button" className="fuk-btn fuk-btn-secondary fuk-btn-full"
                onClick={install} disabled={!state.reachable || !!busy}
                title="Creates the FUK action set in PhotoCraft's Actions panel and binds the keys; safe to repeat">
          {busy === 'install' ? 'Installing…' : state.actions?.installed ? 'Reinstall PhotoCraft actions' : 'Install PhotoCraft actions'}
        </button>
        <div className="fuk-checkbox-group">
          <input id="pc-watch" type="checkbox" className="fuk-checkbox" checked={!!state.watch}
                 onChange={e => toggleWatch(e.target.checked)} />
          <label htmlFor="pc-watch" className="fuk-checkbox-label">Listen for the hotkeys</label>
        </div>
      </div>
    </div>
  );
}
