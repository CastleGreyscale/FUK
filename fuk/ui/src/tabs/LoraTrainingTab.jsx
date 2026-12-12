/**
 * LoRA Training (Utilities sub-tab)
 *
 * DiffSynth LoRA training for Qwen-Image, ported from lora-curator:
 *   project from a folder → Ollama captions → (control images) → train → register.
 *
 * Training runs FUK's own vendored DiffSynth in a subprocess and holds the GPU
 * while it runs (generation requests are refused with 409 until it finishes).
 * Backend: fuk/ui/lora_training_endpoints.py.
 */

import { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import { useLocalStorage } from '../hooks/useLocalStorage';
import { usePod } from '../hooks/usePod';
import { browseDirectory } from '../utils/fileBrowser';
import { buildImageUrl, sizedImageUrl } from '../utils/constants';

const RESOLUTIONS = [
  { value: 512, label: '512² — fast tests' },
  { value: 768, label: '768² — curator default' },
  { value: 1024, label: '1024² — ~94% of 24GB at rank 32' },
  { value: 1328, label: '1328² — likely too big for 24GB' },
];
const RANKS = [8, 16, 32, 64];
const CONTROL_RANK = 64;

async function api(path, { method = 'GET', body } = {}) {
  const res = await fetch(`/api/training${path}`, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) throw new Error(data?.detail || `${res.status} ${res.statusText}`);
  return data;
}

const q = p => `?project=${encodeURIComponent(p)}`;
const thumb = (path, size = 256, version = null) => {
  const url = sizedImageUrl(buildImageUrl(path), size);
  return version == null ? url : `${url}${url.includes('?') ? '&' : '?'}v=${version}`;
};

// ============================================================================
// Loss chart — smoothed loss per step, plain SVG
// ============================================================================

function LossChart({ points }) {
  if (!points || points.length < 2) {
    return <div className="lt-chart lt-chart--empty">Loss curve appears once training steps land.</div>;
  }
  const W = 600, H = 140, P = 6;
  const steps = points.map(p => p.step);
  const losses = points.map(p => p.loss);
  const x0 = Math.min(...steps), x1 = Math.max(...steps);
  const y0 = Math.min(...losses), y1 = Math.max(...losses);
  const sx = s => P + ((s - x0) / Math.max(1, x1 - x0)) * (W - 2 * P);
  const sy = l => H - P - ((l - y0) / Math.max(1e-9, y1 - y0)) * (H - 2 * P);
  const d = points.map((p, i) => `${i ? 'L' : 'M'}${sx(p.step).toFixed(1)},${sy(p.loss).toFixed(1)}`).join(' ');
  return (
    <div className="lt-chart">
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label="Training loss">
        <path d={d} fill="none" stroke="var(--color-accent, #a855f7)" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="lt-chart-axis">
        <span>step {x0}</span>
        <span>loss {y1.toFixed(4)} → {losses[losses.length - 1].toFixed(4)}</span>
        <span>step {x1}</span>
      </div>
    </div>
  );
}

// ============================================================================
// Project picker + new-project form
// ============================================================================

function ProjectPicker({ config, projects, current, onOpen, onCreated, refreshProjects }) {
  const [mode, setMode] = useState(projects.length ? 'open' : 'new');
  const [name, setName] = useState('');
  const [source, setSource] = useState('');
  const [preset, setPreset] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [confirmReplace, setConfirmReplace] = useState(false);

  // Handed over from the Dataset Builder's "Train a LoRA →" button.
  useEffect(() => {
    const raw = sessionStorage.getItem('fuk_lora_training_pending');
    if (!raw) return;
    sessionStorage.removeItem('fuk_lora_training_pending');
    try {
      const p = JSON.parse(raw);
      setMode('new');
      setSource(p.source || '');
      setName((p.name || '').replace(/[^A-Za-z0-9_-]+/g, '_').slice(0, 64));
      if (p.preset) setPreset(p.preset);
    } catch { /* ignore a malformed handoff */ }
  }, []);

  const pickSource = async () => {
    const r = await browseDirectory({ title: 'Folder of training images', initialDir: source || null });
    if (r.success && r.directory) setSource(r.directory);
  };

  const openFolder = async () => {
    const r = await browseDirectory({ title: 'Open a training project (folder with project.toml)' });
    if (r.success && r.directory) onOpen(r.directory);
  };

  const create = async (replace = false) => {
    setBusy(true); setError(null);
    try {
      const base = config?.new_project || {};
      const p = preset ? (config?.presets?.[preset] || {}) : {};
      const { label: _label, ...presetFields } = p;
      const settings = { ...base, ...presetFields, name: name.trim() };
      const res = await api('/create', { method: 'POST', body: { source_dir: source, settings, replace_existing: replace } });
      setConfirmReplace(false);
      await refreshProjects();
      onCreated(res.path);
    } catch (e) {
      if (/already has/.test(e.message)) setConfirmReplace(true);
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fuk-card dataset-card">
      <div className="lt-row lt-row--between">
        <span className="dataset-label">Project</span>
        <div className="lt-seg">
          <button className={`fuk-btn fuk-btn-sm ${mode === 'open' ? 'fuk-btn-primary' : 'fuk-btn-secondary'}`} onClick={() => setMode('open')}>Open</button>
          <button className={`fuk-btn fuk-btn-sm ${mode === 'new' ? 'fuk-btn-primary' : 'fuk-btn-secondary'}`} onClick={() => setMode('new')}>New</button>
        </div>
      </div>

      {mode === 'open' && (
        <>
          <select className="fuk-select" value={current || ''} onChange={e => e.target.value && onOpen(e.target.value)}>
            <option value="">{projects.length ? 'Choose a project…' : 'No projects yet'}</option>
            {projects.map(p => (
              <option key={p.path} value={p.path}>
                {p.name} — {p.image_count} img, {p.caption_count} captioned
              </option>
            ))}
            {current && !projects.some(p => p.path === current) && <option value={current}>{current}</option>}
          </select>
          <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={openFolder}>Open folder…</button>
        </>
      )}

      {mode === 'new' && (
        <>
          <span className="dataset-label">Name (letters, digits, _ -)</span>
          <input className="fuk-input" value={name} placeholder="e.g. flamethrower" onChange={e => setName(e.target.value)} />
          <span className="dataset-label">Images from</span>
          <div className="lt-row">
            <input className="fuk-input" value={source} placeholder="/path/to/images" onChange={e => setSource(e.target.value)} />
            <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={pickSource}>Browse</button>
          </div>
          <span className="dataset-label">Preset</span>
          <select className="fuk-select" value={preset} onChange={e => setPreset(e.target.value)}>
            <option value="">Defaults</option>
            {Object.entries(config?.presets || {}).map(([k, v]) => <option key={k} value={k}>{v.label || k}</option>)}
          </select>
          <p className="lt-hint">Images are copied in; a matching .txt next to an image is kept as its caption.</p>
          {confirmReplace ? (
            <div className="lt-row">
              <button className="fuk-btn fuk-btn-primary fuk-btn-sm" disabled={busy} onClick={() => create(true)}>Replace its dataset</button>
              <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={() => { setConfirmReplace(false); setError(null); }}>Cancel</button>
            </div>
          ) : (
            <button className="fuk-btn fuk-btn-primary" disabled={busy || !name.trim() || !source.trim()} onClick={() => create(false)}>
              {busy ? 'Creating…' : 'Create project'}
            </button>
          )}
        </>
      )}
      {error && <div className="lt-error">{error}</div>}
    </div>
  );
}

// ============================================================================
// Settings form
// ============================================================================

function SettingsPanel({ config, settings, setSettings, dirty, onSave, saving, locked, foreignBackend }) {
  const set = (k, v) => setSettings(s => ({ ...s, [k]: v }));
  const control = settings.control_training;
  const annotators = config?.annotators || {};
  const annotatorOptions = Object.entries(annotators);

  const applyPreset = key => {
    const { label: _l, ...fields } = config?.presets?.[key] || {};
    setSettings(s => ({ ...s, ...fields }));
  };

  const pickControlDir = async () => {
    const r = await browseDirectory({ title: 'Folder of control images (matched by file name)' });
    if (r.success && r.directory) set('control_dir', r.directory);
  };

  return (
    <fieldset className="lt-fieldset" disabled={locked}>
      {foreignBackend && (
        <div className="lt-warn">
          This project was set up for <b>{foreignBackend}</b>. Saving switches it to DiffSynth
          (the curator/CLI will then train it with DiffSynth too).
        </div>
      )}

      <div className="fuk-card dataset-card">
        <span className="dataset-label">Presets</span>
        <div className="lt-row lt-wrap">
          {Object.entries(config?.presets || {}).map(([k, v]) => (
            <button key={k} className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={() => applyPreset(k)}>{v.label || k}</button>
          ))}
        </div>

        <span className="dataset-label">Base model</span>
        <select className="fuk-select" value={settings.model_id} onChange={e => set('model_id', e.target.value)}>
          {(config?.base_models || []).map(m => <option key={m.id} value={m.id}>{m.label}</option>)}
        </select>

        <span className="dataset-label">Trigger word</span>
        <input className="fuk-input" value={settings.trigger_word} placeholder="e.g. fuk_thrower"
          onChange={e => set('trigger_word', e.target.value)} />

        <div className="dataset-params-row">
          <div className="dataset-params-col">
            <span className="dataset-label">Learning rate</span>
            <input className="fuk-input" value={settings.learning_rate} onChange={e => set('learning_rate', e.target.value)} />
          </div>
          <div className="dataset-params-col">
            <span className="dataset-label">Rank {control && '(fixed by control model)'}</span>
            <select className="fuk-select" value={control ? CONTROL_RANK : settings.network_dim} disabled={control}
              onChange={e => set('network_dim', parseInt(e.target.value))}>
              {RANKS.map(r => <option key={r} value={r}>{r}</option>)}
            </select>
          </div>
        </div>
        <div className="dataset-params-row">
          <div className="dataset-params-col">
            <span className="dataset-label">Epochs</span>
            <input type="number" min={1} max={200} className="fuk-input" value={settings.max_epochs}
              onChange={e => set('max_epochs', parseInt(e.target.value) || 1)} />
          </div>
          <div className="dataset-params-col">
            <span className="dataset-label">Repeats</span>
            <input type="number" min={1} max={50} className="fuk-input" value={settings.num_repeats}
              onChange={e => set('num_repeats', parseInt(e.target.value) || 1)} />
          </div>
        </div>
        <span className="dataset-label">Resolution (pixel budget; aspect kept)</span>
        <select className="fuk-select" value={settings.resolution} onChange={e => set('resolution', parseInt(e.target.value))}>
          {RESOLUTIONS.map(r => <option key={r.value} value={r.value}>{r.label}</option>)}
          {!RESOLUTIONS.some(r => r.value === settings.resolution) && <option value={settings.resolution}>{settings.resolution}²</option>}
        </select>
        <p className="lt-hint">Alpha is always the rank (DiffSynth has no separate alpha), so strength scale is 1.0.</p>
        <label className="fuk-checkbox-group lt-check">
          <input type="checkbox" className="fuk-checkbox" checked={settings.enable_model_cpu_offload}
            onChange={e => set('enable_model_cpu_offload', e.target.checked)} />
          <span className="fuk-checkbox-label">Stream weights from CPU (needed on 24GB)</span>
        </label>
        {!control && (
          <label className="fuk-checkbox-group lt-check">
            <input type="checkbox" className="fuk-checkbox" checked={settings.enable_optimizer_cpu_offload}
              onChange={e => set('enable_optimizer_cpu_offload', e.target.checked)} />
            <span className="fuk-checkbox-label">Optimizer on CPU (frees ~2–4 GB at high rank)</span>
          </label>
        )}
      </div>

      <div className="fuk-card dataset-card">
        <label className="fuk-checkbox-group lt-check">
          <input type="checkbox" className="fuk-checkbox" checked={control}
            onChange={e => set('control_training', e.target.checked)} />
          <span className="fuk-checkbox-label">Control training (continue In-Context-Control-Union)</span>
        </label>
        {control && (
          <>
            <p className="lt-hint">
              Control and subject end up in one adapter, so nothing is stacked at generation. Forces rank 64,
              DiffSynth's 12-module set, and adds a control-image step. Use it with the Control Union model.
            </p>
            <span className="dataset-label">Control images</span>
            <select className="fuk-select" value={settings.control_source} onChange={e => set('control_source', e.target.value)}>
              <option value="annotate">Generate with a detector</option>
              <option value="folder">Use an existing folder (e.g. Blender passes)</option>
            </select>
            {settings.control_source === 'folder' ? (
              <div className="lt-row">
                <input className="fuk-input" value={settings.control_dir} onChange={e => set('control_dir', e.target.value)} />
                <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={pickControlDir}>Browse</button>
              </div>
            ) : (
              <>
                <div className="dataset-params-row">
                  <div className="dataset-params-col">
                    <span className="dataset-label">Detector</span>
                    <select className="fuk-select" value={settings.annotator} onChange={e => set('annotator', e.target.value)}>
                      {annotatorOptions.map(([k, a]) => (
                        <option key={k} value={k} disabled={!a.available}>{a.label}{a.available ? '' : ' (weights missing)'}</option>
                      ))}
                    </select>
                  </div>
                  <div className="dataset-params-col">
                    <span className="dataset-label">Fallback when blank</span>
                    <select className="fuk-select" value={settings.control_fallback} onChange={e => set('control_fallback', e.target.value)}>
                      <option value="">None</option>
                      {annotatorOptions.filter(([k]) => k !== settings.annotator).map(([k, a]) => (
                        <option key={k} value={k} disabled={!a.available}>{a.label}</option>
                      ))}
                    </select>
                  </div>
                </div>
                {annotators[settings.annotator] && (
                  <p className="lt-hint">Licence: {annotators[settings.annotator].licence}</p>
                )}
              </>
            )}
          </>
        )}
      </div>

      <div className="fuk-card dataset-card">
        <span className="dataset-label">Caption prompt (sent to Ollama per image)</span>
        <textarea className="fuk-textarea lt-prompt" rows={7} value={settings.caption_prompt}
          onChange={e => set('caption_prompt', e.target.value)} />
        <div className="dataset-params-row">
          <div className="dataset-params-col">
            <span className="dataset-label">Caption model</span>
            <input className="fuk-input" value={settings.caption_model} placeholder={config?.default_caption_model}
              onChange={e => set('caption_model', e.target.value)} />
          </div>
          <div className="dataset-params-col">
            <span className="dataset-label">Image size sent</span>
            <select className="fuk-select" value={settings.caption_max_size} onChange={e => set('caption_max_size', parseInt(e.target.value))}>
              {[768, 1024, 1536].map(s => <option key={s} value={s}>{s}px</option>)}
            </select>
          </div>
        </div>
        <label className="fuk-checkbox-group lt-check">
          <input type="checkbox" className="fuk-checkbox" checked={settings.overwrite_captions}
            onChange={e => set('overwrite_captions', e.target.checked)} />
          <span className="fuk-checkbox-label">Re-caption images that already have a caption</span>
        </label>
      </div>

      <button className="fuk-btn fuk-btn-primary" disabled={!dirty || saving} onClick={onSave}>
        {saving ? 'Saving…' : dirty ? 'Save settings' : 'Saved'}
      </button>
    </fieldset>
  );
}

// ============================================================================
// Dataset / control grids
// ============================================================================

function DatasetGrid({ project, refreshKey, locked, onChanged }) {
  const [data, setData] = useState(null);
  const [selected, setSelected] = useState({});
  const [error, setError] = useState(null);

  const load = useCallback(() => {
    api(`/dataset${q(project)}`).then(setData).catch(e => setError(e.message));
  }, [project]);
  useEffect(() => { load(); setSelected({}); }, [load, refreshKey]);

  const saveCaption = async (filename, caption) => {
    try { await api('/dataset/caption', { method: 'POST', body: { project, filename, caption } }); }
    catch (e) { setError(e.message); }
  };

  const del = async () => {
    const filenames = Object.keys(selected).filter(k => selected[k]);
    if (!filenames.length) return;
    try {
      await api('/dataset/delete', { method: 'POST', body: { project, filenames } });
      setSelected({});
      load(); onChanged?.();
    } catch (e) { setError(e.message); }
  };

  if (!data) return <div className="lt-hint">{error || 'Loading dataset…'}</div>;
  const nSel = Object.values(selected).filter(Boolean).length;
  const captioned = data.images.filter(i => i.has_caption).length;

  return (
    <div>
      <div className="lt-row lt-row--between lt-grid-bar">
        <span className="lt-hint">{data.images.length} images · {captioned} captioned</span>
        <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" disabled={!nSel || locked} onClick={del}>
          Delete {nSel || ''} selected
        </button>
      </div>
      {error && <div className="lt-error">{error}</div>}
      <div className="lt-grid">
        {data.images.map(img => (
          <div key={img.filename} className={`lt-item ${selected[img.filename] ? 'lt-item--selected' : ''} ${img.has_caption ? '' : 'lt-item--missing'}`}>
            <img src={thumb(img.path)} alt={img.filename} loading="lazy"
              onClick={() => setSelected(s => ({ ...s, [img.filename]: !s[img.filename] }))} />
            <div className="lt-item-name">{img.filename}</div>
            <textarea className="fuk-textarea lt-caption" defaultValue={img.caption} placeholder="No caption"
              key={`${img.filename}:${img.caption}`}
              onBlur={e => e.target.value !== img.caption && saveCaption(img.filename, e.target.value)} />
          </div>
        ))}
      </div>
    </div>
  );
}

function ControlGrid({ project, refreshKey }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    api(`/control-images${q(project)}`).then(setData).catch(e => setError(e.message));
  }, [project, refreshKey]);

  if (!data) return <div className="lt-hint">{error || 'Loading control images…'}</div>;
  if (!data.control_dir) return <div className="lt-hint">Control training is off for this project.</div>;
  return (
    <div>
      <div className="lt-hint lt-grid-bar">
        {data.images.length - data.missing_count}/{data.images.length} have a control image ·{' '}
        {data.blank_count} blank · {data.missing_count} missing — blank and missing pairs are skipped at training.
      </div>
      <div className="lt-grid">
        {data.images.map(img => (
          <div key={img.filename} className={`lt-item ${img.blank ? 'lt-item--blank' : ''} ${img.control_path ? '' : 'lt-item--missing'}`}>
            <div className="lt-pair">
              <img src={thumb(img.source_path, 192)} alt="" loading="lazy" />
              {img.control_path
                ? <img src={thumb(img.control_path, 192, refreshKey)} alt="" loading="lazy" />
                : <div className="lt-pair-empty">none</div>}
            </div>
            <div className="lt-item-name">
              {img.filename}
              {img.annotator && <span className="fuk-badge fuk-badge--purple">{img.annotator}</span>}
              {img.blank && <span className="fuk-badge fuk-badge--info">blank</span>}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ============================================================================
// Outputs + registration
// ============================================================================

function OutputsPanel({ project, outputs, settings, onRegistered }) {
  const [reg, setReg] = useState(null);   // checkpoint key being registered
  const [inject, setInject] = useState('');
  const [strength, setStrength] = useState(0.8);
  const [msg, setMsg] = useState(null);

  if (!outputs?.length) return null;
  const register = async () => {
    try {
      const res = await api('/register', { method: 'POST', body: {
        project, checkpoint: reg, inject_text: inject, default_strength: strength } });
      setMsg(`Registered as "${res.entry.name}" for ${res.entry.model.join(', ')}`);
      setReg(null);
      onRegistered?.();
    } catch (e) { setMsg(e.message); }
  };

  return (
    <div className="fuk-card dataset-card">
      <span className="dataset-label">Checkpoints (in the LoRA picker as shown)</span>
      <div className="lt-outputs">
        {outputs.map(o => (
          <div key={o.key} className="lt-output">
            <code>{o.key}</code>
            <span className="lt-hint">{o.size_mb} MB</span>
            <button className="fuk-btn fuk-btn-secondary fuk-btn-sm"
              onClick={() => { setReg(o.key); setInject(settings.trigger_word || ''); setMsg(null); }}>
              Register…
            </button>
          </div>
        ))}
      </div>
      {reg && (
        <div className="lt-register">
          <span className="dataset-label">Register {reg} in defaults_loras.json — gives it a #{settings.trigger_word || 'trigger'} token</span>
          <span className="dataset-label">Inject text (what the trigger token expands to)</span>
          <input className="fuk-input" value={inject} onChange={e => setInject(e.target.value)} />
          <span className="dataset-label">Default strength — {strength.toFixed(2)}</span>
          <input type="range" className="fuk-slider" min={0} max={1.5} step={0.05} value={strength}
            onChange={e => setStrength(parseFloat(e.target.value))} />
          <div className="lt-row">
            <button className="fuk-btn fuk-btn-primary fuk-btn-sm" onClick={register}>Register</button>
            <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={() => setReg(null)}>Cancel</button>
          </div>
        </div>
      )}
      {msg && <div className="lt-hint">{msg}</div>}
    </div>
  );
}

function AnalysisPanel({ project, refreshKey }) {
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  useEffect(() => {
    api(`/caption-analysis${q(project)}`).then(setData).catch(() => setData(null));
  }, [project, refreshKey]);

  const run = async () => {
    setBusy(true); setError(null);
    try { setData({ exists: true, ...(await api('/analyze-captions', { method: 'POST', body: { project } })) }); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  };

  return (
    <div className="fuk-card dataset-card">
      <div className="lt-row lt-row--between">
        <span className="dataset-label">Caption vocabulary</span>
        <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" disabled={busy} onClick={run}>
          {busy ? 'Analysing…' : data?.exists ? 'Re-analyse' : 'Analyse captions'}
        </button>
      </div>
      <p className="lt-hint">Shared phrases across the captions. Saved where prompt autocomplete finds them, so they are
        suggested whenever this LoRA's trigger is active.</p>
      {error && <div className="lt-error">{error}</div>}
      {data?.exists && (
        <div className="lt-terms">
          {[...(data.bigrams || []), ...(data.trigrams || [])]
            .sort((a, b) => b.doc_freq - a.doc_freq).slice(0, 24)
            .map(t => (
              <span key={t.term} className="fuk-badge fuk-badge--blue" title={`${t.doc_freq}/${data.captions_analyzed} captions`}>
                {t.term} · {Math.round((t.doc_freq / Math.max(1, data.captions_analyzed)) * 100)}%
              </span>
            ))}
        </div>
      )}
    </div>
  );
}

// ============================================================================
// Main
// ============================================================================

export default function LoraTrainingTab() {
  const [config, setConfig] = useState(null);
  const [projects, setProjects] = useState([]);
  const [projectPath, setProjectPath] = useLocalStorage('fuk_lora_training_project', '');
  const [project, setProject] = useState(null);      // GET /project
  const [settings, setSettings] = useState(null);
  const [saved, setSaved] = useState(null);
  const [saving, setSaving] = useState(false);
  const [view, setView] = useLocalStorage('fuk_lora_training_view', 'dataset');
  const [error, setError] = useState(null);
  const [preflight, setPreflight] = useState(null);
  const [job, setJob] = useState(null);
  const [log, setLog] = useState([]);
  const [refreshKey, setRefreshKey] = useState(0);
  // Train on the RunPod pod. Caption and annotate always run here (Ollama, and
  // they're quick); only the Train step follows this.
  const pod = usePod();
  const [runOnPod, setRunOnPod] = useLocalStorage('fuk_lora_training_run_on_pod', false);
  const remote = runOnPod && !!pod.connected;
  const logNext = useRef(0);
  const jobId = useRef(null);
  const lastStatus = useRef(null);
  const logRef = useRef(null);

  const refreshProjects = useCallback(async () => {
    try { setProjects((await api('/projects')).projects); } catch { /* shown elsewhere */ }
  }, []);

  useEffect(() => {
    api('/config').then(setConfig).catch(e => setError(e.message));
    refreshProjects();
  }, [refreshProjects]);

  const loadProject = useCallback(async (path) => {
    if (!path) { setProject(null); setSettings(null); return; }
    try {
      const p = await api(`/project${q(path)}`);
      setProject(p);
      setSettings(p.settings);
      setSaved(p.settings);
      setError(null);
    } catch (e) {
      setProject(null); setSettings(null);
      setError(e.message);
    }
  }, []);

  useEffect(() => { loadProject(projectPath); }, [projectPath, loadProject]);

  const dirty = useMemo(() => settings && saved && JSON.stringify(settings) !== JSON.stringify(saved), [settings, saved]);

  const runPreflight = useCallback(() => {
    if (!projectPath) return;
    api(`/preflight${q(projectPath)}${remote ? '&remote=true' : ''}`).then(setPreflight).catch(e => setPreflight({ errors: [e.message], warnings: [] }));
  }, [projectPath, remote]);
  useEffect(() => { if (project && !dirty) runPreflight(); }, [project, dirty, runPreflight]);

  const save = async () => {
    setSaving(true);
    try {
      const res = await api('/settings', { method: 'POST', body: { project: projectPath, settings } });
      setSettings(res.settings); setSaved(res.settings); setError(null);
      setRefreshKey(k => k + 1);
    } catch (e) { setError(e.message); }
    finally { setSaving(false); }
  };

  // ── Job status polling: fast while running, slow otherwise ──
  const running = job?.status === 'running';
  useEffect(() => {
    let cancelled = false;
    const tick = async () => {
      try {
        const res = await api(`/status?log_from=${logNext.current}`);
        if (cancelled) return;
        const j = res.job;
        if (j && j.id !== jobId.current) {
          jobId.current = j.id;
          logNext.current = 0;
          setLog([]);
          const full = await api('/status?log_from=0');
          if (cancelled || !full.job) return;
          setLog(full.job.log);
          logNext.current = full.job.log_next;
          setJob(full.job);
        } else if (j) {
          if (j.log.length) setLog(prev => [...prev, ...j.log].slice(-600));
          logNext.current = j.log_next;
          setJob(j);
        }
        // A job just finished: refresh what it changed.
        if (j && lastStatus.current === 'running' && j.status !== 'running') {
          setRefreshKey(k => k + 1);
          loadProject(projectPath);
          refreshProjects();
        }
        lastStatus.current = j?.status ?? null;
      } catch { /* server restarting; try again next tick */ }
    };
    tick();
    const id = setInterval(tick, running ? 2000 : 8000);
    return () => { cancelled = true; clearInterval(id); };
  }, [running, projectPath, loadProject, refreshProjects]);

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [log]);

  const start = async (path, body = {}) => {
    setError(null);
    try {
      const j = await api(path, { method: 'POST', body: { project: projectPath, ...body } });
      jobId.current = null;   // force a full log reload for the new job
      lastStatus.current = 'running';
      setJob(j);
    } catch (e) { setError(e.message); }
  };
  const stop = () => api('/stop', { method: 'POST' }).catch(e => setError(e.message));

  const jobHere = job && project && job.project === project.path;
  const locked = running && jobHere;
  const pct = job?.progress?.total ? Math.round((job.progress.done / job.progress.total) * 100) : 0;
  const control = saved?.control_training;
  const needsAnnotate = control && saved?.control_source !== 'folder';

  return (
    <div className="dataset-setup lt-root">
      {/* Left column: project + settings */}
      <div className="dataset-setup-col lt-left">
        <ProjectPicker
          config={config} projects={projects} current={projectPath}
          onOpen={p => setProjectPath(p)} onCreated={p => setProjectPath(p)}
          refreshProjects={refreshProjects}
        />
        {settings && (
          <SettingsPanel
            config={config} settings={settings} setSettings={setSettings}
            dirty={dirty} onSave={save} saving={saving} locked={locked}
            foreignBackend={project?.foreign_backend}
          />
        )}
      </div>

      {/* Right column: steps, job, grids */}
      <div className="dataset-setup-right">
        {error && <div className="lt-error">{error}</div>}
        {!project && <div className="fuk-card dataset-card lt-hint">Create or open a project to start.</div>}

        {project && (
          <>
            <div className="fuk-card dataset-card">
              <div className="lt-row lt-row--between">
                <div>
                  <span className="lt-title">{project.name}</span>
                  <span className="lt-hint lt-path">{project.path}</span>
                </div>
                {running && <button className="fuk-btn fuk-btn-cancel fuk-btn-sm" onClick={stop}>Stop {job.kind}</button>}
              </div>

              <div className="lt-steps">
                <div className="lt-step">
                  <span className="lt-step-n">1</span>
                  <div className="lt-step-body">
                    <b>Caption</b>
                    <span className="lt-hint">Ollama writes a .txt per image, prefixed with the trigger word.</span>
                  </div>
                  <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" disabled={running || dirty} onClick={() => start('/caption')}>Caption</button>
                </div>
                {control && (
                  <div className="lt-step">
                    <span className="lt-step-n">2</span>
                    <div className="lt-step-body">
                      <b>Control images</b>
                      <span className="lt-hint">{needsAnnotate ? `${config?.annotators?.[saved.annotator]?.label || saved.annotator} detector → control/` : `From ${saved.control_dir}`}</span>
                    </div>
                    {needsAnnotate && (
                      <>
                        <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" disabled={running || dirty} onClick={() => start('/annotate')}>Annotate</button>
                        <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" disabled={running || dirty} onClick={() => start('/annotate', { overwrite: true })}>Redo all</button>
                      </>
                    )}
                  </div>
                )}
                <div className="lt-step">
                  <span className="lt-step-n">{control ? 3 : 2}</span>
                  <div className="lt-step-body">
                    <b>Train</b>
                    <span className="lt-hint">
                      {remote
                        ? "Runs on the RunPod pod, which fetches any weights it lacks. Checkpoints come back here as they're saved; this machine stays free."
                        : "Evicts FUK's loaded models; generation is blocked until training ends."}
                    </span>
                  </div>
                  <label
                    className={`fuk-pod-toggle ${pod.connected ? '' : 'is-disabled'}`}
                    title={pod.connected
                      ? 'Train on the RunPod pod: the project goes up, checkpoints come back to your LoRA folder'
                      : 'No pod connected — connect one in Utilities → Pod'}
                  >
                    <input type="checkbox" checked={remote} disabled={running || !pod.connected}
                      onChange={e => setRunOnPod(e.target.checked)} />
                    Run on pod
                  </label>
                  <button className="fuk-btn fuk-btn-primary fuk-btn-sm"
                    disabled={running || dirty || (preflight?.errors?.length > 0)} onClick={() => start('/train', { remote })}>
                    {remote ? 'Train on Pod' : 'Train'}
                  </button>
                </div>
              </div>

              {dirty && <div className="lt-warn">Save settings before running a step.</div>}
              {preflight?.errors?.length > 0 && !dirty && (
                <div className="lt-error">{preflight.errors.map((e, i) => <div key={i}>{e}</div>)}</div>
              )}
              {preflight?.warnings?.length > 0 && !dirty && (
                <div className="lt-warn">{preflight.warnings.map((w, i) => <div key={i}>{w}</div>)}</div>
              )}
            </div>

            {job && (
              <div className="fuk-card dataset-card">
                <div className="lt-row lt-row--between">
                  <span>
                    <b>{job.kind}</b> · {job.project_name} ·{' '}
                    <span className={`lt-status lt-status--${job.status}`}>{job.status}</span>
                    {job.remote && <span className="lt-hint"> on pod</span>}
                    {job.reattached && <span className="lt-hint"> (reattached after restart)</span>}
                  </span>
                  <span className="lt-hint">{job.started_at?.replace('T', ' ')}</span>
                </div>
                <div className="lt-detail">{job.detail}</div>
                {job.progress?.total > 0 && (
                  <div className="lt-progress"><div style={{ width: `${pct}%` }} /></div>
                )}
                {job.kind === 'train' && <LossChart points={job.loss} />}
                <pre className="lt-log" ref={logRef}>{log.join('\n')}{job.bar && running ? `\n${job.bar}` : ''}</pre>
              </div>
            )}

            <OutputsPanel project={project.path} outputs={project.outputs} settings={saved || {}}
              onRegistered={() => loadProject(projectPath)} />
            <AnalysisPanel project={project.path} refreshKey={refreshKey} />

            <div className="fuk-card dataset-card">
              <div className="lt-seg">
                <button className={`fuk-btn fuk-btn-sm ${view === 'dataset' ? 'fuk-btn-primary' : 'fuk-btn-secondary'}`} onClick={() => setView('dataset')}>Dataset</button>
                {control && (
                  <button className={`fuk-btn fuk-btn-sm ${view === 'control' ? 'fuk-btn-primary' : 'fuk-btn-secondary'}`} onClick={() => setView('control')}>Control images</button>
                )}
              </div>
              {view === 'control' && control
                ? <ControlGrid project={project.path} refreshKey={refreshKey} />
                : <DatasetGrid project={project.path} refreshKey={refreshKey} locked={locked}
                    onChanged={() => { refreshProjects(); runPreflight(); }} />}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
