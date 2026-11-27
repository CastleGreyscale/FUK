/**
 * Pod Panel — Utilities → Pod
 *
 * The RunPod pod this FUK can send jobs to. Once connected, the "Run on pod"
 * checkbox on the Video and Post-Processors tabs sends that job there: inputs
 * go up, progress shows in the normal bar, results land in this project.
 *
 *   Status   Connection, GPU, what the pod is busy with, image build.
 *   RunPod   Start / Stop through the RunPod API, live cost, idle auto-stop,
 *            and the one-time template with ports, keys and env set right.
 *   Connect  IP + port from RunPod's "SSH over exposed TCP". Connecting also
 *            pushes your configs if they changed (it restarts FUK on the pod).
 *   Key      A pod-only SSH key this FUK uses. Its public half goes in the
 *            pod template, so connecting needs no ssh-agent or passphrase.
 *
 * Shares mm-* styling with the Models panel.
 */

import { useState, useEffect, useCallback } from 'react';
import { CheckCircle, AlertCircle, Loader2, RefreshCw, Link } from '../components/Icons';
import { usePod, refreshPod } from '../hooks/usePod';
import { useLocalStorage } from '../hooks/useLocalStorage';
import PrefetchInput from '../components/PrefetchInput';

async function postJson(url, body) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || res.statusText);
  return data;
}

function StatusCard({ pod }) {
  const gpu = pod.gpu;
  const memPct = gpu ? Math.round((gpu.mem_used_mb / gpu.mem_total_mb) * 100) : 0;
  return (
    <div className="fuk-card mm-card">
      <span className="fuk-label">Status</span>
      <div className="mm-sub mm-sub--card">
        <span className={`mm-dot ${pod.connected ? 'mm-dot--ok' : 'mm-dot--bad'}`} />
        {pod.loading ? 'Checking…'
          : pod.connected ? `Connected to ${pod.pod.POD_IP}:${pod.pod.POD_PORT}`
          : pod.configured ? `Not reachable — last pod was ${pod.pod?.POD_IP}:${pod.pod?.POD_PORT}`
          : 'No pod connected'}
      </div>
      {pod.error && <div className="mm-error"><AlertCircle className="fuk-icon--sm" /> {pod.error}</div>}
      {pod.connected && (
        <>
          {gpu && (
            <div className="mm-sub">
              {gpu.name} · {(gpu.mem_used_mb / 1024).toFixed(1)} / {(gpu.mem_total_mb / 1024).toFixed(0)} GB
              {' '}({memPct}%) · GPU {gpu.util}%
            </div>
          )}
          <div className="mm-sub">
            Image build: <code>{pod.health?.git_sha || 'unknown'}</code>
            {pod.busy?.length ? ` · busy with ${pod.busy.join(' and ')}` : ' · idle'}
          </div>
          {(pod.prefetch?.running || pod.prefetch?.error) && (
            <div className={pod.prefetch.error ? 'mm-error' : 'mm-sub'}>
              {pod.prefetch.running && <Loader2 className="fuk-icon--sm mm-spin" />}
              Preparing models: {pod.prefetch.error || pod.prefetch.detail}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function fmtDuration(sec) {
  if (sec == null) return '—';
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return h ? `${h}h ${m}m` : `${m}m`;
}

const splitList = (text, sep) => String(text || '').split(sep).map(x => x.trim()).filter(Boolean);

function RunPodCard({ pod }) {
  const [settings, setSettings] = useState(null);
  const [apiKey, setApiKey] = useState('');
  const [gpuText, setGpuText] = useState('');
  const [dcText, setDcText] = useState('');
  const [busy, setBusy] = useState(null);
  const [message, setMessage] = useState(null);
  const [error, setError] = useState(null);
  const [showSettings, setShowSettings] = useState(false);

  const load = useCallback(async () => {
    const s = await fetch('/api/pod/runpod/settings').then(r => r.json());
    setSettings(s);
    setGpuText((s.gpu_types || []).join('\n'));
    setDcText((s.data_center_ids || []).join(', '));
    if (!s.api_key_set || !s.template_id) setShowSettings(true);
  }, []);
  useEffect(() => { load(); }, [load]);

  const run = async (kind, fn) => {
    setBusy(kind); setError(null); setMessage(null);
    try {
      const m = await fn();
      if (m) setMessage(m);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(null);
      refreshPod();
    }
  };

  const save = () => run('save', async () => {
    const body = {
      image: settings.image,
      registry_name: settings.registry_name,
      gpu_types: splitList(gpuText, '\n'),
      data_center_ids: splitList(dcText, ','),
      network_volume_id: settings.network_volume_id || '',
      disk_gb: parseInt(settings.disk_gb, 10) || 150,
      prefetch: settings.prefetch,
      personal_public_key: settings.personal_public_key || '',
      idle_minutes: parseInt(settings.idle_minutes, 10) || 0,
      pod_idle_minutes: parseInt(settings.pod_idle_minutes, 10) || 0,
    };
    if (apiKey) body.api_key = apiKey.trim();
    setSettings(await postJson('/api/pod/runpod/settings', body));
    setApiKey('');
    return 'Saved.';
  });

  const template = () => run('template', async () => {
    const r = await postJson('/api/pod/runpod/template');
    await load();
    return `Template ${r.template_id} created.${r.note ? ' ' + r.note : ''}`;
  });

  const start = () => run('start', async () => {
    await postJson('/api/pod/start');
    return null;
  });

  const stop = (force) => run('stop', async () => {
    if (force && !window.confirm('Force-stop the pod? Anything not yet brought back is lost.')) return null;
    const r = await postJson('/api/pod/stop', { force });
    const cost = r.session_cost != null ? ` — about $${r.session_cost.toFixed(2)} this session` : '';
    return `Pod terminated${cost}.`;
  });

  if (!settings) return null;
  const st = pod.start || {};
  const starting = ['deploying', 'starting', 'connecting'].includes(st.stage);
  const bill = pod.billing;
  const set = (k) => (e) => setSettings({ ...settings, [k]: e.target.value });
  const row = { display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center' };

  return (
    <div className="fuk-card mm-card">
      <span className="fuk-label">RunPod</span>
      <div className="mm-sub mm-sub--card">
        Start and stop pods from here. Stop waits until every pod job is back in your project.
      </div>

      <div style={row}>
        <button className="fuk-btn fuk-btn-primary fuk-btn-sm" onClick={start}
                disabled={!!busy || starting || !!bill || !settings.api_key_set || !settings.template_id}>
          {starting && <Loader2 className="fuk-icon--sm mm-spin" />}
          {starting ? 'Starting…' : 'Start pod'}
        </button>
        <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={() => stop(false)}
                disabled={!!busy || !bill}>
          Stop pod
        </button>
        {bill && (
          <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={() => stop(true)}
                  disabled={!!busy} title="Terminate even with jobs running or results not yet back">
            Force stop
          </button>
        )}
        <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={() => setShowSettings(v => !v)}>
          {showSettings ? 'Hide settings' : 'Settings'}
        </button>
      </div>

      {(starting || st.stage === 'failed' || st.stage === 'ready') && (
        <div className={st.error ? 'mm-error' : 'mm-sub'}>
          {st.error && <AlertCircle className="fuk-icon--sm" />}
          {st.stage}: {st.error || st.detail}
        </div>
      )}

      {bill && (
        <div className="mm-sub">
          {bill.gpu} · ${Number(bill.rate || 0).toFixed(2)}/hr ·{' '}
          <b>${Number(bill.cost_so_far || 0).toFixed(2)}</b> so far · idle {fmtDuration(bill.idle_seconds)}
          {bill.idle_limit_seconds
            ? ` (auto-stop at ${fmtDuration(bill.idle_limit_seconds)})`
            : ' (auto-stop off)'}
        </div>
      )}

      {message && <div className="mm-sub"><CheckCircle className="fuk-icon--sm" /> {message}</div>}
      {error && <div className="mm-error"><AlertCircle className="fuk-icon--sm" /> {error}</div>}

      {showSettings && (
        <div style={{ display: 'grid', gridTemplateColumns: '11rem 1fr', gap: '0.4rem 0.75rem',
                      alignItems: 'center', marginTop: '0.5rem' }}>
          <span className="mm-sub">API key</span>
          <input className="fuk-input" type="password" value={apiKey} onChange={e => setApiKey(e.target.value)}
                 placeholder={settings.api_key_set
                   ? `set (${settings.api_key_hint || 'hidden'}) — leave blank to keep`
                   : 'RunPod → Settings → API Keys'} />
          <span className="mm-sub">Image</span>
          <input className="fuk-input" value={settings.image} onChange={set('image')} />
          <span className="mm-sub">Registry credential</span>
          <input className="fuk-input" value={settings.registry_name} onChange={set('registry_name')}
                 title="Name of your Container Registry Auth entry on RunPod" />
          <span className="mm-sub">GPUs, in order</span>
          <textarea className="fuk-input" rows={3} value={gpuText} onChange={e => setGpuText(e.target.value)}
                    title="RunPod GPU type ids, one per line; the first with capacity is used" />
          <span className="mm-sub">Datacenters</span>
          <input className="fuk-input" placeholder="any — or e.g. US-GA-2, US-CA-2"
                 value={dcText} onChange={e => setDcText(e.target.value)} />
          <span className="mm-sub">Network volume id</span>
          <input className="fuk-input" placeholder="none — weights download each session"
                 value={settings.network_volume_id} onChange={set('network_volume_id')} />
          <span className="mm-sub">Disk (GB)</span>
          <input className="fuk-input" value={settings.disk_gb} onChange={set('disk_gb')} />
          <span className="mm-sub">Prefetch</span>
          <PrefetchInput value={settings.prefetch}
                         onChange={v => setSettings(st => ({ ...st, prefetch: v }))}
                         placeholder="start typing a model, e.g. minimax"
                         title="Models, <model>:loras and tool:<key>, space-separated. Fetched to the pod on every connect." />
          <span className="mm-sub">Your SSH key (optional)</span>
          <input className="fuk-input" placeholder="your ~/.ssh/id_ed25519.pub line, for fukpod"
                 value={settings.personal_public_key} onChange={set('personal_public_key')} />
          <span className="mm-sub">Auto-stop idle (min)</span>
          <input className="fuk-input" value={settings.idle_minutes} onChange={set('idle_minutes')}
                 title="This FUK stops the pod after this long with no pod jobs. 0 = never." />
          <span className="mm-sub">Pod safety net (min)</span>
          <input className="fuk-input" value={settings.pod_idle_minutes} onChange={set('pod_idle_minutes')}
                 title="The pod terminates itself after this long with no connection and nothing left to collect. 0 = never." />
          <span />
          <div style={row}>
            <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={save} disabled={!!busy}>
              Save settings
            </button>
            <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={template}
                    disabled={!!busy || !settings.api_key_set}
                    title="Create the pod template on RunPod with ports, keys and env set correctly">
              {busy === 'template' && <Loader2 className="fuk-icon--sm mm-spin" />}
              {settings.template_id ? `Recreate template (${settings.template_id})` : 'Create template'}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function ConnectCard({ pod }) {
  const [saved, setSaved] = useLocalStorage('fuk_pod_connect', { ip: '', port: '' });
  const [ip, setIp] = useState(saved.ip);
  const [port, setPort] = useState(saved.port);
  const [busy, setBusy] = useState(null);       // 'connect' | 'sync' | null
  const [message, setMessage] = useState(null);
  const [error, setError] = useState(null);

  // Prefill from the last pod the server knows about (fukpod connect / Start).
  useEffect(() => {
    if (!ip && pod.pod?.POD_IP) setIp(pod.pod.POD_IP);
    if (!port && pod.pod?.POD_PORT) setPort(pod.pod.POD_PORT);
  }, [pod.pod?.POD_IP, pod.pod?.POD_PORT]);   // eslint-disable-line react-hooks/exhaustive-deps

  const run = useCallback(async (kind, fn) => {
    setBusy(kind); setError(null); setMessage(null);
    try {
      setMessage(await fn());
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(null);
      refreshPod();
    }
  }, []);

  const connect = () => run('connect', async () => {
    setSaved({ ip: ip.trim(), port: String(port).trim() });
    await postJson('/api/pod/connect', { ip: ip.trim(), port: parseInt(port, 10) });
    return 'Connected. Configs are in sync.';
  });

  const sync = () => run('sync', async () => {
    const r = await postJson('/api/pod/sync', { force: true });
    return r.result === 'synced' ? 'Configs pushed; FUK on the pod restarted.' : 'Already in sync.';
  });

  return (
    <div className="fuk-card mm-card">
      <span className="fuk-label">Connect manually</span>
      <div className="mm-sub mm-sub--card">
        From the pod&apos;s Connect panel on RunPod, under <b>SSH over exposed TCP</b>:
        the IP and the port after <code>-p</code>.
      </div>
      <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', flexWrap: 'wrap' }}>
        <input className="fuk-input" placeholder="IP, e.g. 205.196.17.146" value={ip}
               onChange={e => setIp(e.target.value)} style={{ width: '14rem' }} />
        <input className="fuk-input" placeholder="Port" value={port}
               onChange={e => setPort(e.target.value)} style={{ width: '6rem' }} />
        <button className="fuk-btn fuk-btn-primary fuk-btn-sm" onClick={connect}
                disabled={!!busy || !ip || !port}>
          {busy === 'connect' ? <Loader2 className="fuk-icon--sm mm-spin" /> : <Link className="fuk-icon--sm" />}
          {busy === 'connect' ? 'Connecting…' : 'Connect'}
        </button>
        <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={sync}
                disabled={!!busy || !pod.connected}
                title="Push configs, tags and seeds to the pod and restart FUK there">
          {busy === 'sync' ? <Loader2 className="fuk-icon--sm mm-spin" /> : <RefreshCw className="fuk-icon--sm" />}
          Push configs
        </button>
      </div>
      {busy === 'connect' && (
        <div className="mm-sub">Opening SSH, then pushing configs if they changed — up to a minute
          when FUK on the pod has to restart.</div>
      )}
      {message && <div className="mm-sub"><CheckCircle className="fuk-icon--sm" /> {message}</div>}
      {error && <div className="mm-error"><AlertCircle className="fuk-icon--sm" /> {error}</div>}
    </div>
  );
}

function KeyCard({ pod }) {
  const [key, setKey] = useState(pod.key_pub);
  const [copied, setCopied] = useState(false);

  useEffect(() => { if (pod.key_pub) setKey(pod.key_pub); }, [pod.key_pub]);

  const show = async () => {
    const r = await fetch('/api/pod/key').then(res => res.json());
    setKey(r.public_key);
  };
  const copy = async () => {
    await navigator.clipboard.writeText(key);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="fuk-card mm-card">
      <span className="fuk-label">Pod key</span>
      <div className="mm-sub mm-sub--card">
        FUK connects with its own SSH key, so no passphrase or ssh-agent is needed. Put this
        line in your RunPod template as the env var <code>SSH_PUBLIC_KEY</code> (keep your
        personal key in <code>PUBLIC_KEY</code> for <code>fukpod</code>).
      </div>
      {key ? (
        <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
          <code style={{ flex: 1, overflowX: 'auto', whiteSpace: 'nowrap', fontSize: '0.75rem' }}>{key}</code>
          <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={copy}>
            {copied ? 'Copied' : 'Copy'}
          </button>
        </div>
      ) : (
        <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={show}>Create / show key</button>
      )}
    </div>
  );
}

export default function PodPanel() {
  const pod = usePod();
  return (
    <div className="mm-panel">
      <div className="mm-header">
        <div>
          <span className="fuk-label">RunPod pod</span>
          <div className="mm-sub">
            Connect a pod, then tick <b>Run on pod</b> on the Video or Post-Processors tab.
            Inputs go up and results come back into the open project automatically.
          </div>
        </div>
        <button className="fuk-btn fuk-btn-secondary fuk-btn-sm" onClick={refreshPod}>
          <RefreshCw className="fuk-icon--sm" /> Refresh
        </button>
      </div>
      <StatusCard pod={pod} />
      <RunPodCard pod={pod} />
      <ConnectCard pod={pod} />
      <KeyCard pod={pod} />
    </div>
  );
}
