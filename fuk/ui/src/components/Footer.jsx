/**
 * Footer Component
 * Contains progress bar, tabs, and action buttons
 */

import { useState, useEffect, useCallback } from 'react';
import TabButton from './TabButton';
import JobStrip, { SLOT_NAMES } from './JobStrip';
import { useJobs, refreshJobs } from '../hooks/useJobs';
import { Camera, Film, Pipeline, Enhance, Save, FukMonogram, Loader2, X, Layers, Wrench, Trash2, RefreshCw, SequenceIcon } from './Icons';

export default function Footer({
  activeTab,
  setActiveTab,
  generating,
  progress,
  elapsedSeconds,
  onGenerate,
  onCancel,
  canGenerate,
  generateLabel = 'Generate',
  generatingLabel = 'Generating...',
  batchCount,
  onBatchCountChange,
  // { checked, onChange, connected } — shown only on tabs whose job can run on
  // the RunPod pod. Disabled (not hidden) while no pod is connected, so the
  // option stays discoverable.
  podToggle,
  // { checked, onChange } — live diffusion preview in the generation modal.
  // Shown only on tabs whose generator can decode mid-denoise previews.
  previewToggle,
}) {
  const [batchInput, setBatchInput] = useState(String(batchCount ?? 1));
  useEffect(() => { setBatchInput(String(batchCount ?? 1)); }, [batchCount]);

  const [evicting, setEvicting] = useState(false);
  const [restarting, setRestarting] = useState(false);

  // The slot this tab's next job would use, and what is in it already. A job
  // that is over or cancelled is on its way out: the server waits for it.
  const jobs = useJobs();
  const slot = podToggle?.checked && podToggle?.connected ? 'pod' : 'local';
  const holder = jobs.slots[slot];
  const blocker = !generating && holder && ['queued', 'running', null].includes(holder.status) ? holder : null;

  const handleEvict = useCallback(async () => {
    setEvicting(true);
    try {
      await fetch('/api/system/evict', { method: 'POST' });
      refreshJobs();
    } finally {
      setEvicting(false);
    }
  }, []);

  const handleRestart = useCallback(async () => {
    const lost = ['pod', 'local'].map(s => jobs.slots[s]).filter(Boolean)
      .map(j => `${SLOT_NAMES[j.slot]}: ${j.label}`);
    if (lost.length && !window.confirm(
      `Restarting the server ends what is running here:\n\n${lost.join('\n')}\n\nRestart anyway?`)) return;
    setRestarting(true);
    try {
      await fetch('/api/system/restart', { method: 'POST' });
    } catch (_) {}
    // Poll until server is back, then reload
    const poll = async () => {
      try {
        const r = await fetch('/api/config/models');
        if (r.ok) { window.location.reload(); return; }
      } catch (_) {}
      setTimeout(poll, 1000);
    };
    setTimeout(poll, 1500);
  }, [jobs]);

  const commitBatch = (raw) => {
    const parsed = Math.max(1, Math.min(50, parseInt(raw) || 1));
    setBatchInput(String(parsed));
    onBatchCountChange?.(parsed);
  };

  return (
    <>
    <JobStrip setActiveTab={setActiveTab} />
    <div className="fuk-footer">

      {/* System buttons - Left */}
      <div className="fuk-footer-system">
        <button
          onClick={handleEvict}
          disabled={evicting || restarting || !!jobs.slots.local}
          className="fuk-btn fuk-btn-secondary fuk-btn-compact"
          title={jobs.slots.local ? 'A local job is using the models' : 'Evict all models from VRAM'}
        >
          {evicting
            ? <Loader2 className="animate-spin" />
            : <Trash2 />}
          Evict
        </button>
        <button
          onClick={handleRestart}
          disabled={evicting || restarting}
          className="fuk-btn fuk-btn-secondary fuk-btn-compact"
          title="Restart the server"
        >
          {restarting
            ? <Loader2 className="animate-spin" />
            : <RefreshCw />}
          {restarting ? 'Restarting...' : 'Restart'}
        </button>
      </div>

      {/* Tabs - Center */}
      <div className="fuk-footer-center">
        <div className="fuk-tabs">
          <TabButton active={activeTab === 'utilities'} onClick={() => setActiveTab('utilities')} icon={<Wrench />} label="Utilities" />
          <TabButton active={activeTab === 'storyboard'} onClick={() => setActiveTab('storyboard')} icon={<SequenceIcon />} label="Storyboard" />
          <TabButton active={activeTab === 'preprocess'} onClick={() => setActiveTab('preprocess')} icon={<Pipeline />} label="Pre-Processors" />
          <TabButton active={activeTab === 'image'} onClick={() => setActiveTab('image')} icon={<Camera />} label="Image" />
          <TabButton active={activeTab === 'video'} onClick={() => setActiveTab('video')} icon={<Film />} label="Video" />
          <TabButton active={activeTab === 'postprocess'} onClick={() => setActiveTab('postprocess')} icon={<Enhance />} label="Post-Processors" />
          <TabButton active={activeTab === 'layers'} onClick={() => setActiveTab('layers')} icon={<Layers />} label="Layers" />
          <TabButton active={activeTab === 'export'} onClick={() => setActiveTab('export')} icon={<Save />} label="Exports" />
        </div>
      </div>

      {/* Buttons - Right */}
      <div className="fuk-footer-right">
        {/* Batch Count */}
        {onBatchCountChange && (
          <div className="fuk-batch-counter">
            <span className="fuk-batch-multiplier">×</span>
            <input
              type="number"
              min="1"
              max="50"
              value={batchInput}
              onChange={e => setBatchInput(e.target.value)}
              onBlur={e => commitBatch(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && commitBatch(e.target.value)}
              className="fuk-input fuk-batch-input"
              title="Batch count"
            />
          </div>
        )}
        {previewToggle && (
          <label
            className="fuk-pod-toggle"
            title="Decode a few mid-denoise previews (~25/50/75%) and show the image forming in the generation window. Costs a little time per preview."
          >
            <input
              type="checkbox"
              checked={!!previewToggle.checked}
              onChange={e => previewToggle.onChange(e.target.checked)}
            />
            Diffusion preview
          </label>
        )}
        {podToggle && (
          <label
            className={`fuk-pod-toggle ${podToggle.connected ? '' : 'is-disabled'}`}
            title={podToggle.connected
              ? 'Send this job to the RunPod pod: inputs go up, results come back to this project'
              : 'No pod connected — connect one in Utilities → Pod'}
          >
            <input
              type="checkbox"
              checked={!!podToggle.checked && !!podToggle.connected}
              disabled={!podToggle.connected}
              onChange={e => podToggle.onChange(e.target.checked)}
            />
            Run on pod
          </label>
        )}
        <button
          onClick={onGenerate}
          disabled={generating || !canGenerate || !!blocker}
          title={blocker ? `${slot === 'pod' ? 'The pod' : 'This machine'} is busy: ${blocker.label}` : undefined}
          className={`fuk-btn fuk-btn-primary ${generating ? 'fuk-btn-generating' : ''}`}
        >
          {generating ? (
            <>
              <Loader2 className="animate-spin" />
              {generatingLabel}
            </>
          ) : (
            <>
              <FukMonogram />
              {generateLabel}
            </>
          )}
        </button>

        {generating && (
          <button onClick={onCancel} className="fuk-btn fuk-btn-secondary fuk-btn-cancel">
            <X />
            Cancel
          </button>
        )}
      </div>
    </div>
    </>
  );
}