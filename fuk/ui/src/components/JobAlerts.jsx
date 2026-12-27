/**
 * JobAlerts
 * A message and a sound when a job this window started finishes or fails,
 * whichever tab is open. Cancelled jobs stay quiet.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { X } from './Icons';
import { SLOT_NAMES, SoundToggle } from './JobStrip';
import { useJobs } from '../hooks/useJobs';
import { useRuns } from '../hooks/useRuns';
import { batchItem, startedHere, wasSeen } from '../utils/jobRegistry';
import { armJobSound, playJobSound } from '../utils/jobSound';
import { formatTime } from '../utils/helpers';

const SHOW_MS = 8000;

const tabFor = (type) => {
  if (type === 'image' || type === 'video') return type;
  if (type === 'dataset' || type === 'training' || type === 'threed_reconstruct') return 'utilities';
  if (type.startsWith('preprocess')) return 'preprocess';
  if (type.startsWith('layers')) return 'layers';
  if (type.startsWith('export')) return 'export';
  return 'postprocess';
};

export default function JobAlerts({ setActiveTab }) {
  const jobs = useJobs();
  const { list, openJob } = useRuns();
  const [alerts, setAlerts] = useState([]);
  const handledRef = useRef(null);    // ids already dealt with; null until the first poll

  useEffect(() => armJobSound(), []);

  const dismiss = useCallback((id) => setAlerts(prev => prev.filter(a => a.id !== id)), []);
  const show = useCallback((alert) => {
    setAlerts(prev => [...prev.filter(a => a.id !== alert.id), alert].slice(-4));
    if (!alert.failed) setTimeout(() => dismiss(alert.id), SHOW_MS);
  }, [dismiss]);

  useEffect(() => {
    if (!jobs.loaded) return;
    if (handledRef.current === null) {
      handledRef.current = new Set(jobs.recent.map(j => j.id));   // ended before this page opened
      return;
    }
    for (const job of jobs.recent) {
      if (handledRef.current.has(job.id)) continue;
      handledRef.current.add(job.id);
      const failed = job.status === 'failed';
      if (!failed && job.status !== 'complete') continue;
      if (!startedHere(job.id) && !['dataset', 'training'].includes(job.type)) continue;
      const batch = batchItem(job.id);
      const inBatch = batch && batch.total > 1;
      if (inBatch && !failed && batch.index < batch.total - 1) continue;

      playJobSound(failed ? 'failed' : 'complete');
      if (wasSeen(job.id)) continue;
      const seconds = inBatch
        ? Math.floor((job.ended_at + jobs.offset) - batch.startedAt / 1000)
        : Math.floor(job.ended_at - job.started_at);
      const what = inBatch
        ? `${job.label}, ${failed ? `item ${batch.index + 1}` : 'batch'} of ${batch.total}`
        : job.label;
      show({
        id: job.id, job, failed, slot: job.slot,
        title: `${SLOT_NAMES[job.slot]}: ${what} ${failed ? 'failed' : 'done'}`,
        detail: failed ? (job.error || 'Unknown error') : formatTime(Math.max(0, seconds)),
      });
    }
  }, [jobs, show]);

  useEffect(() => {
    const onStopped = (e) => {
      const { type, done, total, error } = e.detail;
      playJobSound('failed');
      show({ id: `batch-${Date.now()}`, failed: true, type, title: `Batch stopped after ${done} of ${total}`, detail: error });
    };
    window.addEventListener('fuk-batch-stopped', onStopped);
    return () => window.removeEventListener('fuk-batch-stopped', onStopped);
  }, [show]);

  if (!alerts.length) return null;

  const open = (alert) => {
    dismiss(alert.id);
    const type = alert.job?.type || alert.type;
    if (alert.failed && alert.job && !['dataset', 'training'].includes(type)) {
      openJob({ ...alert.job, startedAt: (alert.job.started_at + jobs.offset) * 1000 });
    } else {
      setActiveTab(tabFor(type));
    }
  };
  // The tab shows a result only in the shot it was made for.
  const shotOf = (alert) => {
    const run = alert.job && list.find(r => r.generationId === alert.job.id);
    return run?.meta?.shot ? run.meta.shot.replace(/\.json$/, '') : null;
  };

  return (
    <div className="fuk-job-alerts" role="status">
      {alerts.map(alert => (
        <div key={alert.id} className={`fuk-job-alert ${alert.failed ? 'is-failed' : ''}`}>
          <div className="fuk-job-alert-head">
            <span className="fuk-job-alert-title">{alert.title}</span>
            <SoundToggle />
            <button type="button" className="fuk-job-x" onClick={() => dismiss(alert.id)} title="Dismiss"><X /></button>
          </div>
          <div className="fuk-job-alert-detail">{alert.detail}</div>
          <div className="fuk-job-alert-foot">
            <span className="fuk-job-alert-shot">{shotOf(alert)}</span>
            <button type="button" className="fuk-btn fuk-btn-secondary fuk-btn-compact" onClick={() => open(alert)}>
              {alert.failed && alert.job ? 'Details' : 'Open'}
            </button>
          </div>
        </div>
      ))}
    </div>
  );
}
