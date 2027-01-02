/**
 * JobStrip
 * The jobs running on the pod and on this machine, above the footer on every
 * tab. Click one to open its popup. A job that ends while you are elsewhere
 * stays as a link to its result, until you open or dismiss it. With neither,
 * nothing is shown.
 */

import { useEffect, useState } from 'react';
import { X, SpeakerOn, SpeakerOff, CheckCircle, AlertCircle } from './Icons';
import { useJobs, jobElapsed } from '../hooks/useJobs';
import { useRuns } from '../hooks/useRuns';
import { openResult, tabFor, TAB_LABELS } from '../hooks/useOpenResult';
import { batchItem, isUtilityJob, noteOpened, useUnopened } from '../utils/jobRegistry';
import { parseProjectFilename } from '../utils/projectManager';
import { useJobSound } from '../utils/jobSound';
import { formatTime } from '../utils/helpers';

export const SLOT_NAMES = { pod: 'Pod', local: 'Local' };

const MAX_FINISHED = 3;
// A single call in the server, with no job record to show or cancel.
const PLAIN_TYPES = new Set(['photocraft_depth']);

function JobCell({ job, jobs, setActiveTab }) {
  const { list, openJob, cancelJob } = useRuns();
  const [, redraw] = useState(0);
  useEffect(() => {
    const id = setInterval(() => redraw(n => n + 1), 1000);
    return () => clearInterval(id);
  }, []);

  const run = list.find(r => r.generationId === job.id);
  const batch = run && run.batch.total > 1 ? `${run.batch.index + 1} of ${run.batch.total}` : null;
  const plain = PLAIN_TYPES.has(job.type);
  // These have their own page in Utilities, with their own stop button.
  const utility = isUtilityJob(job.type);
  const stopping = job.status === 'cancelled';
  const percent = Math.round((job.progress || 0) * 100);
  const phase = stopping ? 'cancelling…' : (job.phase || '').replace(/^pod: /, '');

  const open = () => {
    if (utility) setActiveTab?.('utilities');
    else openJob({ ...job, startedAt: (job.started_at + jobs.offset) * 1000 });
  };
  const cancel = () => {
    if (job.slot === 'pod' && !window.confirm(`Cancel the ${job.label.toLowerCase()} on the pod?`)) return;
    cancelJob(job);
  };

  return (
    <div className={`fuk-job ${stopping ? 'is-stopping' : ''}`}>
      <button type="button" className="fuk-job-open" onClick={open} disabled={plain}
              title={utility ? 'Open Utilities' : 'Show progress and console'}>
        <span className={`fuk-job-slot fuk-job-slot--${job.slot}`}>{SLOT_NAMES[job.slot]}</span>
        <span className="fuk-job-label">{job.label}{batch && ` ${batch}`}</span>
        <span className="fuk-job-phase">{phase}</span>
        <span className="fuk-job-steps">
          {job.total_steps > 0 && `${job.current_step ?? 0}/${job.total_steps}`}
        </span>
        <span className="fuk-job-bar"><span style={{ width: `${percent}%` }} /></span>
        <span className="fuk-job-percent">{percent > 0 ? `${percent}%` : ''}</span>
        <span className="fuk-job-time">{formatTime(jobElapsed(job, jobs))}</span>
      </button>
      {!plain && !utility && (
        <button type="button" className="fuk-job-x" onClick={cancel} disabled={stopping} title="Cancel this job">
          <X />
        </button>
      )}
    </div>
  );
}

function FinishedCell({ job, jobs }) {
  const { openJob } = useRuns();
  const failed = job.status === 'failed';
  const batch = batchItem(job.id);
  const inBatch = batch && batch.total > 1;
  const shot = job.shot && (parseProjectFilename(job.shot)?.shotNumber || job.shot.replace(/\.json$/, ''));
  const tab = tabFor(job.type);
  const where = [tab !== 'utilities' && shot && `shot ${shot}`, TAB_LABELS[tab]]
    .filter(Boolean).join(', ');
  const seconds = inBatch
    ? job.ended_at + jobs.offset - batch.startedAt / 1000
    : job.ended_at - job.started_at;

  const open = () => {
    if (!failed || isUtilityJob(job.type)) openResult(job);
    else openJob({ ...job, startedAt: (job.started_at + jobs.offset) * 1000 });
  };

  return (
    <div className={`fuk-job ${failed ? 'is-failed' : 'is-done'}`}>
      <button type="button" className="fuk-job-open" onClick={open}
              title={failed ? (job.error || 'Show what went wrong') : `Open ${where}`}>
        <span className={`fuk-job-slot fuk-job-slot--${job.slot}`}>{SLOT_NAMES[job.slot]}</span>
        <span className="fuk-job-label">{job.label}{inBatch && ` ×${batch.total}`}</span>
        <span className="fuk-job-link">{failed ? 'Failed: show details' : `Open result: ${where}`}</span>
        <span className="fuk-job-percent">{failed ? <AlertCircle /> : <CheckCircle />}</span>
        <span className="fuk-job-time">{formatTime(Math.max(0, Math.floor(seconds)))}</span>
      </button>
      <button type="button" className="fuk-job-x" onClick={() => noteOpened(job.id)} title="Dismiss">
        <X />
      </button>
    </div>
  );
}

export function SoundToggle() {
  const [on, setOn] = useJobSound();
  return (
    <button type="button" className="fuk-job-sound" onClick={() => setOn(!on)}
            title={on ? 'Sound when a job ends: on' : 'Sound when a job ends: off'}>
      {on ? <SpeakerOn /> : <SpeakerOff />}
    </button>
  );
}

export default function JobStrip({ setActiveTab }) {
  const jobs = useJobs();
  const running = ['pod', 'local'].map(s => jobs.slots[s]).filter(Boolean);
  const finished = useUnopened(jobs.recent).slice(0, MAX_FINISHED);
  if (!running.length && !finished.length) return null;
  return (
    <div className="fuk-job-strip">
      <div className="fuk-job-list">
        {running.map(job => <JobCell key={job.id} job={job} jobs={jobs} setActiveTab={setActiveTab} />)}
        {finished.map(job => <FinishedCell key={job.id} job={job} jobs={jobs} />)}
      </div>
      <SoundToggle />
    </div>
  );
}
