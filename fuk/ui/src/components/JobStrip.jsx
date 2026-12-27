/**
 * JobStrip
 * The jobs running on the pod and on this machine, above the footer on every
 * tab. Click one to open its popup. Nothing is shown while nothing runs.
 */

import { useEffect, useState } from 'react';
import { X, SpeakerOn, SpeakerOff } from './Icons';
import { useJobs, jobElapsed } from '../hooks/useJobs';
import { useRuns } from '../hooks/useRuns';
import { useJobSound } from '../utils/jobSound';
import { formatTime } from '../utils/helpers';

export const SLOT_NAMES = { pod: 'Pod', local: 'Local' };

// These have their own page in Utilities, with their own stop button.
const UTILITY_TYPES = new Set(['dataset', 'training']);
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
  const utility = UTILITY_TYPES.has(job.type);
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
  if (!running.length) return null;
  return (
    <div className="fuk-job-strip">
      <div className="fuk-job-list">
        {running.map(job => <JobCell key={job.id} job={job} jobs={jobs} setActiveTab={setActiveTab} />)}
      </div>
      <SoundToggle />
    </div>
  );
}
