/**
 * The one generation popup above the tabs: for the runs of the Image, Video and
 * Post-Processors tabs, and for any other job opened from the job strip.
 */

import { useEffect, useRef } from 'react';
import GenerationModal from './GenerationModal';
import { useGeneration } from '../hooks/useGeneration';
import { useRuns } from '../hooks/useRuns';

// Shift+Esc cancels the job on screen. The tabs leave the key alone meanwhile.
function useCancelShortcut(cancel, active) {
  const ref = useRef(cancel);
  ref.current = cancel;
  useEffect(() => {
    if (!active) return undefined;
    const handler = () => ref.current();
    window.addEventListener('fuk-shortcut-cancel', handler);
    return () => window.removeEventListener('fuk-shortcut-cancel', handler);
  }, [active]);
}

function RunPopup({ run, onClose }) {
  const type = run.meta?.type || run.key.split('_')[0];
  useCancelShortcut(run.cancel, run.generating);
  return (
    <GenerationModal
      isOpen
      jobId={run.generationId}
      type={type}
      onPod={run.key.endsWith('_pod')}
      generating={run.generating}
      progress={run.progress}
      elapsedSeconds={run.elapsedSeconds}
      consoleLog={run.consoleLog}
      error={run.error}
      onCancel={run.cancel}
      onSkip={run.skip}
      stopping={run.stopping}
      onClose={onClose}
      batchTotal={run.batch.total}
      results={run.results}
      livePreview={run.batch.livePreview}
      showImages={type === 'image'}
    />
  );
}

// A job no tab here owns: started by Blender, PhotoCraft, WTF or another
// window, or by a tab that has been closed since.
function JobViewer({ job, onClose }) {
  const gen = useGeneration();
  const { startGeneration } = gen;
  useEffect(() => {
    startGeneration(job.id, null, job.startedAt);
  }, [job.id, job.startedAt, startGeneration]);
  useCancelShortcut(gen.cancel, gen.generating);
  return (
    <GenerationModal
      isOpen
      jobId={job.id}
      type={job.type}
      onPod={job.slot === 'pod'}
      generating={gen.generating}
      progress={gen.progress}
      elapsedSeconds={gen.elapsedSeconds}
      consoleLog={gen.consoleLog}
      error={gen.error}
      onCancel={gen.cancel}
      onClose={onClose}
    />
  );
}

export default function JobPopup() {
  const { list, popup, closePopup } = useRuns();
  if (popup?.job) return <JobViewer key={popup.job.id} job={popup.job} onClose={closePopup} />;
  const run = popup?.run && list.find(r => r.key === popup.run);
  return run ? <RunPopup key={run.key} run={run} onClose={closePopup} /> : null;
}
