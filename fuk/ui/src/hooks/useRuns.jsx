/**
 * The runs of the Image, Video and Post-Processors tabs.
 *
 * They live above the tabs, because a tab unmounts when you switch away: the
 * run, its batch and its popup carry on whichever tab is open. Each tab has one
 * run per slot it can use, so a pod job and a local one don't share state.
 */

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { useGeneration } from './useGeneration';
import { refreshJobs } from './useJobs';
import { cancelGeneration } from '../utils/api';
import { noteBatchItem, noteOpened } from '../utils/jobRegistry';

const RunsContext = createContext(null);
const BUSY_RETRY_MS = 3000;
const CLOSE_AFTER_MS = 1500;
const NO_BATCH = { total: 1, index: 0, livePreview: false };

/**
 * One run: a single job, or a batch run one item after the other.
 * `popup` is the shared popup state: { run: key } | { job } | null.
 */
function useRun(key, popup, setPopup) {
  const gen = useGeneration(key);
  const { startGeneration, stop: stopGeneration, result, error, generationId, meta } = gen;
  const queueRef = useRef(null);      // the batch still going, or null
  const busyRef = useRef(false);
  const consumedRef = useRef(new Set());
  const startedRef = useRef(new Set());
  const [batch, setBatch] = useState(NO_BATCH);
  const [results, setResults] = useState([]);   // finished items, in order
  const [pending, setPending] = useState(false); // submitting, or between two items

  const generating = gen.generating || pending;
  busyRef.current = busyRef.current && generating;
  const generationIdRef = useRef(null);
  generationIdRef.current = generationId;

  const begin = useCallback((id, queue) => {
    startedRef.current.add(id);
    noteBatchItem(id, { index: queue.index, total: queue.payloads.length, startedAt: queue.startedAt });
    startGeneration(id, queue.meta);
    setPending(false);
    refreshJobs();
  }, [startGeneration]);

  /**
   * payloads: one per item. submit(payload) posts it and returns the server's
   * reply. meta: { type, shot, livePreview, ... }, kept with the run.
   * Throws when the server refuses the first item (its slot is busy).
   */
  const start = useCallback(async ({ payloads, submit, meta: runMeta }) => {
    if (busyRef.current || generating) return;
    busyRef.current = true;
    setPending(true);
    let data;
    try {
      data = await submit(payloads[0]);
    } catch (err) {
      busyRef.current = false;
      setPending(false);
      throw err;
    }
    const queue = { payloads, submit, meta: runMeta, index: 0, startedAt: Date.now() };
    queueRef.current = queue;
    setResults([]);
    setBatch({ total: payloads.length, index: 0, livePreview: !!runMeta.livePreview });
    begin(data.generation_id, queue);
    setPopup({ run: key });
  }, [generating, begin, key, setPopup]);

  const submitNext = useCallback(async (queue) => {
    setPending(true);
    while (queueRef.current === queue) {
      try {
        // Pinned to the batch's shot: another one may be open by now.
        const data = await queue.submit({ ...queue.payloads[queue.index], shot_file: queue.meta.shot });
        if (queueRef.current !== queue) {     // cancelled while submitting
          cancelGeneration(data.generation_id);
          return;
        }
        setBatch(prev => ({ ...prev, index: queue.index }));
        begin(data.generation_id, queue);
        return;
      } catch (err) {
        if (err.status === 409) {
          // Something else slipped in between two items: wait for it.
          await new Promise(r => setTimeout(r, BUSY_RETRY_MS));
          continue;
        }
        if (queueRef.current !== queue) return;
        queueRef.current = null;
        setPending(false);
        window.dispatchEvent(new CustomEvent('fuk-batch-stopped', {
          detail: { type: queue.meta.type, done: queue.index, total: queue.payloads.length, error: err.message },
        }));
      }
    }
  }, [begin]);

  // An item finished (or was skipped): record it, then on to the next one.
  useEffect(() => {
    if (!result) return;
    if (result.skipped) setResults(prev => [...prev, { skipped: true }]);
    else setResults(prev => [...prev, { url: result.outputs?.png, seed: result.seed_used ?? null }]);

    const queue = queueRef.current;
    if (queue && queue.index + 1 < queue.payloads.length) {
      queue.index += 1;
      submitNext(queue);
      return;
    }
    queueRef.current = null;
    // A finished image batch stays open for review; anything else closes.
    if (queue && queue.payloads.length > 1 && queue.meta.type === 'image') return;
    const id = generationIdRef.current;
    setTimeout(() => {
      if (generationIdRef.current === id) setPopup(p => (p?.run === key ? null : p));
    }, CLOSE_AFTER_MS);
  }, [result]); // eslint-disable-line react-hooks/exhaustive-deps

  // A failed or cancelled item ends the batch; what finished stays visible.
  useEffect(() => {
    if (error) queueRef.current = null;
  }, [error]);

  // Picked up again after a page reload: bring its popup back too.
  useEffect(() => {
    if (generationId && !startedRef.current.has(generationId)) {
      startedRef.current.add(generationId);
      setBatch({ ...NO_BATCH, livePreview: !!meta?.livePreview });
      setPopup(p => p || { run: key });
    }
  }, [generationId, meta, key, setPopup]);

  const stop = useCallback((mode) => {
    if (mode === 'cancel') queueRef.current = null;
    if (gen.generating) return stopGeneration(mode);
    setPending(false);        // between two items: nothing is running
    return undefined;
  }, [gen.generating, stopGeneration]);
  const cancel = useCallback(() => stop('cancel'), [stop]);
  const skip = useCallback(() => stop('skip'), [stop]);

  return {
    ...gen, key, generating, batch, results, start, cancel, skip,
    consumed: consumedRef.current,
    popupOpen: popup?.run === key,
  };
}

export function RunsProvider({ children }) {
  const [popup, setPopup] = useState(null);
  const image = useRun('image_local', popup, setPopup);
  const videoLocal = useRun('video_local', popup, setPopup);
  const videoPod = useRun('video_pod', popup, setPopup);
  const postLocal = useRun('postprocess_local', popup, setPopup);
  const postPod = useRun('postprocess_pod', popup, setPopup);
  const list = [image, videoLocal, videoPod, postLocal, postPod];
  const listRef = useRef(list);
  listRef.current = list;

  const closePopup = useCallback(() => setPopup(null), []);

  /** Open the popup of any job: a tab's run, or one started elsewhere. */
  const openJob = useCallback((job) => {
    const run = listRef.current.find(r => r.generationId === job.id);
    setPopup(run ? { run: run.key } : { job });
  }, []);

  const cancelJob = useCallback((job) => {
    const run = listRef.current.find(r => r.generationId === job.id);
    return run ? run.cancel() : cancelGeneration(job.id);
  }, []);

  const value = useMemo(() => ({
    image: { local: image },
    video: { local: videoLocal, pod: videoPod },
    postprocess: { local: postLocal, pod: postPod },
    list, popup, openJob, closePopup, cancelJob,
  }), [...list, popup]); // eslint-disable-line react-hooks/exhaustive-deps

  return <RunsContext.Provider value={value}>{children}</RunsContext.Provider>;
}

export const useRuns = () => useContext(RunsContext);

/**
 * Hand a run's finished result to its tab, once. It waits while another shot
 * is open, or the tab is closed, and is delivered when both are back.
 * accepts(meta) can hold it back for longer.
 */
export function useRunResult(run, shot, onResult, accepts = null) {
  const onResultRef = useRef(onResult);
  onResultRef.current = onResult;
  const ready = !!run.result && !run.result.skipped
    && (run.resultMeta?.shot ?? null) === (shot ?? null)
    && (!accepts || accepts(run.resultMeta || {}));

  useEffect(() => {
    if (!ready || run.consumed.has(run.result)) return;
    run.consumed.add(run.result);
    onResultRef.current(run.result, run.resultMeta || {});
    noteOpened(run.generationId);
  }, [ready, run.result]); // eslint-disable-line react-hooks/exhaustive-deps
}
