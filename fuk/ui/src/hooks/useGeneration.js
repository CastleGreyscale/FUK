/**
 * useGeneration Hook
 * Shared logic for image/video generation with progress tracking
 * Includes console log capture for the generation modal
 */

import { useState, useEffect, useCallback, useRef } from 'react';
import { createProgressStream, cancelGeneration, getGenerationStatus } from '../utils/api';

// With a persistKey, the run is remembered in sessionStorage and picked up
// again (progress stream, result) after a page reload. Switching tabs doesn't
// need it: the runs live above the tabs (useRuns).
function readStoredRun(key) {
  try {
    const raw = sessionStorage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch (_) {
    return null;
  }
}

function writeStoredRun(key, run) {
  try {
    if (run) sessionStorage.setItem(key, JSON.stringify(run));
    else sessionStorage.removeItem(key);
  } catch (_) { /* storage unavailable: no reattach, nothing else lost */ }
}

export function useGeneration(persistKey = null) {
  const storageKey = persistKey ? `fuk_generation_${persistKey}` : null;
  const [generating, setGenerating] = useState(false);
  const [generationId, setGenerationId] = useState(null);
  const [progress, setProgress] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  // Whatever the caller keeps with a run (its shot, its type), and the same for
  // the finished run `result` came from.
  const [meta, setMeta] = useState(null);
  const metaRef = useRef(null);
  const [resultMeta, setResultMeta] = useState(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [consoleLog, setConsoleLog] = useState([]);
  const [showModal, setShowModal] = useState(false);
  
  // Ref to track if component is mounted
  const mountedRef = useRef(true);
  // Ref to track start time (using ref to avoid dependency issues)
  const startTimeRef = useRef(null);
  // Ref to track timer interval
  const timerRef = useRef(null);
  // Ref to track last console log length (to avoid duplicate processing)
  const lastLogLengthRef = useRef(0);
  // Ref to suppress auto-close (e.g. during batch runs)
  const keepModalOpenRef = useRef(false);
  // Set while stop() is tearing a run down: 'cancel' | 'skip' | null
  const stopModeRef = useRef(null);
  const [stopping, setStopping] = useState(null);
  // Generation ids whose completion the SSE stream already delivered
  const deliveredRef = useRef(new Set());
  // Mirrors generationId for the async reattach check
  const generationIdRef = useRef(null);
  generationIdRef.current = generationId;

  const forgetRun = useCallback((id) => {
    if (!storageKey) return;
    const stored = readStoredRun(storageKey);
    if (stored && (!id || stored.id === id)) writeStoredRun(storageKey, null);
  }, [storageKey]);

  // Reattach to the run going on before the page was reloaded. The SSE
  // stream's first message is the run's current state, so a run that ended
  // meanwhile is delivered (result / error) as if it just did.
  useEffect(() => {
    if (!storageKey) return;
    const stored = readStoredRun(storageKey);
    if (!stored?.id) return;
    let alive = true;
    getGenerationStatus(stored.id)
      .then(() => {
        // Still mounted, and no new run started while we asked
        if (!alive || !mountedRef.current || generationIdRef.current) return;
        console.log('[useGeneration] Reattaching to', stored.id);
        startTimeRef.current = stored.startedAt || Date.now();
        lastLogLengthRef.current = 0;
        metaRef.current = stored.meta || null;
        setMeta(metaRef.current);
        setElapsedSeconds(Math.floor((Date.now() - startTimeRef.current) / 1000));
        setGenerating(true);
        setShowModal(true);
        setGenerationId(stored.id);
      })
      .catch(() => {
        // Server no longer knows it (restarted, or long gone)
        if (alive) forgetRun(stored.id);
      });
    return () => { alive = false; };
  }, [storageKey, forgetRun]);
  
  useEffect(() => {
    mountedRef.current = true;
    return () => { 
      mountedRef.current = false;
      // Clean up timer on unmount
      if (timerRef.current) {
        clearInterval(timerRef.current);
      }
    };
  }, []);

  // Start/stop timer based on generating state
  useEffect(() => {
    if (generating && startTimeRef.current) {
      // Start the timer
      console.log('[useGeneration] Starting timer');
      timerRef.current = setInterval(() => {
        if (mountedRef.current && startTimeRef.current) {
          const elapsed = Math.floor((Date.now() - startTimeRef.current) / 1000);
          setElapsedSeconds(elapsed);
        }
      }, 1000);
      
      return () => {
        console.log('[useGeneration] Stopping timer');
        if (timerRef.current) {
          clearInterval(timerRef.current);
          timerRef.current = null;
        }
      };
    }
  }, [generating]);

  // SSE progress stream
  useEffect(() => {
    if (!generationId) return;
    
    console.log(`[useGeneration] Starting progress stream for ${generationId}`);
    
    let eventSource = null;
    
    try {
      eventSource = createProgressStream(
        generationId,
        // onProgress
        (data) => {
          if (!mountedRef.current) return;
          console.log('[useGeneration] Progress:', data.phase, `${Math.round((data.progress || 0) * 100)}%`);
          console.log('[useGeneration] console_log length:', data.console_log?.length || 0);  // ADD THIS
          setProgress(data);
          
          // Update console log if new entries
          if (data.console_log && data.console_log.length > lastLogLengthRef.current) {
            console.log('[useGeneration] Updating consoleLog, new entries:', data.console_log.length - lastLogLengthRef.current);  // ADD THIS
            setConsoleLog(data.console_log);
            lastLogLengthRef.current = data.console_log.length;
          }
        },
        // onComplete
        (data) => {
          if (!mountedRef.current) return;
          // stop() may have delivered it first, when a cancel came too late
          if (deliveredRef.current.has(generationId)) return;
          const finalElapsed = startTimeRef.current 
            ? Math.floor((Date.now() - startTimeRef.current) / 1000)
            : 0;
          console.log('[useGeneration] Complete:', data, `(${finalElapsed}s)`);
          deliveredRef.current.add(generationId);
          forgetRun(generationId);
          setElapsedSeconds(finalElapsed);  // Set final elapsed time
          setResult(data);
          setResultMeta({ ...metaRef.current, elapsed: finalElapsed });
          setGenerating(false);
          
          // Update final console log
          if (data.console_log) {
            setConsoleLog(data.console_log);
          }
          
          // Auto-close modal on success after a brief delay (suppressed during batch)
          setTimeout(() => {
            if (mountedRef.current && !data.error && !keepModalOpenRef.current) {
              setShowModal(false);
            }
          }, 1500);
          
          // Notify history to refresh
          window.dispatchEvent(new CustomEvent('fuk-generation-complete', {
            detail: { generationId, result: data, elapsed: finalElapsed }
          }));
        },
        // onError
        (errorMsg) => {
          if (!mountedRef.current) return;
          // stop() owns the outcome of a run it is tearing down.
          if (stopModeRef.current && errorMsg === 'Generation cancelled') return;
          console.log('[useGeneration] Error:', errorMsg);
          // A dropped stream doesn't mean the run ended: keep it to reattach
          if (errorMsg !== 'Connection lost') forgetRun(generationId);
          setError(errorMsg);
          setGenerating(false);
          // Keep modal open on error
        }
      );
    } catch (err) {
      console.error('[useGeneration] Failed to create SSE stream:', err);
      setError('Failed to connect to server');
      setGenerating(false);
    }
    
    return () => {
      console.log('[useGeneration] Closing connection');
      if (eventSource) {
        eventSource.close();
      }
    };
  }, [generationId, forgetRun]);

  // since: when it started (ms), for a run that was already going
  const startGeneration = useCallback((id, runMeta = null, since = null) => {
    console.log('[useGeneration] Starting generation:', id);
    startTimeRef.current = since || Date.now();  // Set start time using ref
    metaRef.current = runMeta;
    setMeta(runMeta);
    lastLogLengthRef.current = 0;  // Reset log length tracker
    if (storageKey) writeStoredRun(storageKey, { id, startedAt: startTimeRef.current, meta: runMeta });
    setGenerating(true);
    setProgress(null);
    setResult(null);
    setError(null);
    setElapsedSeconds(0);
    setConsoleLog([]);
    setShowModal(true);  // Open modal when generation starts
    setGenerationId(id);
  }, [storageKey]);

  const cancel = useCallback(async () => {
    if (!generationId) return;
    
    console.log('[useGeneration] Cancelling:', generationId);
    try {
      await cancelGeneration(generationId);
      forgetRun(generationId);
      setGenerating(false);
      setProgress(null);
      setGenerationId(null);
      setError('Generation cancelled');
      // Keep modal open briefly to show cancellation
    } catch (err) {
      console.error('Cancel failed:', err);
    }
  }, [generationId, forgetRun]);

  /**
   * Stop the current run and wait until the server has fully torn it down
   * (phase 'cancelled'), so the next run can't overlap it on the pipeline.
   * mode 'skip' reports { skipped: true } as the result (a batch moves on);
   * mode 'cancel' reports the usual 'Generation cancelled' error.
   */
  const stop = useCallback(async (mode = 'cancel') => {
    const id = generationId;
    if (!id || stopModeRef.current) return;
    stopModeRef.current = mode;
    setStopping(mode);
    try {
      await cancelGeneration(id);
    } catch (err) {
      console.error('Cancel failed:', err);
    }

    // Poll for the end of teardown (or a finish that beat the cancel).
    let final = null;
    const deadline = Date.now() + 5 * 60 * 1000;
    while (Date.now() < deadline) {
      try {
        const st = await getGenerationStatus(id);
        if (st.phase === 'cancelled' || st.status === 'complete' || st.status === 'failed') {
          final = st;
          break;
        }
      } catch (_) { /* transient — keep polling */ }
      await new Promise(r => setTimeout(r, 400));
    }

    stopModeRef.current = null;
    if (final) forgetRun(id);
    if (!mountedRef.current) return;
    setStopping(null);
    if (startTimeRef.current) {
      setElapsedSeconds(Math.floor((Date.now() - startTimeRef.current) / 1000));
    }

    if (final?.status === 'complete') {
      // Finished before the cancel landed. Normally the SSE stream reported it;
      // if the stream had already closed on the brief 'cancelled' status, do it here.
      if (!deliveredRef.current.has(id)) {
        const data = { ...final, seed_used: final.metadata?.seed ?? null };
        deliveredRef.current.add(id);
        setResult(data);
        setResultMeta({ ...metaRef.current });
        setGenerating(false);
        window.dispatchEvent(new CustomEvent('fuk-generation-complete', {
          detail: { generationId: id, result: data },
        }));
      }
      return;
    }
    setGenerating(false);
    setProgress(null);
    if (final?.status === 'failed') {
      setError(final.error || 'Generation failed');
    } else if (mode === 'skip') {
      setResult({ skipped: true, generation_id: id });
    } else {
      setError('Generation cancelled');
    }
  }, [generationId, forgetRun]);

  const closeModal = useCallback(() => {
    setShowModal(false);
  }, []);

  const reset = useCallback(() => {
    setGenerating(false);
    setGenerationId(null);
    setProgress(null);
    setResult(null);
    setError(null);
    setConsoleLog([]);
    setShowModal(false);
    startTimeRef.current = null;
    lastLogLengthRef.current = 0;
    setElapsedSeconds(0);
  }, []);

  return {
    generating,
    generationId,
    progress,
    result,
    error,
    elapsedSeconds,
    consoleLog,
    showModal,
    stopping,
    meta,
    resultMeta,
    startGeneration,
    cancel,
    stop,
    closeModal,
    reset,
    setKeepModalOpen: (val) => { keepModalOpenRef.current = val; },
  };
}