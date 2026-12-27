/**
 * GenerationModal
 * Full-screen modal that displays during generation with live console output
 * - Progress bar, step counter and elapsed time at top
 * - Optional media pane (batch runs and/or live diffusion preview), stacked
 *   above the console: the image forming mid-denoise, a zoomable viewer with
 *   prev/next navigation, and a thumbnail per batch item as each one finishes
 * - Cancel (and Skip, for batches) while generating
 * - Run in background (or Esc) hides it; the job strip opens it again
 * - Auto-closes on success, stays open with error styling on failure
 */

import { useEffect, useRef, useState, useCallback } from 'react';
import { Square, SkipForward, ChevronLeft, ChevronRight } from '../../src/components/Icons';
import ZoomableImage from './ZoomableImage';
import { formatTime } from '../utils/helpers';
import { buildImageUrl } from '../utils/constants';
import { noteSeen } from '../utils/jobRegistry';

// Friendly display labels for each task type
const TYPE_LABELS = {
  image: 'Image',
  video: 'Video',
  preprocess: 'Preprocessing',
  preprocess_video: 'Video Preprocessing',
  upscale: 'Upscale',
  upscale_video: 'Video Upscale',
  interpolate: 'Interpolation',
  hdr: 'SDR → HDR',
  hdr_video: 'SDR → HDR',
  layers: 'Layer Generation',
  layers_video: 'Video Layer Generation',
  export: 'EXR Export',
  export_exr: 'EXR Export',
  export_exr_sequence: 'EXR Sequence Export',
  threed_reconstruct: '3D Reconstruction',
};

const LIVE = 'live';

export default function GenerationModal({
  isOpen,
  jobId = null,          // whose job this is, so its end needs no extra message
  onPod = false,
  type = 'image', // 'image', 'video', 'preprocess', 'upscale', 'interpolate', 'layers', 'export', etc.
  generating,
  progress,
  elapsedSeconds,
  consoleLog = [],
  error,
  onCancel,
  onClose,
  // Batch / preview pane. batchTotal > 1 or livePreview shows the media pane.
  batchTotal = 1,
  results = [],          // one entry per finished slot: { url, seed } or { skipped: true }
  livePreview = false,   // the run asked for mid-denoise previews
  onSkip,                // stop the current item and move on (batches)
  stopping = null,       // 'cancel' | 'skip' while a stop is tearing down
  showImages = true,     // the batch's results are images, to show as they finish
}) {
  const consoleEndRef = useRef(null);
  const consoleContainerRef = useRef(null);
  // Index of a finished item the user pinned; null = follow the newest/live view.
  const [selected, setSelected] = useState(null);

  // A new run (results emptied) drops any pinned selection.
  useEffect(() => {
    if (results.length === 0) setSelected(null);
  }, [results.length]);

  // Auto-scroll to bottom when new logs come in
  useEffect(() => {
    if (consoleEndRef.current && consoleContainerRef.current) {
      const container = consoleContainerRef.current;
      const isNearBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 100;

      // Only auto-scroll if user is near the bottom
      if (isNearBottom) {
        consoleEndRef.current.scrollIntoView({ behavior: 'smooth' });
      }
    }
  }, [consoleLog]);

  const isBatch = batchTotal > 1;
  const showMedia = (isBatch && showImages) || livePreview;

  // Navigable items: each finished image, then the live view while running.
  const finishedIdx = results.map((r, i) => (r.skipped ? -1 : i)).filter(i => i >= 0);
  const followLive = generating && livePreview;
  const navItems = followLive ? [...finishedIdx, LIVE] : finishedIdx;
  const current = (selected !== null && results[selected] && !results[selected].skipped)
    ? selected
    : (followLive ? LIVE : (finishedIdx.length ? finishedIdx[finishedIdx.length - 1] : null));
  const pos = navItems.indexOf(current);
  const canPrev = pos > 0;
  const canNext = pos >= 0 && pos < navItems.length - 1;

  const goTo = useCallback((target) => {
    // Landing on the last item means "follow": newest finished, or live.
    const last = navItems[navItems.length - 1];
    setSelected(target === LIVE || target === last ? null : target);
  }, [navItems]);
  const goPrev = useCallback(() => { if (canPrev) goTo(navItems[pos - 1]); }, [canPrev, goTo, navItems, pos]);
  const goNext = useCallback(() => { if (canNext) goTo(navItems[pos + 1]); }, [canNext, goTo, navItems, pos]);

  // ← / → step through the images while the pane is showing.
  useEffect(() => {
    if (!isOpen || !showMedia) return;
    const onKey = (e) => {
      const t = e.target;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
      if (e.key === 'ArrowLeft') { e.preventDefault(); goPrev(); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); goNext(); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isOpen, showMedia, goPrev, goNext]);

  useEffect(() => {
    if (isOpen && jobId && !generating) noteSeen(jobId);
  }, [isOpen, jobId, generating]);

  // Esc hides a running job's popup. Shift+Esc is cancel (useKeyboardShortcuts).
  useEffect(() => {
    if (!isOpen || !generating) return;
    const onKey = (e) => {
      if (e.key === 'Escape' && !e.shiftKey && !e.ctrlKey && !e.metaKey) onClose?.();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isOpen, generating, onClose]);

  if (!isOpen) return null;

  const phase = progress?.phase || 'initializing';
  const progressValue = progress?.progress || 0;
  const currentStep = progress?.current_step || 0;
  const totalSteps = progress?.total_steps || 0;
  const livePreviewUrl = progress?.outputs?.preview || null;

  const doneCount = finishedIdx.length;
  const skippedCount = results.length - doneCount;
  const runningSlot = generating ? results.length : -1;

  // Determine status
  const isComplete = !generating && !error;
  const isFailed = !generating && error;

  // Get display label for this type
  const typeLabel = (TYPE_LABELS[type] || type.charAt(0).toUpperCase() + type.slice(1))
    + (onPod ? ' on pod' : '');

  // What the big viewer shows.
  let viewer = null;
  const describe = (i) => ({
    src: buildImageUrl(results[i].url),
    label: `#${i + 1} · seed ${results[i].seed ?? '—'}`,
  });
  if (current === LIVE) {
    if (livePreviewUrl) {
      viewer = { src: buildImageUrl(livePreviewUrl), label: `Preview · step ${currentStep}/${totalSteps}`, live: true };
    } else if (finishedIdx.length) {
      // Until this item's first preview lands, keep the previous image up.
      viewer = describe(finishedIdx[finishedIdx.length - 1]);
    }
  } else if (current !== null) {
    viewer = describe(current);
  }
  const viewerPlaceholder = generating
    ? (livePreview ? 'First preview arrives at ~25% of the steps…' : `Rendering ${results.length + 1} of ${batchTotal}…`)
    : 'Nothing finished';

  const statusText = generating
    ? (stopping === 'skip' ? 'skipping…' : stopping === 'cancel' ? 'cancelling…' : phase)
    : isFailed ? `${typeLabel} failed` : `${typeLabel} complete`;

  // Get level-based styling for log lines
  const getLevelClass = (level) => {
    switch (level) {
      case 'error': return 'gen-modal-log-error';
      case 'warning': return 'gen-modal-log-warning';
      case 'success': return 'gen-modal-log-success';
      case 'timing': return 'gen-modal-log-timing';
      case 'header': return 'gen-modal-log-header';
      case 'section': return 'gen-modal-log-section';
      case 'progress': return 'gen-modal-log-progress';
      case 'params':
      case 'paths': return 'gen-modal-log-dim';
      default: return '';
    }
  };

  return (
    <div className={`gen-modal-overlay ${isFailed ? 'gen-modal-overlay--error' : ''}`}>
      <div className={`gen-modal ${isFailed ? 'gen-modal--error' : ''} ${showMedia ? 'gen-modal--media' : ''}`}>
        {/* Progress section */}
        <div className="gen-modal-progress">
          <div className="gen-modal-progress-info">
            <span className="gen-modal-phase">
              <span className="gen-modal-status-icon">
                {generating && <span className="gen-modal-spinner" />}
                {isComplete && <span className="gen-modal-success-icon">✓</span>}
                {isFailed && <span className="gen-modal-error-icon">✗</span>}
              </span>
              {isBatch && generating && (
                <span className="gen-modal-item-label">{typeLabel} {Math.min(results.length + 1, batchTotal)} of {batchTotal} · </span>
              )}
              {statusText}
            </span>
            <span className="gen-modal-progress-right">
              {isBatch && (
                <span className="gen-modal-batch-count" title="Batch items finished">
                  {doneCount} / {batchTotal} done{skippedCount > 0 && ` · ${skippedCount} skipped`}
                </span>
              )}
              <span className="gen-modal-time">{formatTime(elapsedSeconds)}</span>
            </span>
          </div>
          <div className="gen-modal-progress-bar">
            <div
              className={`gen-modal-progress-fill ${isFailed ? 'gen-modal-progress-fill--error' : ''}`}
              style={{ width: `${Math.round(progressValue * 100)}%` }}
            />
          </div>
          <div className="gen-modal-steps">
            {totalSteps > 0 && <span>Step {currentStep} / {totalSteps}</span>}
            <span>{Math.round(progressValue * 100)}%</span>
          </div>
        </div>

        {showMedia && (
          <div className="gen-modal-media">
            <div className="gen-modal-viewer">
              {viewer ? (
                <>
                  <div className="gen-modal-viewer-stage">
                    <ZoomableImage src={viewer.src} alt={viewer.label} className="gen-modal-viewer-img" />
                  </div>
                  <span className={`gen-modal-viewer-label ${viewer.live ? 'is-live' : ''}`}>{viewer.label}</span>
                </>
              ) : (
                <div className="gen-modal-viewer-empty">{viewerPlaceholder}</div>
              )}
              {navItems.length > 1 && (
                <>
                  <button
                    type="button"
                    className="gen-modal-nav gen-modal-nav--prev"
                    onClick={goPrev}
                    disabled={!canPrev}
                    title="Previous image (←)"
                  >
                    <ChevronLeft />
                  </button>
                  <button
                    type="button"
                    className="gen-modal-nav gen-modal-nav--next"
                    onClick={goNext}
                    disabled={!canNext}
                    title={followLive && pos === navItems.length - 2 ? 'Back to live preview (→)' : 'Next image (→)'}
                  >
                    <ChevronRight />
                  </button>
                </>
              )}
            </div>
            {isBatch && (
              <div className="gen-modal-thumbs">
                {Array.from({ length: batchTotal }, (_, i) => {
                  const r = results[i];
                  if (r && !r.skipped) {
                    return (
                      <button
                        key={i}
                        type="button"
                        className={`gen-modal-thumb ${current === i ? 'is-selected' : ''}`}
                        onClick={() => goTo(i)}
                        title={`#${i + 1} · seed ${r.seed ?? '—'}`}
                      >
                        <img src={buildImageUrl(r.url)} alt={`Batch item ${i + 1}`} />
                      </button>
                    );
                  }
                  const running = i === runningSlot;
                  const cls = r?.skipped ? 'is-skipped' : running ? 'is-running' : '';
                  return (
                    <button
                      key={i}
                      type="button"
                      className={`gen-modal-thumb gen-modal-thumb--pending ${cls} ${running && current === LIVE ? 'is-selected' : ''}`}
                      onClick={running && followLive ? () => goTo(LIVE) : undefined}
                      disabled={!(running && followLive)}
                      title={r?.skipped ? 'Skipped' : running ? 'Rendering' : 'Queued'}
                    >
                      {r?.skipped ? 'skipped' : running ? `${Math.round(progressValue * 100)}%` : i + 1}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* Console output */}
        <div className="gen-modal-console" ref={consoleContainerRef}>
          {consoleLog.length === 0 ? (
            <div className="gen-modal-console-empty">
              Waiting for output...
            </div>
          ) : (
            consoleLog.map((entry, idx) => (
              <div
                key={idx}
                className={`gen-modal-log-line ${getLevelClass(entry.level)}`}
              >
                {entry.line}
              </div>
            ))
          )}
          <div ref={consoleEndRef} />
        </div>

        {/* Error message */}
        {error && (
          <div className="gen-modal-error-message">
            <strong>Error:</strong> {error}
          </div>
        )}

        {/* Footer with actions */}
        <div className="gen-modal-footer">
          {generating ? (
            <>
              <button
                className="gen-modal-btn gen-modal-btn--background"
                onClick={onClose}
                title="Hide this window and keep working (Esc). The job strip above the tabs opens it again."
              >
                Run in background
              </button>
              {isBatch && onSkip && (
                <button
                  className="gen-modal-btn gen-modal-btn--skip"
                  onClick={onSkip}
                  disabled={!!stopping}
                  title="Stop this one and move on to the next"
                >
                  <SkipForward />
                  {stopping === 'skip' ? 'Skipping…' : 'Skip'}
                </button>
              )}
              <button
                className="gen-modal-btn gen-modal-btn--cancel"
                onClick={onCancel}
                disabled={!!stopping}
                title={isBatch ? 'Stop this one and the rest of the batch' : 'Stop this generation'}
              >
                <Square />
                {stopping === 'cancel' ? 'Cancelling…' : isBatch ? 'Cancel batch' : 'Cancel'}
              </button>
            </>
          ) : (
            <button
              className="gen-modal-btn gen-modal-btn--close"
              onClick={onClose}
            >
              {isFailed ? 'Close' : 'Done'}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
