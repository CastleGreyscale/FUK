/**
 * Opening a finished job's result: its project and shot, its tab, and the
 * result itself. The job strip and the alerts ask for it with openResult(job);
 * App holds the one useOpenResult that does it.
 *
 * Image, Video and the processing tabs show what the shot's lastState names,
 * so the result is written there before the tab opens. Export and 3D keep
 * nothing in the shot: they pick theirs up with takeHandoff().
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { useRuns } from './useRuns';
import { noteOpened } from '../utils/jobRegistry';
import {
  layersState, postprocessResult, postprocessState, preprocessState,
} from '../utils/taskResults';

const EVENT = 'fuk-open-result';

const UTILITY_SUBTABS = { dataset: 'lora', training: 'training', threed_reconstruct: 'threed' };

export const TAB_LABELS = {
  image: 'Image', video: 'Video', preprocess: 'Pre-Processors', postprocess: 'Post-Processors',
  layers: 'Layers', export: 'Exports', utilities: 'Utilities',
};

export const tabFor = (type) => {
  if (type === 'image' || type === 'video') return type;
  if (UTILITY_SUBTABS[type]) return 'utilities';
  if (type.startsWith('preprocess')) return 'preprocess';
  if (type.startsWith('layers')) return 'layers';
  if (type.startsWith('export')) return 'export';
  return 'postprocess';
};

export const openResult = (job) => window.dispatchEvent(new CustomEvent(EVENT, { detail: job }));

const handoffs = {};
/** The result this tab was opened for, once. */
export function takeHandoff(type) {
  const data = handoffs[type] || null;
  delete handoffs[type];
  return data;
}

/** What to write into the shot's lastState so the tab shows this job's result. */
function shotState({ type, outputs, result, payload }) {
  const p = payload || {};
  if (type === 'image') return outputs?.png ? { lastImagePreview: outputs.png } : {};
  if (type === 'video') return outputs?.mp4 ? { lastVideoPreview: outputs.mp4 } : {};
  if (!result) return {};
  if (type.startsWith('preprocess')) {
    const isVideo = type === 'preprocess_video';
    const { method, video_path, image_path, ...params } = p;
    return preprocessState(result, { sourceInput: isVideo ? video_path : image_path, method, isVideo, params });
  }
  if (type.startsWith('layers')) {
    const isVideo = type === 'layers_video';
    return layersState(result, { sourceInput: isVideo ? p.video_path : p.image_path, isVideo, layers: p.layers });
  }
  if (tabFor(type) === 'postprocess') {
    const processType = { hdr_video: 'hdr', interpolate: 'interpolate' }[type] || 'upscale';
    return postprocessState(postprocessResult(result), { sourceInput: p.source_path, processType });
  }
  return {};
}

/** Returns a number that changes with each opened result: it remounts the tab, so it loads afresh. */
export function useOpenResult(project, setActiveTab) {
  const { list } = useRuns();
  const [opened, setOpened] = useState(0);
  const busyRef = useRef(false);

  const open = useCallback(async (job) => {
    if (busyRef.current) return;
    busyRef.current = true;
    try {
      const tab = tabFor(job.type);
      // Gone after a server restart: the shot and tab still open.
      const ended = await fetch(`/api/jobs/${encodeURIComponent(job.id)}`)
        .then(r => (r.ok ? r.json() : null)).catch(() => null);

      if (tab !== 'utilities' && job.shot) {
        const otherProject = job.folder && job.folder !== project.projectFolder;
        if (otherProject || job.shot !== project.currentFilename) {
          // Opening another shot drops edits the autosave hasn't written yet.
          if (project.hasUnsavedChanges) await project.save();
          if (otherProject) await project.openProjectFolder(job.folder);
          await project.loadProjectFile(job.shot);
        }
        // A newer result waiting for the same tab and shot would take this one's
        // place. It keeps its own link.
        for (const run of list) {
          if (run.result && run.generationId !== job.id && run.key.startsWith(tab)
              && run.resultMeta?.shot === job.shot) run.consumed.add(run.result);
        }
      }

      if (ended) {
        const patch = shotState(ended);
        if (Object.keys(patch).length) project.updateLastState(patch);
        if (ended.result && (tab === 'export' || job.type === 'threed_reconstruct')) {
          handoffs[job.type] = ended.result;
        }
      }
      const subTab = UTILITY_SUBTABS[job.type];
      if (subTab) localStorage.setItem('fuk_utilities_subtab', JSON.stringify(subTab));
      setActiveTab(tab);
      setOpened(n => n + 1);
      noteOpened(job.id);
    } catch (err) {
      console.error('[openResult]', err);
      alert(`Could not open the result: ${err.message}`);
    } finally {
      busyRef.current = false;
    }
  }, [project, setActiveTab, list]);

  const openRef = useRef(open);
  openRef.current = open;
  useEffect(() => {
    const handler = (e) => openRef.current(e.detail);
    window.addEventListener(EVENT, handler);
    return () => window.removeEventListener(EVENT, handler);
  }, []);

  return opened;
}
