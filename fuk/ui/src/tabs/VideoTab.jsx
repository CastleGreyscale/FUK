/**
 * Video Generation Tab
 * Wan (I2V, FLF2V, VACE, Animate), LTX-2 and MiniMax-H3 video generation
 *
 * Defaults flow: config.defaults.video (shared UI shape)
 *                -> config.defaults[model.defaults_section] (per-family sampling)
 *                -> project state / localStorage overwrites
 *
 * Every hard limit — frame lattice, latent grid, fps, which shift knob exists,
 * which controls are relevant at all — comes from the selected model's
 * `constraints` block, served alongside the model list by /api/config/models
 * and applied identically on the server. Nothing here assumes Wan's numbers.
 *
 * Features:
 * - Auto-reads dimensions from input image, snapped to the model's latent grid
 * - Scale factor for VRAM management
 * - Manual frame entry validated against the model's frame lattice
 * - Duration feedback at the model's own frame rate
 */

import { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { Film, CheckCircle, AlertCircle, Info } from '../../src/components/Icons';
import MediaUploader from '../components/MediaUploader.jsx';
import MaskPainter from '../components/MaskPainter';
import PhotoCraftButton from '../components/PhotoCraftButton';
import SeedControl from '../components/SeedControl';
import { useRuns, useRunResult } from '../hooks/useRuns';
import { useLocalStorage } from '../../src/hooks/useLocalStorage';
import { usePod } from '../../src/hooks/usePod';
import { useSavedSeeds } from '../hooks/useSavedSeeds';
import { useVideoPlayback } from '../hooks/useVideoPlayback';
import { startVideoGeneration } from '../../src/utils/api';
import { formatTime, snapFrames, snapDimension, frameLattice, applyResolutionPreset, outpaintCanvas } from '../utils/helpers.js';
import { 
  buildImageUrl, 
  SEED_MODES, 
  generateRandomSeed,
  API_URL,
} from '../../src/utils/constants';
import Footer from '../components/Footer';
import PromptPanel from '../components/PromptPanel';


// Output resolution presets come from defaults.json (`resolution_presets`) so
// the list is editable without a rebuild. This is only the fallback for a
// config that predates the key — percentages are deliberately gone: a long-edge
// target says whether the result is a size the model was trained to produce,
// where "50%" depends entirely on what the source happened to be.
const FALLBACK_RESOLUTION_PRESETS = [
  { label: 'Source (native)', value: null },
  { label: '1920 (HD)', value: 1920 },
  { label: '1328 (Qwen native)', value: 1328 },
  { label: '1280 (720p)', value: 1280 },
  { label: '832 (Wan native)', value: 832 },
  { label: '640 (360p)', value: 640 },
];

// Added by the server to an LTX job with a control video and no IC-LoRA
// (CONTROL_LORA in core/ltx_control.py).
const CONTROL_LORA = 'ltx2/IC_Union_Control';
// Our name for it, or Lightricks' file name (is_union_control there).
const UNION_CONTROL = /union[-_]control/i;

// The frame lattice, latent grid and shift knob all differ per model — Wan is
// 4n+1 on a /16 grid with sigma_shift, LTX-2 is 8n+1 on /32 with no shift knob
// at all, MiniMax-H3 is 17n+5 on /32 with flow_shift plus a separate audio
// shift. Everything below reads the selected model's `constraints` block
// (served by /api/config/models) rather than assuming Wan's numbers.
const DEFAULT_CONSTRAINTS = {
  spatial_multiple: 16,
  frame_factor: 4,
  frame_remainder: 1,
  min_frames: 5,
  fps: 24,
  shift_param: 'sigma_shift',
  shift_label: 'Sigma Shift',
  shift_default: 5.0,
  shift_min: 1.0,
  shift_max: 10.0,
  shift_step: 0.5,
  cfg_min: 1,
  cfg_max: 15,
  supports_denoise: true,
  supports_lora: true,
  // Opt-in rather than hidden_controls: two-stage sampling is an LTX-2 feature,
  // so the families that lack it outnumber the one that has it.
  supports_two_stage: false,
  hidden_controls: [],
};

// Get duration string from frame count
function getFrameDuration(frames, fps = 24) {
  const seconds = frames / fps;
  if (seconds < 1) {
    return `${Math.round(seconds * 1000)}ms`;
  }
  return `${seconds.toFixed(2)}s`;
}

export default function VideoTab({ config, activeTab, setActiveTab, project, playbackSpeed }) {
  const videoRef = useVideoPlayback(playbackSpeed);
  // Get defaults from backend config
  const videoDefaults = config?.defaults?.video || {};
  
  // Model metadata from config
  const videoModels = config?.models?.video_models || [];

  // Output resolution choices, editable in defaults.json alongside aspect_ratios.
  const resolutionPresets = config?.defaults?.resolution_presets?.length
    ? config.defaults.resolution_presets
    : FALLBACK_RESOLUTION_PRESETS;
  
  // Initial defaults come entirely from backend config
  // These are the values used when no project is loaded and no localStorage exists
  const initialDefaults = useMemo(() => ({
    prompt: videoDefaults.prompt ?? '',
    negative_prompt: videoDefaults.negative_prompt ?? '',
    task: videoDefaults.task ?? 'i2v-A14B',
    video_length: videoDefaults.video_length ?? 41,
    resolution_preset: videoDefaults.resolution_preset ?? null,
    steps: videoDefaults.steps ?? 20,
    stepsMode: videoDefaults.stepsMode ?? 'preset',
    guidance_scale: videoDefaults.guidance_scale ?? 5.0,
    sigma_shift: videoDefaults.sigma_shift ?? 5.0,
    switch_dit_boundary: videoDefaults.switch_dit_boundary ?? 0.875,
    sliding_window_size: videoDefaults.sliding_window_size ?? null,
    sliding_window_stride: videoDefaults.sliding_window_stride ?? null,
    tea_cache_l1_thresh: videoDefaults.tea_cache_l1_thresh ?? null,
    use_two_stage_pipeline: videoDefaults.use_two_stage_pipeline ?? false,
    audio_flow_shift: videoDefaults.audio_flow_shift ?? null,
    denoising_strength: videoDefaults.denoising_strength ?? 1.0,
    loras: videoDefaults.loras ?? (videoDefaults.lora ? [{ key: videoDefaults.lora, multiplier: videoDefaults.lora_multiplier ?? 1.0, bypass: videoDefaults.lora_bypass ?? false }] : []),
    seed: videoDefaults.seed ?? null,
    seedMode: videoDefaults.seedMode ?? SEED_MODES.RANDOM,
    lastUsedSeed: videoDefaults.lastUsedSeed ?? null,
    image_path: videoDefaults.image_path ?? null,
    end_image_path: videoDefaults.end_image_path ?? null,
    end_image_frame: videoDefaults.end_image_frame ?? null,
    extra_frames: videoDefaults.extra_frames ?? [],
    reference_image_path: videoDefaults.reference_image_path ?? null,
    animate_pose_video: videoDefaults.animate_pose_video ?? null,
    animate_face_video: videoDefaults.animate_face_video ?? null,
    animate_inpaint_video: videoDefaults.animate_inpaint_video ?? null,
    animate_mask_video: videoDefaults.animate_mask_video ?? null,
    width: videoDefaults.width ?? null,
    height: videoDefaults.height ?? null,
    source_width: videoDefaults.source_width ?? null,
    source_height: videoDefaults.source_height ?? null,
    vram_preset: config?.models?.vram_preset_default ?? 'low',
    precision: config?.models?.precision_default?.video ?? 'bf16',
    batchCount: 1,
    frame_inherit: videoDefaults.frame_inherit ?? true,
    trim_frames: videoDefaults.trim_frames ?? null,
    outpaint: videoDefaults.outpaint ?? false,
    outpaint_aspect: videoDefaults.outpaint_aspect ?? null,
    outpaint_scale: videoDefaults.outpaint_scale ?? 1.0,
    outpaint_align_x: videoDefaults.outpaint_align_x ?? 0.5,
    outpaint_align_y: videoDefaults.outpaint_align_y ?? 0.5,
    outpaint_feather: videoDefaults.outpaint_feather ?? 16,
    // LTX-2.5 shot extension (ltx_extend.py): control_path is the clip to extend.
    extend: false,
    extend_seconds: 3,
    extend_direction: 'after',
    extend_context_seconds: 3,
    // Video inpainting (video_inpaint.py): control_path is the clip to repaint.
    inpaint: false,
    inpaint_mask_path: null,
    inpaint_dilate: 12,
    inpaint_blend: 16,
    inpaint_crop: true,
    inpaint_context: 128,
    inpaint_start_seconds: 0,
    inpaint_seconds: null,
    inpaint_window_frames: null,
    inpaint_codec: 'h264',
    inpaint_upscale: true,
  }), [videoDefaults]);
  
  // Fallback localStorage for when no project is loaded
  const [localFormData, setLocalFormData] = useLocalStorage('fuk_video_settings', initialDefaults);
  // "Run on pod": remembered per tab, only honoured while a pod is connected.
  const pod = usePod();
  const [runOnPod, setRunOnPod] = useLocalStorage('fuk_video_run_on_pod', false);

  // Sampling defaults for a model's own family. `defaults.video` supplies the
  // shared UI shape (scale factor, seed mode, batch count); this overlays the
  // values that genuinely differ per model, so picking LTX-2 gives 121 frames /
  // 30 steps / cfg 3.0 instead of Wan's 41 / 40 / 4.
  const familyDefaultsFor = useCallback((task) => {
    const model = (config?.models?.video_models || []).find(m => m.key === task);
    if (!model) return {};
    const section = model.defaults_section;
    const fam = (section && section !== 'video') ? (config?.defaults?.[section] || {}) : {};
    const c = model.constraints || {};
    const out = {};
    // Size is deliberately NOT taken from the family block. Output dimensions
    // are inherited from the conditioning media — the start image, or the
    // source video when a model has no image slot — snapped to that model's
    // own latent grid, the same rule for every video family. Until that media
    // is loaded width/height stay null, which is why Generate is gated on a
    // required video slot the same way it is on a required start image.
    //
    // What the family *does* choose is how far that inherited size is scaled:
    // its native long edge. Qwen-Video-Edit is trained at 360p and wants 640
    // even from a 4K source; LTX-2 wants 1536. Without this a big source clip
    // would be inherited at full size into a model that cannot use it.
    if (fam.resolution_preset !== undefined) out.resolution_preset = fam.resolution_preset;
    if (fam.video_length != null) out.video_length = fam.video_length;
    if (fam.steps != null) {
      out.steps = fam.steps;
      // The steps radio only offers 20 and 40; LTX-2 wants 30 and MiniMax 50.
      out.stepsMode = [20, 40].includes(fam.steps) ? 'preset' : 'custom';
    }
    if (fam.cfg_scale != null) out.guidance_scale = fam.cfg_scale;
    if (fam.negative_prompt != null) out.negative_prompt = fam.negative_prompt;
    if (fam.denoising_strength != null) out.denoising_strength = fam.denoising_strength;
    if (c.shift_default != null) out.sigma_shift = c.shift_default;
    if (c.audio_shift_default != null) out.audio_flow_shift = c.audio_shift_default;
    return out;
  }, [config?.models?.video_models, config?.defaults]);

  // Use project state if available, otherwise localStorage.
  // New format: tabs.video = { activeModel, modelSettings: { [task]: {...} } }
  // Old format: tabs.video = flat object (backward compat — detected by absence of modelSettings)
  const formData = useMemo(() => {
    const tabState = project?.projectState?.tabs?.video;
    if (tabState?.modelSettings) {
      const activeModel = tabState.activeModel || initialDefaults.task;
      let modelData = tabState.modelSettings[activeModel] || {};
      // A shot saved before Ref2VA took a first frame has its reference image
      // in image_path, which now means the start image.
      if (modelData.image_path && !('reference_image_path' in modelData)
          && config?.models?.video_models?.find(m => m.key === activeModel)?.supports?.includes('references')) {
        modelData = { ...modelData, reference_image_path: modelData.image_path, image_path: null };
      }
      // Family defaults sit between the global shape and this model's own saved
      // settings, so a model picked for the first time opens on its own numbers
      // while anything the user has already tuned still wins.
      return { ...initialDefaults, ...familyDefaultsFor(activeModel), ...modelData, task: activeModel };
    }
    if (tabState) {
      return { ...initialDefaults, ...familyDefaultsFor(tabState.task ?? initialDefaults.task), ...tabState };
    }
    return { ...initialDefaults, ...familyDefaultsFor(localFormData?.task ?? initialDefaults.task), ...localFormData };
  }, [project?.projectState?.tabs?.video, localFormData, initialDefaults, familyDefaultsFor, config?.models?.video_models]);

  // The selected model's hard parameter limits. Drives the frame lattice, the
  // resolution grid, which sampling controls render at all, and their ranges.
  const constraints = useMemo(() => ({
    ...DEFAULT_CONSTRAINTS,
    ...((config?.models?.video_models || []).find(m => m.key === formData.task)?.constraints || {}),
  }), [config?.models?.video_models, formData.task]);

  const hiddenControls = useMemo(
    () => new Set(constraints.hidden_controls || []),
    [constraints]
  );
  const shiftParam = constraints.shift_param ?? null;
  const audioShiftParam = constraints.audio_shift_param ?? null;
  const modelFps = constraints.fps ?? 24;
  const lattice = useMemo(() => frameLattice(constraints), [constraints]);

  // Migrate old single lora fields to loras array
  const effectiveLoras = useMemo(() => {
    if (formData.loras?.length > 0) return formData.loras;
    if (formData.lora) return [{ key: formData.lora, multiplier: formData.lora_multiplier ?? 1.0, bypass: formData.lora_bypass ?? false }];
    return [];
  }, [formData.loras, formData.lora, formData.lora_multiplier, formData.lora_bypass]);

  // Ref to track latest formData for setFormData callback
  const formDataRef = useRef(formData);
  useEffect(() => {
    formDataRef.current = formData;
  }, [formData]);

  // Ref to access current tab state in setFormData without adding it to deps
  const projectTabRef = useRef(null);
  useEffect(() => {
    projectTabRef.current = project?.projectState?.tabs?.video ?? null;
  }, [project?.projectState?.tabs?.video]);

  // Update function that writes to project or localStorage.
  // On model switch: saves current model's settings, then activates new model's saved settings.
  const setFormData = useCallback((updater) => {
    const currentData = formDataRef.current;
    const newData = typeof updater === 'function' ? updater(currentData) : updater;

    if (project?.isProjectLoaded && project?.updateTabState) {
      const currentModel = currentData.task;
      const newModel = newData.task;
      const existingModelSettings = projectTabRef.current?.modelSettings || {};

      if (newModel !== currentModel) {
        // Save current model's state, switch activeModel — formData recomputes from new model's saved settings
        project.updateTabState('video', {
          activeModel: newModel,
          modelSettings: { ...existingModelSettings, [currentModel]: currentData },
        });
      } else {
        project.updateTabState('video', {
          activeModel: currentModel,
          modelSettings: { ...existingModelSettings, [currentModel]: newData },
        });
      }
    } else {
      // No project: one flat blob, so a model switch has to re-seed the
      // sampling values itself — the per-model merge in formData only runs on
      // the project path.
      setLocalFormData(
        newData.task !== currentData.task
          ? { ...newData, ...familyDefaultsFor(newData.task) }
          : newData
      );
    }
  }, [project?.isProjectLoaded, project?.updateTabState, setLocalFormData, familyDefaultsFor]);

  // Precision is its own setting now. A preset saved before the split carried
  // precision inside it ("medium" = RAM offload + FP8 weights); convert it once
  // so both dropdowns show what will actually run.
  const precision = formData.precision || config?.models?.precision_default?.video || 'bf16';
  useEffect(() => {
    const legacy = config?.models?.legacy_vram_presets?.[formData.vram_preset];
    if (legacy) setFormData(d => ({ ...d, vram_preset: legacy[0], precision: legacy[1] }));
  }, [formData.vram_preset, config, setFormData]);

  // Apply recalled settings (history drop) that may also switch model. Through
  // setFormData a model switch loads the new model's saved settings and drops
  // everything else in the update, so here the values are written onto the
  // new model's entry in the same update that activates it.
  const applyRecalledSettings = useCallback((updates) => {
    const currentData = formDataRef.current;
    const newModel = updates.task ?? currentData.task;
    if (newModel === currentData.task) {
      setFormData(prev => ({ ...prev, ...updates }));
      return;
    }
    if (project?.isProjectLoaded && project?.updateTabState) {
      const existingModelSettings = projectTabRef.current?.modelSettings || {};
      project.updateTabState('video', {
        activeModel: newModel,
        modelSettings: {
          ...existingModelSettings,
          [currentData.task]: currentData,
          [newModel]: { ...(existingModelSettings[newModel] || {}), ...updates, task: newModel },
        },
      });
    } else {
      setLocalFormData({ ...currentData, ...familyDefaultsFor(newModel), ...updates });
    }
  }, [project?.isProjectLoaded, project?.updateTabState, setFormData, setLocalFormData, familyDefaultsFor]);

  // Frame input state (for controlled input before validation)
  const [frameInput, setFrameInput] = useState(String(formData.video_length || 81));

  // Source video metadata (populated when control_path is a video)
  const [sourceVideoInfo, setSourceVideoInfo] = useState(null);
  const [maskPainterOpen, setMaskPainterOpen] = useState(false);

  // Inpainting repaints a masked region of the control clip at the clip's
  // own size, rate and length; it excludes outpaint and extend.
  const supportsInpaint = !!videoModels.find(m => m.key === formData.task)
    ?.supports?.includes('video_inpaint');
  const inpaintOn = supportsInpaint && !!formData.inpaint;
  const maskIsVideo = /\.(mp4|mov|webm|mkv|avi|m4v)$/i.test(formData.inpaint_mask_path || '');
  // Outpainting turns the control video into the clip being extended, and the
  // output canvas is then derived from it rather than from a start image. A
  // ref as well as a value because the image/video inheritance effects below
  // resolve asynchronously and must see the current mode, not the one they
  // were created under.
  const supportsOutpaint = !!videoModels.find(m => m.key === formData.task)
    ?.supports?.includes('vace_video_mask');
  const outpaintOn = supportsOutpaint && !!formData.outpaint && !inpaintOn;
  const outpaintOnRef = useRef(outpaintOn);
  outpaintOnRef.current = outpaintOn;
  // Shot extension (LTX-2.5): the control video becomes the clip to extend,
  // and the frame count comes from it plus the seconds added.
  const supportsExtend = !!videoModels.find(m => m.key === formData.task)
    ?.supports?.includes('in_context_videos');
  const extendOn = supportsExtend && !!formData.extend && !inpaintOn;

  // Union Control on this job, from a LoRA row or added by the server (see
  // autoControlLora). In one stage it leaves small blocky patches, so it runs
  // two-stage unless that was switched off here: its own flag, because the
  // plain checkbox starts off and can't say whether anyone chose that.
  const followsControlClip = !!videoModels.find(m => m.key === formData.task)
    ?.supports?.includes('in_context_videos')
    && !!formData.control_path && !outpaintOn && !extendOn && !inpaintOn;
  // The server adds Union Control to an LTX job that has a control video and no
  // IC-LoRA row, bypassed ones included (core/ltx_control.py). Same test here,
  // to show it before the run. null = nothing is added.
  const autoControlLora = followsControlClip
    && !effectiveLoras.some(l => /(^|\/)IC_|ic-lora/i.test(l.key || l.name || l.path || ''))
    ? { key: CONTROL_LORA, known: config?.models?.loras?.find(l => l.key === CONTROL_LORA) }
    : null;
  const unionControlOn = followsControlClip && (!!autoControlLora?.known
    || effectiveLoras.some(l => !l.bypass && UNION_CONTROL.test(l.key || l.name || l.path || '')));
  // Two-stage halves the request before running its own /32 check, so the size
  // the user asks for has to be /64 or stage 1 gets rounded up inside the
  // pipeline and the clip comes back a different size than the tab displayed.
  // The runner snaps either way; matching it here keeps the number honest.
  const twoStage = !!constraints.supports_two_stage
    && (unionControlOn ? !formData.control_one_stage : !!formData.use_two_stage_pipeline);
  const spatialMultiple = (twoStage
    ? constraints.spatial_multiple_two_stage ?? constraints.spatial_multiple
    : constraints.spatial_multiple) ?? 16;

  // Metadata reload from history drag
  const [metaDragOver, setMetaDragOver] = useState(false);
  const [droppedPreview, setDroppedPreview] = useState(null);
  const [metaLoadedFrom, setMetaLoadedFrom] = useState(null);
  
  // Sync frame input when formData changes externally
  useEffect(() => {
    setFrameInput(String(formData.video_length || 81));
  }, [formData.video_length]);

  // One run per slot, so a pod job and a local one can go side by side. They
  // live above the tabs (useRuns) and go on when you switch away. This tab
  // drives the one its next job would use.
  const { video: runs, popup } = useRuns();
  const run = runOnPod && pod.connected ? runs.pod : runs.local;
  const [result, setResult] = useState(null);     // the last one, with its elapsed time

  // Saved seeds hook
  const savedSeedsHook = useSavedSeeds();

  // A result belongs to its shot
  useEffect(() => {
    setResult(null);
  }, [project?.currentFilename]);

  // Get saved preview from project or use generation result
  const previewVideo = useMemo(() => {
    if (result?.outputs?.mp4) {
      return result.outputs.mp4;
    }
    if (project?.projectState?.lastState?.lastVideoPreview) {
      return project.projectState.lastState.lastVideoPreview;
    }
    return null;
  }, [result, project?.projectState?.lastState?.lastVideoPreview]);

  // Update last state when generation completes
  const onRunResult = (result, meta) => {
    if (result.outputs?.mp4) {
      setResult({ ...result, elapsed: meta.elapsed });
      if (project?.updateLastState) {
        project.updateLastState({
          lastVideoPreview: result.outputs.mp4,
          activeTab: 'video',
        });
      }
      
      if (result.seed_used !== undefined && result.seed_used !== null) {
        setFormData(prev => ({
          ...prev,
          lastUsedSeed: result.seed_used,
        }));
      }
    }
  };
  useRunResult(runs.local, project?.currentFilename, onRunResult);
  useRunResult(runs.pod, project?.currentFilename, onRunResult);

  // The picture the output size comes from: the start image, or a Ref2VA model's
  // reference image when there is none.
  const supportsReferences = !!videoModels.find(m => m.key === formData.task)
    ?.supports?.includes('references');
  const sizeImage = formData.image_path
    || (supportsReferences ? formData.reference_image_path : null);

  // Load image dimensions when that picture changes
  useEffect(() => {
    if (sizeImage) {
      const img = new Image();
      img.onload = () => {
        // Snap up to the selected model's latent grid (/16 Wan, /32 LTX-2 and
        // MiniMax-H3). Rounding up rather than to-nearest means the frame is
        // never cropped below the source, and matches what the runner does.
        const width = snapDimension(img.width, spatialMultiple);
        const height = snapDimension(img.height, spatialMultiple);

        // The outpaint canvas owns the dimensions; a reference image is only
        // a look guide there and must not resize the job.
        if (outpaintOnRef.current) return;

        setFormData(prev => {
          // Source keeps the true image size; output is that size taken to the
          // model's chosen long edge.
          const out = applyResolutionPreset(
            img.width, img.height, prev.resolution_preset, spatialMultiple);
          return {
            ...prev,
            source_width: width,
            source_height: height,
            width: out.width,
            height: out.height,
          };
        });
      };
      img.onerror = () => {
        console.warn('Could not load image for dimension detection');
      };
      img.src = buildImageUrl(sizeImage);
    }
  }, [sizeImage, setFormData, spatialMultiple]);

  // Fetch video info when control_path changes — drives frame count inheritance
  useEffect(() => {
    if (!formData.control_path) {
      setSourceVideoInfo(null);
      return;
    }
    // Only URL-style paths lose their leading slash. A clip picked from outside
    // the project arrives as a real absolute path, and stripping that slash
    // turns it into a relative one the server cannot find — no info, so no
    // inherited frame count or dimensions.
    const cleanPath = formData.control_path
      .replace(/^\/outputs\//, '')
      .replace(/^\/(?=api\/|project-cache\/)/, '');
    fetch(`/api/video/info?path=${encodeURIComponent(cleanPath)}`)
      .then(r => r.ok ? r.json() : Promise.reject())
      .then(info => {
        setSourceVideoInfo(info);
        const base = snapFrames(info.frame_count, constraints);
        const frames = formData.trim_frames
          ? snapFrames(Math.min(base, formData.trim_frames), constraints)
          : base;
        setFrameInput(String(frames));
        setFormData(prev => {
          const next = { ...prev, video_length: frames };
          // Dimensions inherit from the source clip the same way they inherit
          // from a start image — snapped up to this model's latent grid, then
          // scaled. A start image stays the authority when the model has one
          // (Wan i2v, VACE with a reference), so this only takes over for the
          // models whose conditioning *is* the video, like Qwen-Video-Edit.
          if (!outpaintOnRef.current && !prev.image_path
              && !(supportsReferences && prev.reference_image_path) && info.width && info.height) {
            const out = applyResolutionPreset(
              info.width, info.height, prev.resolution_preset, spatialMultiple);
            next.source_width = snapDimension(info.width, spatialMultiple);
            next.source_height = snapDimension(info.height, spatialMultiple);
            next.width = out.width;
            next.height = out.height;
          }
          return next;
        });
      })
      .catch(() => setSourceVideoInfo(null));
  }, [formData.control_path, constraints]); // eslint-disable-line react-hooks/exhaustive-deps

  // Update frame count when trim changes — always derives from source when a control video is loaded
  const handleTrimChange = (value) => {
    const trimVal = value ? parseInt(value) : null;
    setFormData(prev => {
      const newData = { ...prev, trim_frames: trimVal };
      if (sourceVideoInfo) {
        const base = snapFrames(sourceVideoInfo.frame_count, constraints);
        const frames = trimVal
          ? snapFrames(Math.min(base, trimVal), constraints)
          : base;
        setFrameInput(String(frames));
        return { ...newData, video_length: frames };
      }
      return newData;
    });
  };

  // Outpaint canvas: the source clip grown to the chosen aspect and scale. It
  // is written into source_width/height so the resolution preset scales the
  // canvas exactly as it scales any other source.
  useEffect(() => {
    if (!outpaintOn || !sourceVideoInfo?.width || !sourceVideoInfo?.height) return;
    const canvas = outpaintCanvas(
      sourceVideoInfo.width, sourceVideoInfo.height,
      formData.outpaint_aspect, formData.outpaint_scale);
    const out = applyResolutionPreset(
      canvas.width, canvas.height, formData.resolution_preset, spatialMultiple);
    setFormData(prev => ({
      ...prev,
      source_width: snapDimension(canvas.width, spatialMultiple),
      source_height: snapDimension(canvas.height, spatialMultiple),
      width: out.width,
      height: out.height,
    }));
  }, [outpaintOn, sourceVideoInfo, formData.outpaint_aspect, formData.outpaint_scale,
      formData.resolution_preset, spatialMultiple]); // eslint-disable-line react-hooks/exhaustive-deps

  // Turning outpaint off hands the dimensions back to the clip itself. With a
  // start image loaded the image stays the authority, as it was before.
  const handleOutpaintToggle = (on) => {
    setFormData(prev => {
      const next = { ...prev, outpaint: on, ...(on ? { inpaint: false } : {}) };
      if (!on && !prev.image_path && sourceVideoInfo?.width && sourceVideoInfo?.height) {
        const out = applyResolutionPreset(
          sourceVideoInfo.width, sourceVideoInfo.height, prev.resolution_preset, spatialMultiple);
        next.source_width = snapDimension(sourceVideoInfo.width, spatialMultiple);
        next.source_height = snapDimension(sourceVideoInfo.height, spatialMultiple);
        next.width = out.width;
        next.height = out.height;
      }
      return next;
    });
  };

  // Re-derive output dimensions when the resolution preset changes.
  //
  // No fallback source size here on purpose. The old handler defaulted to
  // 832x480 when nothing was loaded, which silently invented an aspect ratio
  // the source did not have; with nothing loaded there is no aspect to
  // preserve, so the fields stay empty until media arrives and the inheritance
  // effects fill them in.
  const handleResolutionChange = (newPreset) => {
    setFormData(prev => {
      const next = { ...prev, resolution_preset: newPreset };
      if (prev.source_width && prev.source_height) {
        const out = applyResolutionPreset(
          prev.source_width, prev.source_height, newPreset, spatialMultiple);
        next.width = out.width;
        next.height = out.height;
      }
      return next;
    });
  };

  // Handle frame input change with validation
  const handleFrameInputChange = (value) => {
    setFrameInput(value);
  };

  // Validate and round frames on blur
  const handleFrameInputBlur = () => {
    const parsed = parseInt(frameInput) || formData.video_length || lattice.minFrames;
    const valid = snapFrames(parsed, constraints);
    setFrameInput(String(valid));
    setFormData(prev => ({ ...prev, video_length: valid }));
  };

  // Determine the seed to use based on mode
  const getEffectiveSeed = useCallback(() => {
    const mode = formData.seedMode || SEED_MODES.RANDOM;
    
    switch (mode) {
      case SEED_MODES.FIXED:
        return formData.seed;
      case SEED_MODES.RANDOM:
        return generateRandomSeed();
      case SEED_MODES.INCREMENT:
        if (formData.lastUsedSeed !== null) {
          return formData.lastUsedSeed + 1;
        }
        return formData.seed !== null ? formData.seed : generateRandomSeed();
      default:
        return formData.seed;
    }
  }, [formData.seedMode, formData.seed, formData.lastUsedSeed]);

  // --- Batch generation ---
  const buildBatchSeeds = useCallback((seedMode, startSeed, count) => {
    if (seedMode === SEED_MODES.RANDOM) {
      return Array.from({ length: count }, () => generateRandomSeed());
    }
    if (seedMode === SEED_MODES.INCREMENT) {
      const base = startSeed ?? 0;
      return Array.from({ length: count }, (_, i) => base + i);
    }
    // FIXED — same seed every time
    return Array.from({ length: count }, () => startSeed);
  }, []);

  const handleGenerate = async () => {
    const effectiveSeed = getEffectiveSeed();
    const count = formData.batchCount || 1;
    
    const basePayload = {
      ...formData,
      image_path: formData.image_path ? formData.image_path.replace(/^\/outputs\//, '') : null,
      end_image_path: formData.end_image_path ? formData.end_image_path.replace(/^\/outputs\//, '') : null,
      // Sent only to a model that reads it: the slot is hidden on the others.
      reference_image_path: supportsReferences && formData.reference_image_path
        ? formData.reference_image_path.replace(/^\/outputs\//, '')
        : null,
      control_path: formData.control_path ? formData.control_path.replace(/^\/outputs\//, '') : null,
      animate_pose_video: formData.animate_pose_video ? formData.animate_pose_video.replace(/^\/outputs\//, '') : null,
      animate_face_video: formData.animate_face_video ? formData.animate_face_video.replace(/^\/outputs\//, '') : null,
      animate_inpaint_video: formData.animate_inpaint_video ? formData.animate_inpaint_video.replace(/^\/outputs\//, '') : null,
      animate_mask_video: formData.animate_mask_video ? formData.animate_mask_video.replace(/^\/outputs\//, '') : null,
      denoising_strength: 1.0,
      // Explicit, not the spread value: the flag persists in the form when
      // the model changes, and a model without mask support rejects it.
      outpaint: outpaintOn,
      extend: extendOn,
      inpaint: inpaintOn,
      inpaint_mask_path: inpaintOn && formData.inpaint_mask_path
        ? formData.inpaint_mask_path.replace(/^\/outputs\//, '')
        : null,
      // The tab paints masks now; a box remembered from an older form would
      // otherwise still be applied, unseen.
      inpaint_rect: null,
      lora: null,
      lora_multiplier: 1.0,
      lora_bypass: undefined,
      // Don't post values the selected model has no knob for — they would only
      // land in the runner's **kwargs and then be recorded in the generation
      // metadata as settings that were never applied.
      loras: constraints.supports_lora === false ? [] : effectiveLoras,
      sigma_shift: shiftParam ? formData.sigma_shift : null,
      audio_flow_shift: audioShiftParam ? formData.audio_flow_shift : null,
      // null, not false: false would override a model entry that ships
      // two-stage on by default in its pipeline_kwargs.
      use_two_stage_pipeline: constraints.supports_two_stage
        ? twoStage
        : null,
      // Only LTX-2 and MiniMax FL2VA / Control place frames, and an end frame
      // means nothing without an end image. Rows still waiting for an image are left out.
      end_image_frame: supportsFrameIndexes && formData.end_image_path
        ? (formData.end_image_frame ?? null)
        : null,
      extra_frames: supportsFrameIndexes && placedExtraFrames.length
        ? placedExtraFrames.map(f => ({
            path: f.path.replace(/^\/outputs\//, ''),
            frame: f.frame,
          }))
        : null,
      remote: !!(runOnPod && pod.connected),
    };

    const seeds = count > 1
      ? buildBatchSeeds(formData.seedMode, effectiveSeed, count)
      : [effectiveSeed];

    try {
      await run.start({
        payloads: seeds.map(seed => ({ ...basePayload, seed })),
        submit: startVideoGeneration,
        meta: { type: 'video', shot: project?.currentFilename || null },
      });
    } catch (err) {
      console.error('Generation failed:', err);
      alert(err.message || 'Failed to start generation');
      return;
    }

    setFormData(prev => ({
      ...prev,
      lastUsedSeed: effectiveSeed,
      seed: prev.seedMode === SEED_MODES.INCREMENT ? effectiveSeed : prev.seed,
    }));
  };

  // Keyboard shortcut event listeners (dispatched by useKeyboardShortcuts in App)
  const generateRef = useRef(handleGenerate);
  // The popup on screen takes Shift+Esc for its own job (JobPopup).
  const cancel = () => { if (!popup) run.cancel(); };
  const cancelRef = useRef(cancel);
  const seedModeRef = useRef(formData.seedMode);
  useEffect(() => { generateRef.current = handleGenerate; }, [handleGenerate]);
  useEffect(() => { cancelRef.current = cancel; }, [cancel]);
  useEffect(() => { seedModeRef.current = formData.seedMode; }, [formData.seedMode]);

  useEffect(() => {
    const onGenerate = () => generateRef.current();
    const onCancel = () => cancelRef.current();
    const onSeedMode = (e) => {
      const mode = e.detail;
      if (mode === 'cycle') {
        const cycle = [SEED_MODES.RANDOM, SEED_MODES.FIXED, SEED_MODES.INCREMENT];
        const next = cycle[(cycle.indexOf(seedModeRef.current) + 1) % cycle.length];
        setFormData(prev => ({ ...prev, seedMode: next }));
      } else {
        setFormData(prev => ({ ...prev, seedMode: mode }));
      }
    };
    const onPlayPause = () => {
      const v = videoRef.current;
      if (!v) return;
      v.paused ? v.play() : v.pause();
    };
    const onStepForward = () => {
      const v = videoRef.current;
      if (!v) return;
      v.pause();
      const fps = 24;
      v.currentTime = Math.min(v.duration, v.currentTime + 1 / fps);
    };
    const onStepBack = () => {
      const v = videoRef.current;
      if (!v) return;
      v.pause();
      const fps = 24;
      v.currentTime = Math.max(0, v.currentTime - 1 / fps);
    };
    window.addEventListener('fuk-shortcut-generate', onGenerate);
    window.addEventListener('fuk-shortcut-cancel', onCancel);
    window.addEventListener('fuk-shortcut-seed-mode', onSeedMode);
    window.addEventListener('fuk-shortcut-video-play-pause', onPlayPause);
    window.addEventListener('fuk-shortcut-video-step-forward', onStepForward);
    window.addEventListener('fuk-shortcut-video-step-back', onStepBack);
    return () => {
      window.removeEventListener('fuk-shortcut-generate', onGenerate);
      window.removeEventListener('fuk-shortcut-cancel', onCancel);
      window.removeEventListener('fuk-shortcut-seed-mode', onSeedMode);
      window.removeEventListener('fuk-shortcut-video-play-pause', onPlayPause);
      window.removeEventListener('fuk-shortcut-video-step-forward', onStepForward);
      window.removeEventListener('fuk-shortcut-video-step-back', onStepBack);
    };
  }, [setFormData]);

  const handleStartImageChange = (paths) => {
    setFormData(prev => ({ ...prev, image_path: paths[0] || null }));
  };

  const handleEndImageChange = (paths) => {
    setFormData(prev => ({ ...prev, end_image_path: paths[0] || null }));
  };

  const handleReferenceImageChange = (paths) => {
    setFormData(prev => ({ ...prev, reference_image_path: paths[0] || null }));
  };

  // A still mask is stretched over the clip, so one drawn on a differently
  // shaped document would land in the wrong place. Thrown errors show under the button.
  const handlePhotoCraftMask = ({ image, mask }) => {
    const clip = sourceVideoInfo;
    if (clip?.width && clip?.height
        && Math.abs((image.width / image.height) / (clip.width / clip.height) - 1) > 0.02) {
      throw new Error(`The PhotoCraft document (${image.width}×${image.height}) isn't the clip's shape `
        + `(${clip.width}×${clip.height}). Paint the mask on a frame of the clip.`);
    }
    setFormData(prev => ({ ...prev, inpaint_mask_path: mask.url }));
  };

  const updateExtraFrame = (i, patch) => {
    setFormData(prev => ({
      ...prev,
      extra_frames: (prev.extra_frames || []).map((f, j) => (j === i ? { ...f, ...patch } : f)),
    }));
  };

  const addExtraFrame = () => {
    setFormData(prev => ({
      ...prev,
      // Midway is as good a first guess as any, and never collides with
      // the start or the default end frame.
      extra_frames: [
        ...(prev.extra_frames || []),
        { path: null, frame: Math.floor(Math.max(0, (prev.video_length ?? 1) - 1) / 2) },
      ],
    }));
  };

  const removeExtraFrame = (i) => {
    setFormData(prev => ({
      ...prev,
      extra_frames: (prev.extra_frames || []).filter((_, j) => j !== i),
    }));
  };

  const handleControlPathChange = (paths) => {
    setFormData(prev => ({ ...prev, control_path: paths[0] || null }));
  };

  const handleAnimatePoseVideoChange = (paths) => {
    setFormData(prev => ({ ...prev, animate_pose_video: paths[0] || null }));
  };

  const handleAnimateFaceVideoChange = (paths) => {
    setFormData(prev => ({ ...prev, animate_face_video: paths[0] || null }));
  };

  const handleAnimateInpaintVideoChange = (paths) => {
    setFormData(prev => ({ ...prev, animate_inpaint_video: paths[0] || null }));
  };

  const handleAnimateMaskVideoChange = (paths) => {
    setFormData(prev => ({ ...prev, animate_mask_video: paths[0] || null }));
  };

  // Check if task requires images or control video — always check both model supports and task
  // name so neither source alone can cause a false negative during config load or key mismatches.
  const selectedModel = videoModels.find(m => m.key === formData.task);
  const modelSupports = selectedModel?.supports || [];
  // Each pipeline family names its conditioning differently, but they all
  // arrive over the same three form fields (image_path, end_image_path,
  // control_path), so the gating maps every family's vocabulary onto those:
  //   Wan      input_image / vace_reference_image / vace_video / end_image
  //   LTX-2    input_images (first + optional last frame) /
  //            in_context_videos (IC-LoRA driver)
  //   MiniMax  keyframes (first+last, and frames between) / references
  //            (Ref2VA: first+last, a reference clip, and a subject image in
  //            reference_image_path) /
  //            control_video (Fun ControlNet-Union)
  //   Qwen-VE  edit_video (the clip being edited — the only truly mandatory one)
  const requiresControlVideo = modelSupports.includes('vace_video')
    || modelSupports.includes('in_context_videos')
    || modelSupports.includes('references')
    || modelSupports.includes('edit_video')
    || modelSupports.includes('control_video')
    || formData.task?.includes('-FC');
  const isFunControl = modelSupports.includes('vace_video')
    || modelSupports.includes('control_video')
    || formData.task?.includes('-FC');

  // The video slot means something different per family, and only Wan's is
  // actually required, so it is labelled from the model rather than assumed.
  const videoSlot = inpaintOn
    ? {
        label: 'Source Clip',
        required: true,
        help: 'The clip to repaint. The output keeps its size, frame rate, '
            + 'length and soundtrack; only the masked area changes.',
      }
    : extendOn
    ? {
        label: 'Source Clip',
        required: true,
        help: 'The shot to extend. Its last (or first) few seconds are held as '
            + 'context and only the new seconds are generated, sound included; '
            + 'the result is the whole clip plus the new part.',
      }
    : outpaintOn
    ? {
        label: 'Source Video',
        required: true,
        help: 'The clip to extend. It is placed on the larger canvas untouched '
            + 'and the model fills in the area around it.',
      }
    : modelSupports.includes('edit_video')
    ? {
        label: 'Source Video',
        required: true,
        help: 'The clip to edit. This model cannot generate from scratch — the '
            + 'prompt describes the change to make to this footage. Edited in '
            + '45-frame chunks; the prompt applies to all of them.',
      }
    : modelSupports.includes('in_context_videos')
    ? {
        label: 'In-Context Video',
        required: false,
        help: 'A depth, canny or pose clip to follow: Union Control is added for '
            + 'it automatically. For another use, add that IC-LoRA instead '
            + '(Layout-To-Render, Day-To-Night, Clean Plate...). With no Start '
            + 'Image, size and length come from this clip.',
      }
    : modelSupports.includes('references')
    ? {
        label: 'Reference Video',
        required: false,
        help: 'A clip to take motion, an effect or a look from: <Video 1> in the '
            + 'prompt, and <Audio 1> for its sound. Add a Start and End Image to '
            + 'apply its effect to them, and say in the prompt what to take.',
      }
    : modelSupports.includes('control_video')
    ? {
        label: 'Control Video',
        required: true,
        help: 'Structure to follow — canny, depth, hed, mlsd or pose, whichever '
            + 'the clip already holds. Must be at 24fps: frames are read as '
            + 'they come, so a 30fps source plays back fast. Short clips hold '
            + 'their last frame, long ones are truncated.',
      }
    : {
        label: 'Control Video',
        required: true,
        help: 'Video or image sequence for pose/motion control',
      };
  const requiresStartImage = modelSupports.includes('input_image')
    || modelSupports.includes('vace_reference_image')
    || modelSupports.includes('input_images')
    || modelSupports.includes('keyframes')
    || modelSupports.includes('references')
    || formData.task?.includes('i2v')
    || formData.task?.includes('flf2v')
    || formData.task?.includes('inp')
    || modelSupports.includes('animate_pose_video');
  // MiniMax FL2VA interpolates between a first and last frame, the same shape
  // as Wan's flf2v, and Ref2VA can do so alongside its references. LTX-2 takes a last frame too, as a soft target.
  const requiresEndImage = modelSupports.includes('end_image')
    || modelSupports.includes('keyframes')
    || modelSupports.includes('references')
    || modelSupports.includes('input_images')
    || formData.task?.includes('flf2v');

  const requiresAnimatePoseVideo = modelSupports.includes('animate_pose_video');
  const requiresAnimateFaceVideo = modelSupports.includes('animate_face_video');
  const requiresAnimateInpaintVideo = modelSupports.includes('animate_inpaint_video');
  const requiresAnimateMaskVideo = modelSupports.includes('animate_mask_video');

  // Showing a slot is not the same as demanding it. MiniMax generates happily
  // from a prompt alone — keyframes and references are both optional — so
  // gating Generate on an image would block valid work.
  const imageInputsOptional = modelSupports.includes('keyframes')
    || modelSupports.includes('references')
    || outpaintOn
    || extendOn
    || inpaintOn;
  // LTX-2 still needs its first frame, but the last one is a bonus.
  const endImageOptional = imageInputsOptional
    || modelSupports.includes('input_images');

  // LTX-2's start image and in-context video are an either/or: some IC-LoRAs
  // (Day-To-Night, Clean Plate, Deblur...) work on footage alone and have no
  // first frame to give, and the pipeline denoises from noise without one.
  // Either input satisfies Generate; with only the clip, size and length are
  // already inherited from it.
  const startImageOrVideo = modelSupports.includes('in_context_videos') && !outpaintOn && !extendOn && !inpaintOn;
  const hasStartImageOrVideo = !!formData.image_path || !!formData.control_path;
  const startImageReady = imageInputsOptional
    || !requiresStartImage
    || !!formData.image_path
    || (startImageOrVideo && !!formData.control_path);
  // The label each slot shows for that either/or: both read as "one of
  // these" until one is filled, then the other is plainly optional.
  const eitherOrTag = (otherName) => (hasStartImageOrVideo
    ? <span className="fuk-label-description">(Optional)</span>
    : <span className="fuk-label-required">(Required, or {otherName})</span>);

  // LTX-2 and MiniMax FL2VA place each conditioning image on its own frame: the
  // start image is always frame 0, the end image defaults to the last frame but can
  // move, and extra keyframes go wherever they are put. Indexes are clamped
  // into the clip the same way the runner clamps them, so a clash shown here
  // is exactly the one the runner would refuse.
  const supportsFrameIndexes = (modelSupports.includes('input_images')
    || modelSupports.includes('keyframes')) && !extendOn && !inpaintOn;
  const isLtxFrames = modelSupports.includes('input_images');
  const lastFrameIndex = Math.max(0, (formData.video_length ?? 1) - 1);
  const clampFrame = (f) => Math.min(Math.max(f, 0), lastFrameIndex);
  const placedExtraFrames = (formData.extra_frames || [])
    .filter(f => f.path && Number.isInteger(f.frame));
  const usedFrames = [
    ...(formData.image_path ? [0] : []),
    ...(formData.end_image_path ? [clampFrame(formData.end_image_frame ?? lastFrameIndex)] : []),
    ...placedExtraFrames.map(f => clampFrame(f.frame)),
  ];
  const clashingFrames = supportsFrameIndexes
    ? [...new Set(usedFrames.filter((f, i) => usedFrames.indexOf(f) !== i))]
    : [];
  const frameTime = (f) => `${(f / modelFps).toFixed(2)}s`;

  // Same aspect at full scale leaves no padding for the model to fill.
  const outpaintSourceRatio = sourceVideoInfo?.width && sourceVideoInfo?.height
    ? sourceVideoInfo.width / sourceVideoInfo.height
    : null;
  const outpaintNothingToFill = outpaintOn && outpaintSourceRatio != null
    && (formData.outpaint_scale ?? 1) >= 1
    && (!formData.outpaint_aspect
        || Math.abs(formData.outpaint_aspect - outpaintSourceRatio) < 0.01);
  // The canvas is derived from the clip's own size, so without it there are no
  // dimensions to post.
  const outpaintSourceUnread = outpaintOn && !!formData.control_path && !outpaintSourceRatio;

  // Preview of the extension's frame layout — the same arithmetic as
  // ltx_extend.plan_extension, which has the final say. The join sits on a
  // latent boundary, so the new part rounds up to the 8-frame grid.
  const extendAfter = formData.extend_direction !== 'before';
  const extendPlan = (() => {
    if (!extendOn || !sourceVideoInfo?.frame_count || !sourceVideoInfo?.fps) return null;
    const fps = Math.max(1, Math.round(sourceVideoInfo.fps));
    const src = sourceVideoInfo.frame_count;
    const secs = Number(formData.extend_seconds) || 0;
    if (secs <= 0 || src < 9) return null;
    const wantedNew = Math.max(1, Math.ceil(secs * fps));
    const wantedCtx = Math.min(src, Math.max(1,
      Math.round((Number(formData.extend_context_seconds) || 3) * fps)));
    const added = extendAfter
      ? 8 * Math.ceil(wantedNew / 8)
      : 8 * Math.ceil(Math.max(0, wantedNew - 1) / 8) + 1;
    const context = extendAfter
      ? 8 * Math.max(1, Math.floor((wantedCtx - 1) / 8)) + 1
      : 8 * Math.max(1, Math.floor(wantedCtx / 8));
    return { fps, src, added, context, canvas: added + context, output: src + added };
  })();
  const extendSourceTooShort = extendOn && !!sourceVideoInfo?.frame_count
    && sourceVideoInfo.frame_count < 9;
  const outpaintAspects = [
    ...(config?.defaults?.aspect_ratios || []).map(a => ({ label: a.label, ratio: a.ratio })),
    { label: '4:5 (Portrait)', ratio: 0.8 },
    { label: '9:16 (Vertical)', ratio: 0.5625 },
  ];
  const startImageLabel = requiresAnimatePoseVideo ? 'Reference Image' : 'Start Image';

  // What a Ref2VA prompt calls each input. The runner numbers them in this order
  // (MiniMaxH3PipelineRunner._prompt_labels), so the numbers move as slots fill.
  const promptLabels = supportsReferences
    ? [
        ...[
          [formData.image_path, 'Start Image'],
          [formData.end_image_path, 'End Image'],
          [formData.reference_image_path, 'Reference Image'],
        ].filter(([path]) => path).map(([, name], i) => `${name} = <Picture ${i + 1}>`),
        ...(formData.control_path ? ['Reference Video = <Video 1>'] : []),
      ]
    : [];
  
  // Calculate whether current frame input sits on the selected model's lattice
  const parsedFrames = parseInt(frameInput);
  const validFrameCount = snapFrames(
    Number.isNaN(parsedFrames) ? (formData.video_length || lattice.minFrames) : parsedFrames,
    constraints
  );
  const currentFrameValid = !Number.isNaN(parsedFrames) && parsedFrames === validFrameCount;
  
  // Calculate CSS variable for dynamic aspect ratio
  const aspectRatioStyle = { '--preview-aspect': `${formData.width || 832} / ${formData.height || 480}` };

  // Reload generation settings from a history item dropped onto the preview panel
  const handleMetaDrop = useCallback(async (e) => {
    e.preventDefault();
    setMetaDragOver(false);

    const fukGenData = e.dataTransfer.getData('application/x-fuk-generation');
    if (!fukGenData) return;

    let gen;
    try { gen = JSON.parse(fukGenData); } catch { return; }

    try {
      const res = await fetch(`${API_URL}/project/generations/${encodeURIComponent(gen.id)}/metadata`);
      if (!res.ok) return;
      const meta = await res.json();

      const updates = {};
      // Restore the RAW draft (with #markers intact), not the resolved string —
      // the resolved `prompt` has mood + expanded markers baked in, which would
      // re-bake into the editable field and stack "Mood: …" on the next gen.
      const draftPrompt = meta.prompt_source || meta.prompt;
      if (draftPrompt)                     updates.prompt              = draftPrompt;
      if (meta.negative_prompt)            updates.negative_prompt     = meta.negative_prompt;
      // Video model is stored as 'model' but the tab uses 'task'. Only video
      // models — an image gen dropped here keeps the current one.
      if (meta.model && videoModels.some(m => m.key === meta.model)) updates.task = meta.model;
      if (meta.guidance_scale != null)     updates.guidance_scale      = meta.guidance_scale;
      if (meta.infer_steps != null)        updates.steps               = meta.infer_steps;
      if (meta.video_length != null)       updates.video_length        = meta.video_length;
      if (meta.loras?.length > 0) {
        // A LoRA the server added comes back by itself while there is a control video.
        updates.loras = meta.loras.filter(l => !l.auto);
      } else if (meta.lora != null) {
        updates.loras = [{ key: meta.lora, multiplier: meta.lora_multiplier ?? 1.0 }];
      }
      if (meta.sigma_shift != null)        updates.sigma_shift         = meta.sigma_shift;
      if (meta.switch_dit_boundary != null) updates.switch_dit_boundary = meta.switch_dit_boundary;
if (meta.denoising_strength != null) updates.denoising_strength  = meta.denoising_strength;
      if (meta.sliding_window_size != null)   updates.sliding_window_size   = meta.sliding_window_size;
      if (meta.sliding_window_stride != null) updates.sliding_window_stride = meta.sliding_window_stride;
      // Restored explicitly rather than via the `!= null` idiom above: null is
      // the meaningful "cache off" value, so a baseline run must clear it.
      if ('tea_cache_l1_thresh' in meta) updates.tea_cache_l1_thresh = meta.tea_cache_l1_thresh;
      // The runner records which schedule ran, not the flag that asked for it,
      // so a recalled generation restores the mode even when it came from the
      // model entry rather than this control.
      if ('sampling_mode' in meta) {
        updates.use_two_stage_pipeline = meta.sampling_mode === 'two-stage';
        updates.control_one_stage = meta.sampling_mode !== 'two-stage'
          && !!meta.loras?.some(l => UNION_CONTROL.test(l.key || l.name || ''));
      }
      if (meta.seed != null) {
        updates.seed     = meta.seed;
        updates.seedMode = SEED_MODES.FIXED;
      }
      if (meta.image_size?.[0] && meta.image_size?.[1]) {
        updates.source_width  = meta.image_size[0];
        updates.source_height = meta.image_size[1];
        updates.width         = meta.image_size[0];
        updates.height        = meta.image_size[1];
      }
      // Restore animate video inputs if present
      if (meta.animate_pose_video)    updates.animate_pose_video    = meta.animate_pose_video;
      if (meta.animate_face_video)    updates.animate_face_video    = meta.animate_face_video;
      if (meta.animate_inpaint_video) updates.animate_inpaint_video = meta.animate_inpaint_video;
      if (meta.animate_mask_video)    updates.animate_mask_video    = meta.animate_mask_video;

      applyRecalledSettings(updates);

      if (meta.video_length != null) setFrameInput(String(meta.video_length));

      const previewPath = gen.preview || gen.path;
      setDroppedPreview(previewPath ? buildImageUrl(previewPath) : null);
      setMetaLoadedFrom(gen.name || gen.id?.split('/').pop() || 'history');

    } catch (err) {
      console.error('[VideoTab] Metadata reload failed:', err);
    }
  }, [applyRecalledSettings, videoModels]);

  return (
    <>
      {/* Preview Area — also acts as metadata drop target */}
      <div
        className={`fuk-preview-area ${metaDragOver ? 'meta-drag-over' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setMetaDragOver(true); }}
        onDragLeave={() => setMetaDragOver(false)}
        onDrop={handleMetaDrop}
      >
        <div className="fuk-preview-single">
          {/* droppedPreview takes priority — shows reference gen while settings are loaded */}
          {droppedPreview ? (
            <div className="fuk-preview-container fuk-preview-container--meta">
              {droppedPreview.includes('.mp4') || droppedPreview.includes('.webm') ? (
                <video
                  src={droppedPreview}
                  muted
                  loop
                  autoPlay
                  playsInline
                  className="fuk-preview-media fuk-preview-media--meta"
                />
              ) : (
                <img
                  src={droppedPreview}
                  alt="Loaded from history"
                  className="fuk-preview-media fuk-preview-media--meta"
                />
              )}
              <div className="fuk-preview-info">
                <div className="fuk-preview-info-row">
                  <span className="fuk-meta-loaded-badge">↩ Settings from: {metaLoadedFrom}</span>
                  <button
                    className="fuk-meta-dismiss"
                    onClick={() => { setDroppedPreview(null); setMetaLoadedFrom(null); }}
                    title="Dismiss"
                  >×</button>
                </div>
              </div>
            </div>
          ) : previewVideo ? (
            <div className="fuk-preview-container">
              <video
                ref={videoRef}
                src={buildImageUrl(previewVideo)}
                controls
                muted
                loop
                autoPlay
                className="fuk-preview-media"
              />
              <div className="fuk-preview-info">
                <div className="fuk-preview-info-row">
                  <span>{formData.width}×{formData.height}</span>
                  <span>•</span>
                  <span>{formData.video_length} frames ({getFrameDuration(formData.video_length, modelFps)})</span>
                  <span>•</span>
                  <span>{formData.steps} steps</span>
                  {result?.outputs?.mp4 && (
                    <>
                      <span>•</span>
                      <span className="fuk-status-complete">
                        <CheckCircle className="fuk-icon--sm" />
                        {formatTime(result.elapsed ?? 0)}
                      </span>
                    </>
                  )}
                  {result?.seed_used && (
                    <>
                      <span>•</span>
                      <span className="fuk-seed-display">Seed: {result.seed_used}</span>
                    </>
                  )}
                </div>
              </div>
            </div>
          ) : (
            <div 
              className="fuk-placeholder-card fuk-placeholder-card--ratio"
              style={aspectRatioStyle}
            >
              <div className="fuk-placeholder">
                <Film className="fuk-placeholder-icon" />
                <p className="fuk-placeholder-text">
                  {formData.width || '---'} × {formData.height || '---'} × {formData.video_length} frames
                </p>
                <p className="fuk-placeholder-subtext">
                  {formData.source_width ? `Source: ${formData.source_width}×${formData.source_height}` : 'Upload image to set dimensions'}
                </p>
                <p className="fuk-placeholder-subtext fuk-meta-hint">
                  Drop a history item here to reload its settings
                </p>
              </div>
            </div>
          )}
        </div>
        {metaDragOver && (
          <div className="fuk-meta-drop-overlay">
            <span>Load Settings</span>
          </div>
        )}

        <PromptPanel
          prompt={formData.prompt}
          negativePrompt={formData.negative_prompt}
          onChange={(keyOrPatch, value) => setFormData(prev => (
            typeof keyOrPatch === 'object' && keyOrPatch !== null
              ? { ...prev, ...keyOrPatch }
              : { ...prev, [keyOrPatch]: value }
          ))}
          model={formData.task}
          modelPipeline={selectedModel?.pipeline}
          loras={effectiveLoras}
          mode="video"
          framing={formData.framing}
        />
      </div>

      {/* Settings Area */}
      <div className="fuk-settings-area">
        <div className="fuk-settings-grid">
          {/* Input Images Card */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">
              {requiresAnimatePoseVideo ? 'Animate Inputs' : isFunControl ? 'Control Inputs' : 'Input Images'}
            </h3>

            {/* Control Video — Wan VACE/Fun-Control, or an LTX-2 in-context driver */}
            {requiresControlVideo && (
              <div className="fuk-form-group-compact">
                <label className="fuk-label">
                  {videoSlot.label}{' '}
                  {startImageOrVideo
                    ? eitherOrTag('a Start Image')
                    : videoSlot.required
                    ? <span className="fuk-label-required">(Required)</span>
                    : <span className="fuk-label-description">(Optional)</span>}
                </label>
                <MediaUploader
                  images={formData.control_path ? [formData.control_path] : []}
                  onImagesChange={handleControlPathChange}
                  multiple={false}
                  accept="all"
                  label="Drop video or click to browse"
                />
                <p className="fuk-help-text">{videoSlot.help}</p>
              </div>
            )}

            {/* Outpaint — VACE with a mask: extend the control clip's frame */}
            {supportsOutpaint && (
              <div className="fuk-form-group-compact">
                <label className="fuk-checkbox-group">
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={!!formData.outpaint}
                    onChange={(e) => handleOutpaintToggle(e.target.checked)}
                  />
                  <div>
                    <span className="fuk-label" title="Extend the clip past its own frame instead of using it as a structure guide. The original footage is pasted back over the result, so only the new area is generated.">
                      Outpaint <Info className="fuk-label-info" />
                    </span>
                  </div>
                </label>
              </div>
            )}
            {outpaintOn && (
              <>
                <div className="fuk-form-pair">
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label">Output Aspect</label>
                    <select
                      className="fuk-select"
                      value={formData.outpaint_aspect ?? ''}
                      onChange={(e) => setFormData({
                        ...formData,
                        outpaint_aspect: e.target.value === '' ? null : parseFloat(e.target.value)
                      })}
                    >
                      <option value="">Same as source</option>
                      {outpaintAspects.map(a => (
                        <option key={a.ratio} value={a.ratio}>{a.label}</option>
                      ))}
                    </select>
                  </div>
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label" title="How much of the fitted size the source keeps. 1 touches the canvas on its tight axis; lower pulls the camera back and leaves room on every side.">
                      Source Scale <Info className="fuk-label-info" />
                    </label>
                    <input
                      type="number"
                      className="fuk-input"
                      value={formData.outpaint_scale ?? 1}
                      onChange={(e) => setFormData({
                        ...formData,
                        outpaint_scale: e.target.value ? parseFloat(e.target.value) : 1
                      })}
                      step={0.05}
                      min={0.2}
                      max={1}
                    />
                  </div>
                </div>
                <div className="fuk-form-pair">
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label" title="Where the source sits across the canvas. 0 = left, 0.5 = centred, 1 = right.">
                      Horizontal <Info className="fuk-label-info" />
                    </label>
                    <input
                      type="number"
                      className="fuk-input"
                      value={formData.outpaint_align_x ?? 0.5}
                      onChange={(e) => setFormData({
                        ...formData,
                        outpaint_align_x: e.target.value ? parseFloat(e.target.value) : 0
                      })}
                      step={0.1}
                      min={0}
                      max={1}
                    />
                  </div>
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label" title="Where the source sits down the canvas. 0 = top, 0.5 = centred, 1 = bottom.">
                      Vertical <Info className="fuk-label-info" />
                    </label>
                    <input
                      type="number"
                      className="fuk-input"
                      value={formData.outpaint_align_y ?? 0.5}
                      onChange={(e) => setFormData({
                        ...formData,
                        outpaint_align_y: e.target.value ? parseFloat(e.target.value) : 0
                      })}
                      step={0.1}
                      min={0}
                      max={1}
                    />
                  </div>
                </div>
                <div className="fuk-form-group-compact">
                  <label className="fuk-label" title="Pixels over which the original footage fades into the generated area, measured inward from the source edge. 0 = hard edge.">
                    Edge Feather (px) <Info className="fuk-label-info" />
                  </label>
                  <input
                    type="number"
                    className="fuk-input"
                    value={formData.outpaint_feather ?? 16}
                    onChange={(e) => setFormData({
                      ...formData,
                      outpaint_feather: e.target.value ? parseInt(e.target.value) : 0
                    })}
                    step={4}
                    min={0}
                    max={128}
                  />
                </div>
                {outpaintSourceUnread && (
                  <p className="fuk-help-text fuk-help-text--warning">
                    <AlertCircle className="fuk-icon--sm" />
                    Could not read the source video's size — the canvas cannot be worked out.
                  </p>
                )}
                {outpaintNothingToFill && (
                  <p className="fuk-help-text fuk-help-text--warning">
                    <AlertCircle className="fuk-icon--sm" />
                    Nothing to fill — pick a different output aspect or lower the source scale.
                  </p>
                )}
              </>
            )}

            {/* Extend — LTX-2.5 retake on a longer canvas: add seconds to a shot */}
            {supportsExtend && (
              <div className="fuk-form-group-compact">
                <label className="fuk-checkbox-group">
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={!!formData.extend}
                    onChange={(e) => setFormData(prev => ({
                      ...prev, extend: e.target.checked,
                      ...(e.target.checked ? { inpaint: false } : {}),
                    }))}
                  />
                  <div>
                    <span className="fuk-label" title="Add seconds after the end of a clip, or before its start. The clip's own frames and sound are held as context and only the new part is generated, so motion and audio carry on across the join. No LoRA needed.">
                      Extend clip <Info className="fuk-label-info" />
                    </span>
                  </div>
                </label>
              </div>
            )}
            {extendOn && (
              <>
                <div className="fuk-form-pair">
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label">Direction</label>
                    <select
                      className="fuk-select"
                      value={formData.extend_direction || 'after'}
                      onChange={(e) => setFormData(prev => ({ ...prev, extend_direction: e.target.value }))}
                    >
                      <option value="after">After the end</option>
                      <option value="before">Before the start</option>
                    </select>
                  </div>
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label">Seconds to add</label>
                    <input
                      type="number"
                      className="fuk-input"
                      value={formData.extend_seconds ?? ''}
                      onChange={(e) => setFormData(prev => ({
                        ...prev,
                        extend_seconds: e.target.value === '' ? null : parseFloat(e.target.value),
                      }))}
                      step={0.5}
                      min={0.5}
                      max={20}
                    />
                  </div>
                </div>
                <div className="fuk-form-group-compact">
                  <label className="fuk-label" title="How much of the source, next to the join, the model sees. More gives it more motion and sound to continue from, at the cost of a longer canvas to denoise.">
                    Context (seconds) <Info className="fuk-label-info" />
                  </label>
                  <input
                    type="number"
                    className="fuk-input"
                    value={formData.extend_context_seconds ?? ''}
                    onChange={(e) => setFormData(prev => ({
                      ...prev,
                      extend_context_seconds: e.target.value === '' ? null : parseFloat(e.target.value),
                    }))}
                    step={0.5}
                    min={0.5}
                    max={10}
                  />
                </div>
                {extendSourceTooShort && (
                  <p className="fuk-help-text fuk-help-text--warning">
                    <AlertCircle className="fuk-icon--sm" />
                    The source is too short to extend — it needs at least 9 frames.
                  </p>
                )}
                <p className="fuk-help-text">
                  Describe what happens in the new part only; the clip already
                  carries the scene. Start/end images are not used while extending.
                </p>
              </>
            )}

            {/* Inpaint — repaint a masked region of the source clip */}
            {supportsInpaint && (
              <div className="fuk-form-group-compact">
                <label className="fuk-checkbox-group">
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={!!formData.inpaint}
                    onChange={(e) => setFormData(prev => ({
                      ...prev, inpaint: e.target.checked,
                      // Two-stage is how Lightricks run the In/Outpainting LoRA.
                      ...(e.target.checked ? { outpaint: false, extend: false,
                        ...(constraints.supports_two_stage ? { use_two_stage_pipeline: true } : {}) } : {}),
                    }))}
                  />
                  <div>
                    <span className="fuk-label" title={formData.task?.startsWith('ltx')
                      ? 'Repaint a masked region (subtitles, a logo, an object) across the whole clip. LTX uses the In/Outpainting IC-LoRA, added automatically. Everything outside the mask, and the soundtrack, is the source\'s own.'
                      : 'Repaint a masked region (subtitles, a logo, an object) across the whole clip with VACE. Everything outside the mask, and the soundtrack, is the source\'s own.'}>
                      Inpaint <Info className="fuk-label-info" />
                    </span>
                  </div>
                </label>
              </div>
            )}
            {inpaintOn && (
              <>
                <div className="fuk-form-group-compact">
                  <label className="fuk-label" title="White is repainted, black is kept. Paint one over the clip (it applies to every frame), or load a mask image, or a mask video for something that moves (frame for frame, as long as the source).">
                    Mask <span className="fuk-label-required">(Required)</span> <Info className="fuk-label-info" />
                  </label>
                  <MediaUploader
                    images={formData.inpaint_mask_path ? [formData.inpaint_mask_path] : []}
                    onImagesChange={(paths) => setFormData(prev => ({ ...prev, inpaint_mask_path: paths[0] || null }))}
                    multiple={false}
                    accept="all"
                    detectSequences={false}
                    label="Drop a mask image or video, or click to browse"
                  />
                  <button
                    type="button"
                    className="fuk-btn fuk-btn-secondary fuk-btn-full fuk-mt-2"
                    onClick={() => setMaskPainterOpen(true)}
                    disabled={!formData.control_path}
                    title={!formData.control_path ? 'Load the source clip first' : (maskIsVideo
                      ? 'Paint a still mask over the clip. It replaces the mask video.'
                      : 'Paint the mask over the clip, scrubbing to check every frame')}
                  >
                    {formData.inpaint_mask_path && !maskIsVideo ? 'Edit Mask' : 'Paint Mask'}
                  </button>
                  <PhotoCraftButton mode="mask" onPulled={handlePhotoCraftMask} />
                </div>
                <p className="fuk-help-text">
                  Prompt: describe what belongs in the masked area, as if
                  the scene never had anything over it, e.g. "dark grey metal
                  grille of horizontal slats". Don't describe the edit:
                  "remove subtitles" asks the model for subtitles. Leave
                  Mood off, since camera-move words fight the real footage.
                </p>
                <div className="fuk-form-pair">
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label" title="Grow the mask by this many pixels (at source size), so anti-aliased edges, outlines and drop shadows of the text are inside it.">
                      Grow Mask (px) <Info className="fuk-label-info" />
                    </label>
                    <input
                      type="number" className="fuk-input" min={0} max={128} step={2}
                      value={formData.inpaint_dilate ?? 12}
                      onChange={(e) => setFormData(prev => ({ ...prev, inpaint_dilate: e.target.value === '' ? null : parseInt(e.target.value, 10) }))}
                    />
                  </div>
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label" title="Extra pixels past the mask over which the repaint blends into the original. Raise it if the edge of the patch shows.">
                      Blend (px) <Info className="fuk-label-info" />
                    </label>
                    <input
                      type="number" className="fuk-input" min={0} max={256} step={4}
                      value={formData.inpaint_blend ?? 16}
                      onChange={(e) => setFormData(prev => ({ ...prev, inpaint_blend: e.target.value === '' ? null : parseInt(e.target.value, 10) }))}
                    />
                  </div>
                </div>
                <div className="fuk-form-pair">
                  <div className="fuk-form-group-compact">
                    <label className="fuk-checkbox-group" title="Send the model only the area around the mask, at up to native resolution, instead of the whole frame scaled down. Faster and sharper for small masks like subtitles.">
                      <input
                        type="checkbox" className="fuk-checkbox"
                        checked={formData.inpaint_crop ?? true}
                        onChange={(e) => setFormData(prev => ({ ...prev, inpaint_crop: e.target.checked }))}
                      />
                      <span className="fuk-label">Crop to mask <Info className="fuk-label-info" /></span>
                    </label>
                    <label className="fuk-checkbox-group" title="Scale a small crop up to the model's full resolution, so a thin area gets real detail. Slower (roughly 2-3x for subtitle-sized masks); turn off for a quick test.">
                      <input
                        type="checkbox" className="fuk-checkbox"
                        checked={formData.inpaint_upscale ?? true}
                        disabled={!(formData.inpaint_crop ?? true)}
                        onChange={(e) => setFormData(prev => ({ ...prev, inpaint_upscale: e.target.checked }))}
                      />
                      <span className="fuk-label">Full detail <Info className="fuk-label-info" /></span>
                    </label>
                  </div>
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label" title="Pixels of scene kept around the mask in the crop, so the model sees what it is continuing.">
                      Context (px) <Info className="fuk-label-info" />
                    </label>
                    <input
                      type="number" className="fuk-input" min={0} max={1024} step={16}
                      value={formData.inpaint_context ?? 128}
                      disabled={!(formData.inpaint_crop ?? true)}
                      onChange={(e) => setFormData(prev => ({ ...prev, inpaint_context: e.target.value === '' ? null : parseInt(e.target.value, 10) }))}
                    />
                  </div>
                </div>
                <div className="fuk-form-pair">
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label" title="Where to start in the clip. With a length set, only that range is processed and written — handy for a test before the whole clip.">
                      Start (s) <Info className="fuk-label-info" />
                    </label>
                    <input
                      type="number" className="fuk-input" min={0} step={1}
                      value={formData.inpaint_start_seconds ?? 0}
                      onChange={(e) => setFormData(prev => ({ ...prev, inpaint_start_seconds: e.target.value === '' ? 0 : parseFloat(e.target.value) }))}
                    />
                  </div>
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label" title="How many seconds to process. Empty = to the end of the clip.">
                      Length (s) <Info className="fuk-label-info" />
                    </label>
                    <input
                      type="number" className="fuk-input" min={0} step={1}
                      placeholder="whole clip"
                      value={formData.inpaint_seconds ?? ''}
                      onChange={(e) => setFormData(prev => ({ ...prev, inpaint_seconds: e.target.value === '' ? null : parseFloat(e.target.value) }))}
                    />
                  </div>
                </div>
                <div className="fuk-form-pair">
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label" title="Frames per model window. Empty = as many as fit the model's budget at this crop size. Longer windows mean fewer seams but more VRAM.">
                      Window (frames) <Info className="fuk-label-info" />
                    </label>
                    <input
                      type="number" className="fuk-input" min={17} max={241} step={8}
                      placeholder="auto"
                      value={formData.inpaint_window_frames ?? ''}
                      onChange={(e) => setFormData(prev => ({ ...prev, inpaint_window_frames: e.target.value === '' ? null : parseInt(e.target.value, 10) }))}
                    />
                  </div>
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label" title="H.264 mp4 always. ProRes adds a ProRes 422 HQ .mov master beside it, with the source's audio.">
                      Output <Info className="fuk-label-info" />
                    </label>
                    <select
                      className="fuk-select"
                      value={formData.inpaint_codec || 'h264'}
                      onChange={(e) => setFormData(prev => ({ ...prev, inpaint_codec: e.target.value }))}
                    >
                      <option value="h264">H.264 mp4</option>
                      <option value="prores">H.264 + ProRes 422 HQ</option>
                    </select>
                  </div>
                </div>
              </>
            )}

            {/* Animate Pose Video */}
            {requiresAnimatePoseVideo && (
              <div className="fuk-form-group-compact">
                <label className="fuk-label">
                  Pose Video <span className="fuk-label-required">(Required)</span>
                </label>
                <MediaUploader
                  images={formData.animate_pose_video ? [formData.animate_pose_video] : []}
                  onImagesChange={handleAnimatePoseVideoChange}
                  multiple={false}
                  accept="all"
                  label="Drop video or click to browse"
                />
                <p className="fuk-help-text">
                  Pose keypoints video for animation control
                </p>
              </div>
            )}

            {/* Animate Face Video */}
            {requiresAnimateFaceVideo && (
              <div className="fuk-form-group-compact fuk-mt-4">
                <label className="fuk-label">
                  Face Video <span className="fuk-label-required">(Required)</span>
                </label>
                <MediaUploader
                  images={formData.animate_face_video ? [formData.animate_face_video] : []}
                  onImagesChange={handleAnimateFaceVideoChange}
                  multiple={false}
                  accept="all"
                  label="Drop video or click to browse"
                />
                <p className="fuk-help-text">
                  Facial animation video for expression control
                </p>
              </div>
            )}

            {/* Animate Inpaint Video (Replace mode only) */}
            {requiresAnimateInpaintVideo && (
              <div className="fuk-form-group-compact fuk-mt-4">
                <label className="fuk-label">
                  Inpaint Video <span className="fuk-label-description">(Optional for Replace)</span>
                </label>
                <MediaUploader
                  images={formData.animate_inpaint_video ? [formData.animate_inpaint_video] : []}
                  onImagesChange={handleAnimateInpaintVideoChange}
                  multiple={false}
                  accept="all"
                  label="Drop video or click to browse"
                />
                <p className="fuk-help-text">
                  Inpaint content video for texture replacement
                </p>
              </div>
            )}

            {/* Animate Mask Video (Replace mode only) */}
            {requiresAnimateMaskVideo && (
              <div className="fuk-form-group-compact fuk-mt-4">
                <label className="fuk-label">
                  Mask Video <span className="fuk-label-description">(Optional for Replace)</span>
                </label>
                <MediaUploader
                  images={formData.animate_mask_video ? [formData.animate_mask_video] : []}
                  onImagesChange={handleAnimateMaskVideoChange}
                  multiple={false}
                  accept="all"
                  label="Drop video or click to browse"
                />
                <p className="fuk-help-text">
                  Mask video for selective replacement areas
                </p>
              </div>
            )}

            {/* Start Image - for I2V modes (optional in Fun Control, required for Animate).
                Hidden while extending: the source clip is the only input then. */}
            {(extendOn || inpaintOn) ? null : (requiresStartImage || isFunControl) ? (
              <>
                {/* MiniMax-H3 Ref2VA — a picture of the subject, apart from the clip's own frames */}
                {supportsReferences && (
                  <div className="fuk-form-group-compact fuk-mt-4">
                    <label className="fuk-label">
                      Reference Image{' '}
                      <span className="fuk-label-description">(Optional)</span>
                    </label>
                    <MediaUploader
                      images={formData.reference_image_path ? [formData.reference_image_path] : []}
                      onImagesChange={handleReferenceImageChange}
                      multiple={false}
                      accept="all"
                    />
                    <PhotoCraftButton onPulled={(url) => handleReferenceImageChange([url])} />
                    <p className="fuk-help-text">
                      A subject or look to use, not a frame of the clip
                    </p>
                  </div>
                )}

                <div className={`fuk-form-group-compact ${(requiresControlVideo || requiresAnimatePoseVideo) ? 'fuk-mt-4' : ''}`}>
                  <label className="fuk-label">
                    {startImageLabel}{' '}
                    {startImageOrVideo
                      ? eitherOrTag('an In-Context Video')
                      : (isFunControl || imageInputsOptional)
                      ? <span className="fuk-label-description">(Optional)</span>
                      : <span className="fuk-label-required">(Required)</span>}
                  </label>
                  <MediaUploader
                    images={formData.image_path ? [formData.image_path] : []}
                    onImagesChange={handleStartImageChange}
                    multiple={false}
                    accept="all"
                  />
                  <PhotoCraftButton onPulled={(url) => handleStartImageChange([url])} />
                  {formData.source_width && (
                    <p className="fuk-help-text">
                      Detected: {formData.source_width} × {formData.source_height}
                    </p>
                  )}
                </div>

                {requiresEndImage && (
                  <div className="fuk-form-group-compact fuk-mt-4">
                    <label className="fuk-label">
                      End Image{' '}
                      {endImageOptional
                        ? <span className="fuk-label-description">(Optional)</span>
                        : <span className="fuk-label-required">(Required for FLF2V)</span>}
                    </label>
                    <MediaUploader
                      images={formData.end_image_path ? [formData.end_image_path] : []}
                      onImagesChange={handleEndImageChange}
                      multiple={false}
                      accept="all"
                    />
                    <PhotoCraftButton onPulled={(url) => handleEndImageChange([url])} />
                    {supportsFrameIndexes && formData.end_image_path && (
                      <div className="fuk-form-group-compact fuk-mt-2">
                        <label className="fuk-label" title={`Which frame the end image lands on. Leave empty for the last frame.${isLtxFrames ? ' Anywhere but frame 0 it is a soft target the clip moves toward, not a pinned frame.' : ' The clip carries on by itself after it.'}`}>
                          End Frame <Info className="fuk-label-info" />
                        </label>
                        <input
                          type="number"
                          className="fuk-input"
                          value={formData.end_image_frame ?? ''}
                          placeholder={`last (${lastFrameIndex})`}
                          onChange={(e) => setFormData(prev => ({
                            ...prev,
                            end_image_frame: e.target.value === '' ? null : parseInt(e.target.value, 10),
                          }))}
                          step={1}
                          min={0}
                          max={lastFrameIndex}
                        />
                        <p className="fuk-help-text">
                          {frameTime(clampFrame(formData.end_image_frame ?? lastFrameIndex))} into the clip
                        </p>
                      </div>
                    )}
                  </div>
                )}

                {promptLabels.length > 0 && (
                  <p className="fuk-help-text fuk-mt-2">
                    In the prompt: {promptLabels.join(', ')}
                  </p>
                )}

                {/* LTX-2 and MiniMax extra keyframes — images pinned to frames in between */}
                {supportsFrameIndexes && (
                  <div className="fuk-form-group-compact fuk-mt-4">
                    <label className="fuk-label" title={`More images for the clip to pass through, each on its own frame.${isLtxFrames ? ' Like the end image they steer rather than pin, so expect the clip to land near them, not on them exactly.' : ''}`}>
                      Keyframes <span className="fuk-label-description">(Optional)</span>{' '}
                      <Info className="fuk-label-info" />
                    </label>
                    {(formData.extra_frames || []).map((f, i) => (
                      <div key={i} className="fuk-mt-2">
                        <div className="fuk-form-pair">
                          <div className="fuk-form-group-compact">
                            <label className="fuk-label">Frame</label>
                            <input
                              type="number"
                              className="fuk-input"
                              value={f.frame ?? ''}
                              onChange={(e) => updateExtraFrame(i, {
                                frame: e.target.value === '' ? null : parseInt(e.target.value, 10),
                              })}
                              step={1}
                              min={0}
                              max={lastFrameIndex}
                            />
                          </div>
                          <div className="fuk-form-group-compact">
                            <label className="fuk-label">&nbsp;</label>
                            <button
                              type="button"
                              className="fuk-btn fuk-btn-secondary fuk-btn-sm"
                              onClick={() => removeExtraFrame(i)}
                            >
                              Remove
                            </button>
                          </div>
                        </div>
                        <MediaUploader
                          images={f.path ? [f.path] : []}
                          onImagesChange={(paths) => updateExtraFrame(i, { path: paths[0] || null })}
                          multiple={false}
                          accept="all"
                        />
                        <PhotoCraftButton onPulled={(url) => updateExtraFrame(i, { path: url })} />
                        {Number.isInteger(f.frame) && (
                          <p className="fuk-help-text">
                            {f.frame > lastFrameIndex
                              ? `Past the last frame (${lastFrameIndex}) — will be placed on it`
                              : `${frameTime(clampFrame(f.frame))} into the clip`}
                          </p>
                        )}
                      </div>
                    ))}
                    <button
                      type="button"
                      className="fuk-btn fuk-btn-secondary fuk-btn-sm fuk-mt-2"
                      onClick={addExtraFrame}
                    >
                      Add Keyframe
                    </button>
                    {clashingFrames.length > 0 && (
                      <p className="fuk-help-text fuk-help-text--warning">
                        <AlertCircle className="fuk-icon--sm" />
                        Two images on frame {clashingFrames.join(', ')} — each needs its own frame
                      </p>
                    )}
                  </div>
                )}

              </>
            ) : (
              <div className="fuk-empty-state">
                <Film className="fuk-empty-state-icon" />
                <p className="fuk-empty-state-text">
                  Select an I2V, FLF2V, Animate, Fun Control, LTX-2<br />or MiniMax-H3 model to enable control inputs
                </p>
              </div>
            )}
          </div>
          
          {/* Video Settings Card */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">Video Settings</h3>
            
            <div className="fuk-form-group-compact">
              <label className="fuk-label">Model</label>
              <select
                className="fuk-select"
                value={formData.task}
                onChange={(e) => setFormData({...formData, task: e.target.value})}
              >
                {videoModels.length > 0 ? (
                  videoModels.map(model => (
                    <option key={model.key} value={model.key}>{model.description}</option>
                  ))
                ) : (
                  <>
                    <option value="i2v-A14B">Wan 2.2 I2V (Recommended)</option>
                    <option value="i2v-14B">Wan 2.1 I2V</option>
                    <option value="flf2v-14B">Wan 2.1 FLF2V (First+Last Frame)</option>
                    <option value="i2v-14B-FC">Wan 2.1 I2V Fun Control</option>
                  </>
                )}
              </select>
            </div>
            
            {!inpaintOn && (
            <div className="fuk-form-group-compact">
              <label className="fuk-label">
                Resolution
                {formData.source_width && (
                  <span className="fuk-label-description">
                    (from {formData.source_width}×{formData.source_height})
                  </span>
                )}
              </label>
              <select
                className="fuk-select"
                value={formData.resolution_preset ?? ''}
                onChange={(e) => handleResolutionChange(
                  e.target.value === '' ? null : parseInt(e.target.value, 10))}
              >
                {resolutionPresets.map(rp => (
                  <option key={rp.value ?? 'source'} value={rp.value ?? ''}>{rp.label}</option>
                ))}
              </select>
              <p className="fuk-help-text fuk-mt-1">
                → {formData.width || '---'} × {formData.height || '---'}
              </p>
              {!formData.source_width && (
                <p className="fuk-help-text fuk-help-text--warning">
                  <AlertCircle className="fuk-icon--sm" />
                  {videoSlot.required
                    ? 'Load a source video to auto-detect dimensions'
                    : 'Upload a start image to auto-detect dimensions'}
                </p>
              )}
            </div>
            )}

            {inpaintOn ? (
            <div className="fuk-form-group-compact">
              <label className="fuk-label">Size &amp; Frames</label>
              <p className="fuk-help-text">
                {sourceVideoInfo?.width
                  ? <>Output matches the source: {sourceVideoInfo.width}×{sourceVideoInfo.height},
                      {' '}{sourceVideoInfo.frame_count} frames @ {sourceVideoInfo.fps?.toFixed(3)}fps
                      {formData.inpaint_seconds ? ` (${formData.inpaint_seconds}s from ${formData.inpaint_start_seconds || 0}s)` : ''}.
                      The model runs on the area around the mask, in overlapping windows.</>
                  : 'Output matches the source clip: its size, frame rate and length.'}
              </p>
            </div>
            ) : extendOn ? (
            <div className="fuk-form-group-compact">
              <label className="fuk-label">Frames</label>
              <p className="fuk-help-text">
                {extendPlan
                  ? <>Generates {extendPlan.canvas} frames: {extendPlan.context} of
                      context + {extendPlan.added} new
                      ({getFrameDuration(extendPlan.added, extendPlan.fps)}). Output
                      {' '}{extendPlan.output} frames
                      ≈ {getFrameDuration(extendPlan.output, extendPlan.fps)} @ {extendPlan.fps}fps.</>
                  : 'Set by the source clip plus the seconds added.'}
              </p>
            </div>
            ) : (
            <div className="fuk-form-group-compact">
              <label className="fuk-label">
                Frames
                <span className="fuk-label-description">
                  (must be {lattice.factor}n+{lattice.remainder})
                </span>
                {sourceVideoInfo && (
                  <span className="fuk-label-description">
                    · Source: {sourceVideoInfo.frame_count} @ {sourceVideoInfo.fps.toFixed(1)}fps
                  </span>
                )}
              </label>

              <div className="fuk-input-inline">
                <input
                  type="number"
                  className={`fuk-input fuk-input--w-80 ${!currentFrameValid ? 'fuk-input--warning' : ''}`}
                  value={frameInput}
                  onChange={(e) => handleFrameInputChange(e.target.value)}
                  onBlur={handleFrameInputBlur}
                  min={lattice.minFrames}
                  max={241}
                  step={lattice.factor}
                />
                <span className="fuk-input-result">
                  ≈ {getFrameDuration(formData.video_length, modelFps)} @ {modelFps}fps
                </span>
                {sourceVideoInfo && (
                  <>
                    <label className="fuk-label fuk-label--nowrap">Trim to</label>
                    <input
                      type="number"
                      className="fuk-input fuk-input--w-80"
                      value={formData.trim_frames ?? ''}
                      onChange={(e) => handleTrimChange(e.target.value)}
                      placeholder="∞"
                      min={lattice.minFrames}
                      step={lattice.factor}
                    />
                  </>
                )}
              </div>
              {!currentFrameValid && (
                <p className="fuk-help-text fuk-help-text--info">
                  Will round up to {validFrameCount} frames ({getFrameDuration(validFrameCount, modelFps)})
                </p>
              )}
            </div>
            )}

            {!hiddenControls.has('sliding_window') && (
            <div className="fuk-form-pair">
              <div className="fuk-form-group-compact">
                <label className="fuk-label" title="Number of frames per sliding window chunk. Leave blank to disable.">
                  Window Size <Info className="fuk-label-info" />
                </label>
                <input
                  type="number"
                  className="fuk-input"
                  value={formData.sliding_window_size ?? ''}
                  onChange={(e) => setFormData({
                    ...formData,
                    sliding_window_size: e.target.value ? parseInt(e.target.value) : null
                  })}
                  placeholder="disabled"
                  step={1}
                  min={1}
                />
              </div>
              <div className="fuk-form-group-compact">
                <label className="fuk-label" title="Step size between sliding windows. Leave blank to disable.">
                  Window Stride <Info className="fuk-label-info" />
                </label>
                <input
                  type="number"
                  className="fuk-input"
                  value={formData.sliding_window_stride ?? ''}
                  onChange={(e) => setFormData({
                    ...formData,
                    sliding_window_stride: e.target.value ? parseInt(e.target.value) : null
                  })}
                  placeholder="disabled"
                  step={1}
                  min={1}
                />
              </div>
            </div>
            )}

            {constraints.supports_lora !== false && (
            <div className="fuk-form-group-compact">
              <div className="lora-header">
                <label className="fuk-label">LoRA</label>
                <button
                  type="button"
                  className="lora-add-btn"
                  onClick={() => setFormData({...formData, loras: [...effectiveLoras, { key: '', multiplier: 1.0 }]})}
                >+ Add</button>
              </div>
              {effectiveLoras.map((entry, idx) => (
                <div key={idx} className={`lora-row${entry.bypass ? ' lora-row--bypassed' : ''}`}>
                  <select
                    className="fuk-select lora-row-select"
                    value={entry.key || ''}
                    onChange={(e) => {
                      const selected = config?.models?.loras?.find(l => (typeof l === 'string' ? l : l.key) === e.target.value);
                      const strength = (selected && typeof selected !== 'string' && selected.default_strength != null)
                        ? selected.default_strength
                        : entry.multiplier;
                      const updated = effectiveLoras.map((l, i) => i === idx ? { ...l, key: e.target.value, multiplier: strength } : l);
                      setFormData({...formData, loras: updated});
                    }}
                  >
                    <option value="">None</option>
                    {config?.models?.loras
                      ?.filter(l => {
                        // A curated entry's "model" is a list — one LoRA often
                        // applies to several registry keys — while a scanned one
                        // has no model at all and is offered everywhere. The
                        // selected model key is formData.task here, not
                        // formData.model: this tab names the field after the
                        // generation task.
                        if (typeof l === 'string' || !l.model) return true;
                        const models = Array.isArray(l.model) ? l.model : [l.model];
                        return models.includes(formData.task);
                      })
                      .map((lora, i) => (
                      <option key={typeof lora === 'string' ? lora : lora.key || i} value={typeof lora === 'string' ? lora : lora.key}>
                        {typeof lora === 'string' ? lora : (lora.name || lora.description || lora.key) + (lora.size_mb ? ` (${lora.size_mb}MB)` : '')}
                      </option>
                    ))}
                  </select>
                  <input
                    type="number"
                    className="fuk-input lora-row-multiplier"
                    value={entry.multiplier}
                    onChange={(e) => {
                      const updated = effectiveLoras.map((l, i) => i === idx ? { ...l, multiplier: parseFloat(e.target.value) } : l);
                      setFormData({...formData, loras: updated});
                    }}
                    step={0.05}
                    min={0}
                    max={2}
                  />
                  <button
                    type="button"
                    title={entry.bypass ? 'Enable LoRA' : 'Bypass LoRA'}
                    className={`lora-row-btn${entry.bypass ? ' lora-row-btn--active' : ''}`}
                    onClick={() => {
                      const updated = effectiveLoras.map((l, i) => i === idx ? { ...l, bypass: !l.bypass } : l);
                      setFormData({...formData, loras: updated});
                    }}
                  >⊘</button>
                  <button
                    type="button"
                    className="lora-row-btn"
                    onClick={() => setFormData({...formData, loras: effectiveLoras.filter((_, i) => i !== idx)})}
                  >×</button>
                </div>
              ))}
              {autoControlLora?.known && (
                <div className="lora-row">
                  <span className="lora-row-auto" title="The control video needs an in-context LoRA to have an effect. Edit adds it to the list, where you can change its strength or bypass it.">
                    {autoControlLora.known.name} · {(autoControlLora.known.default_strength ?? 1).toFixed(2)} (added for the control video)
                  </span>
                  <button
                    type="button"
                    className="lora-row-btn"
                    onClick={() => setFormData({...formData, loras: [...effectiveLoras, {
                      key: autoControlLora.key,
                      multiplier: autoControlLora.known.default_strength ?? 1.0,
                    }]})}
                  >Edit</button>
                </div>
              )}
              {autoControlLora && !autoControlLora.known && config?.models?.loras && (
                <p className="fuk-help-text fuk-help-text--warning">
                  The control video needs an in-context LoRA to have an effect. Download
                  IC_Union_Control in the Model Manager, or add another IC-LoRA.
                </p>
              )}
            </div>
            )}
          </div>

          {/* Generation Parameters Card */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">Generation</h3>
            
            <div className="fuk-form-group-compact">
              <label className="fuk-label">Steps</label>
              <div className="fuk-radio-group">
                <label className="fuk-radio-option">
                  <input
                    type="radio"
                    className="fuk-radio"
                    checked={formData.stepsMode === 'preset' && formData.steps === 20}
                    onChange={() => setFormData({...formData, stepsMode: 'preset', steps: 20})}
                  />
                  <span className="fuk-radio-label">20</span>
                </label>
                
                <label className="fuk-radio-option">
                  <input
                    type="radio"
                    className="fuk-radio"
                    checked={formData.stepsMode === 'preset' && formData.steps === 40}
                    onChange={() => setFormData({...formData, stepsMode: 'preset', steps: 40})}
                  />
                  <span className="fuk-radio-label">40</span>
                </label>
                
                <label className="fuk-radio-option">
                  <input
                    type="radio"
                    className="fuk-radio"
                    checked={formData.stepsMode === 'custom'}
                    onChange={() => setFormData({...formData, stepsMode: 'custom'})}
                  />
                  <span className="fuk-radio-label">Custom:</span>
                </label>
                
                <input
                  type="number"
                  className="fuk-input fuk-input--w-80"
                  value={formData.steps}
                  onChange={(e) => setFormData({...formData, stepsMode: 'custom', steps: parseInt(e.target.value)})}
                  disabled={formData.stepsMode !== 'custom'}
                  min={1}
                  max={100}
                />
              </div>
            </div>
            
            <div className="fuk-form-pair">
              <div className="fuk-form-group-compact">
                <label
                  className="fuk-label"
                  title={constraints.cfg_min >= 1 && constraints.cfg_max <= 10 && constraints.cfg_min === 1
                    ? 'Classifier-free guidance. 1.0 disables CFG (and the negative prompt with it) — which is what MiniMax-H3 ships as its default.'
                    : 'Classifier-free guidance strength.'}
                >
                  Guidance Scale <Info className="fuk-label-info" />
                </label>
                <input
                  type="number"
                  className="fuk-input"
                  value={formData.guidance_scale}
                  onChange={(e) => setFormData({...formData, guidance_scale: parseFloat(e.target.value)})}
                  step={0.5}
                  min={constraints.cfg_min ?? 1}
                  max={constraints.cfg_max ?? 15}
                />
              </div>
              {/* LTX-2 derives its noise schedule from sequence length and takes
                  no shift argument, so the control is absent rather than inert. */}
              {shiftParam && (
              <div className="fuk-form-group-compact">
                <label className="fuk-label" title={constraints.shift_help || 'Controls sampling timestep distribution.'}>
                  {constraints.shift_label || 'Sigma Shift'} <Info className="fuk-label-info" />
                </label>
                <input
                  type="number"
                  className="fuk-input"
                  value={formData.sigma_shift ?? constraints.shift_default ?? ''}
                  onChange={(e) => setFormData({...formData, sigma_shift: parseFloat(e.target.value)})}
                  step={constraints.shift_step ?? 0.5}
                  min={constraints.shift_min ?? 1}
                  max={constraints.shift_max ?? 10}
                />
              </div>
              )}
              {/* MiniMax-H3 denoises picture and sound together on two
                  schedules, so the audio branch has its own shift. */}
              {audioShiftParam && (
              <div className="fuk-form-group-compact">
                <label className="fuk-label" title={constraints.audio_shift_help || 'Noise-schedule shift for the audio branch.'}>
                  {constraints.audio_shift_label || 'Audio Shift'} <Info className="fuk-label-info" />
                </label>
                <input
                  type="number"
                  className="fuk-input"
                  value={formData.audio_flow_shift ?? constraints.audio_shift_default ?? ''}
                  onChange={(e) => setFormData({...formData, audio_flow_shift: parseFloat(e.target.value)})}
                  step={constraints.audio_shift_step ?? 0.5}
                  min={constraints.audio_shift_min ?? 1}
                  max={constraints.audio_shift_max ?? 10}
                />
              </div>
              )}
            </div>

            {(!hiddenControls.has('switch_dit_boundary') || !hiddenControls.has('tea_cache')) && (
            <div className="fuk-form-pair">
              {!hiddenControls.has('switch_dit_boundary') && (
              <div className="fuk-form-group-compact">
                <label className="fuk-label" title="Timestep fraction (×1000) where Wan 2.2 switches from the high-noise DiT to the low-noise DiT. Higher = more steps on the high-noise expert. Dual-DiT (A14B) models only. Default: 0.875">
                  DiT Switch Boundary <Info className="fuk-label-info" />
                </label>
                <input
                  type="number"
                  className="fuk-input"
                  value={formData.switch_dit_boundary}
                  onChange={(e) => setFormData({...formData, switch_dit_boundary: parseFloat(e.target.value)})}
                  step={0.025}
                  min={0}
                  max={1}
                />
              </div>
              )}
              {!hiddenControls.has('tea_cache') && (
              <div className="fuk-form-group-compact">
                <label className="fuk-label" title="TeaCache: skips the DiT forward pass on steps whose timestep embedding is close enough to the previous one. Blank = off. Lower = more conservative, higher = faster but risks motion stutter. Try 0.08–0.15 before going higher. Unvalidated on our shots — A/B against a blank run before trusting it on a final.">
                  TeaCache Threshold <Info className="fuk-label-info" />
                </label>
                <input
                  type="number"
                  className="fuk-input"
                  value={formData.tea_cache_l1_thresh ?? ''}
                  onChange={(e) => setFormData({
                    ...formData,
                    tea_cache_l1_thresh: e.target.value ? parseFloat(e.target.value) : null
                  })}
                  placeholder="off"
                  step={0.01}
                  min={0}
                  max={1}
                />
              </div>
              )}
            </div>
            )}
            {!hiddenControls.has('tea_cache') && formData.tea_cache_l1_thresh != null && (
              <p className="fuk-help-text fuk-help-text--info">
                TeaCache on — speed/quality tradeoff is unvalidated on our shots.
                Watch the DiT switch step for artifacts.
              </p>
            )}

            {constraints.supports_two_stage && (
            <div className="fuk-form-group-compact">
              <label className="fuk-checkbox-group">
                <input
                  type="checkbox"
                  className="fuk-checkbox"
                  checked={twoStage}
                  onChange={(e) => setFormData({...formData, ...(unionControlOn
                    ? { control_one_stage: !e.target.checked }
                    : { use_two_stage_pipeline: e.target.checked })})}
                />
                <div>
                  <span className="fuk-label" title="Denoise at half width and height, upscale the latent, then refine at full size for a fixed 3 steps at CFG 1.0 through the distilled LoRA. Roughly 3x faster than one-stage at the same requested size. Not a free win: the refine pass gives the picture a different character, so A/B it against a one-stage run on the same seed before using it on a final.">
                    Two-Stage Sampling <Info className="fuk-label-info" />
                  </span>
                </div>
              </label>
            </div>
            )}
            {twoStage && (
              <p className="fuk-help-text fuk-help-text--info">
                Output size snaps to /{spatialMultiple}; stage 1 renders at half
                of it, then a 3-step refine at CFG 1.0 runs through the distilled
                LoRA. {unionControlOn
                  ? 'On because of Union Control, which can leave small blocky patches in one stage.'
                  : 'Faster, but a different look — A/B on the same seed first.'}
              </p>
            )}
            {constraints.supports_two_stage && unionControlOn && !twoStage && (
              <p className="fuk-help-text fuk-help-text--warning">
                Union Control can leave small blocky patches in one stage. If you see
                them, tick Two-Stage or lower its strength to about 0.5.
              </p>
            )}

            <div className="fuk-form-group-compact">
              <label className="fuk-label">VRAM Management</label>
              <select
                className="fuk-select"
                value={formData.vram_preset || 'low'}
                onChange={(e) => setFormData({...formData, vram_preset: e.target.value})}
              >
                {(config?.models?.vram_presets || []).map(preset => (
                  <option key={preset.key} value={preset.key} title={preset.description}>
                    {preset.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="fuk-form-group-compact">
              <label className="fuk-label">Precision</label>
              <select
                className="fuk-select"
                value={precision}
                onChange={(e) => setFormData({...formData, precision: e.target.value})}
              >
                {(config?.models?.precisions || []).map(p => (
                  <option key={p.key} value={p.key} title={p.description}>
                    {p.label}
                  </option>
                ))}
              </select>
              {precision !== 'bf16' && (
                <p className="fuk-help-text fuk-mt-1">
                  {(config?.models?.precisions || []).find(p => p.key === precision)?.description}
                </p>
              )}
            </div>

          </div>

          {/* Seed Control Card */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">Seed Control</h3>
            <SeedControl
              seed={formData.seed}
              seedMode={formData.seedMode || SEED_MODES.RANDOM}
              lastUsedSeed={formData.lastUsedSeed}
              model={formData.task}
              prompt={formData.prompt}
              savedSeeds={savedSeedsHook.getSeedsForModel(formData.task)}
              isSeedSaved={savedSeedsHook.isSeedSaved}
              onSeedChange={(seed) => setFormData({...formData, seed})}
              onSeedModeChange={(seedMode) => setFormData({...formData, seedMode})}
              onSaveSeed={(seed, note) => savedSeedsHook.saveSeed(formData.task, seed, note)}
              onRemoveSeed={savedSeedsHook.removeSeed}
              onSelectSavedSeed={(seed) => setFormData({...formData, seed})}
            />
          </div>

        </div>
      </div>
      {/* Footer */}
      <Footer
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        generating={run.generating}
        onGenerate={handleGenerate}
        onCancel={run.cancel}
        canGenerate={(!!formData.prompt || inpaintOn)
          && startImageReady
          && (endImageOptional || !requiresEndImage || !!formData.end_image_path)
          && (!requiresAnimatePoseVideo || !!formData.animate_pose_video)
          && (!requiresAnimateFaceVideo || !!formData.animate_face_video)
          // A video slot the model marks required really is required — VACE's
          // control video, Qwen-Video-Edit's source clip. Without this the tab
          // would post a job with no conditioning and no inherited dimensions,
          // which fails at the request schema rather than anywhere useful.
          // Optional slots (LTX-2 in-context, MiniMax references) are exempt,
          // since videoSlot.required is false for those.
          && (!requiresControlVideo || !videoSlot.required || !!formData.control_path)
          && !outpaintNothingToFill
          && !outpaintSourceUnread
          && (!extendOn || (Number(formData.extend_seconds) > 0 && !extendSourceTooShort))
          && (!inpaintOn || (!!formData.control_path && !!formData.inpaint_mask_path))
          && clashingFrames.length === 0}
        generateLabel={runOnPod && pod.connected ? 'Generate on Pod' : 'Generate Video'}
        podToggle={{ checked: runOnPod, onChange: setRunOnPod, connected: !!pod.connected }}
        generatingLabel={run.batch.total > 1 ? `Generating ${run.batch.index + 1}/${run.batch.total}...` : 'Generating...'}
        batchCount={formData.batchCount}
        onBatchCountChange={(val) => setFormData(prev => ({ ...prev, batchCount: val }))}
      />

      {maskPainterOpen && formData.control_path && (
        <MaskPainter
          video
          imagePath={formData.control_path}
          maskPath={maskIsVideo ? null : (formData.inpaint_mask_path || null)}
          onSave={(url) => {
            setFormData(prev => ({ ...prev, inpaint_mask_path: url }));
            setMaskPainterOpen(false);
          }}
          onClose={() => setMaskPainterOpen(false)}
        />
      )}
    </>
  );
}