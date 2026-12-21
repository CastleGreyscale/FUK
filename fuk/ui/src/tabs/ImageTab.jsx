/**
 * Image Generation Tab
 * Main UI for Qwen image generation
 * 
 * Defaults flow: config.defaults.image -> project state overwrites
 */

import { useEffect, useCallback, useMemo, useRef, useState } from 'react';
import { Camera, CheckCircle, X, Pipeline, FolderOpen } from '../../src/components/Icons';
import MediaUploader from '../components/MediaUploader';
import ZoomableImage from '../components/ZoomableImage';
import SeedControl from '../components/SeedControl';
import GenerationModal from '../components/GenerationModal';
import MaskPainter from '../components/MaskPainter';
import PhotoCraftButton from '../components/PhotoCraftButton';
import PhotoCraftCard from '../components/PhotoCraftCard';
import { pullEligenFromPhotoCraft, sendToPhotoCraft } from '../utils/photocraftApi';
import { useGeneration } from '../hooks/useGeneration';
// [LAYER STACK DISABLED]
// import LayerStackPanel from '../components/LayerStackPanel';
// import { initStack } from '../utils/layerStackApi';
import { useLocalStorage } from '../../src/hooks/useLocalStorage';
import { browseFiles, browseDirectory } from '../utils/fileBrowser';
import { useSavedSeeds } from '../hooks/useSavedSeeds';
import { startImageGeneration } from '../../src/utils/api';
import { calculateDimensions, formatTime } from '../utils/helpers.js';
import { 
  buildImageUrl, 
  SEED_MODES, 
  generateRandomSeed,
  API_URL,
} from '../../src/utils/constants';
import Footer from '../components/Footer';
import PromptPanel from '../components/PromptPanel';

export default function ImageTab({ config, activeTab, setActiveTab, project }) {
  // Get defaults from backend config
  const imageDefaults = config?.defaults?.image || {};
  const aspectRatios = config?.defaults?.aspect_ratios || [];
  
  // Model metadata from config
  const imageModels = config?.models?.image_models || [];
  
  // Helper: find selected model entry and check supports
  const getSelectedModel = (modelKey) => {
    return imageModels.find(m => m.key === modelKey || m.aliases?.includes(modelKey));
  };
  const modelSupports = (modelKey, feature) => {
    const model = getSelectedModel(modelKey);
    return model?.supports?.includes(feature) || false;
  };
  
  // Resolve a model key or alias to a canonical key (for dropdown matching)
  const resolveModelKey = (modelKey) => {
    if (!modelKey || !imageModels.length) return modelKey;
    if (imageModels.find(m => m.key === modelKey)) return modelKey;
    const aliased = imageModels.find(m => m.aliases?.includes(modelKey));
    return aliased ? aliased.key : modelKey;
  };
  
  // Initial defaults come entirely from backend config
  // These are the values used when no project is loaded and no localStorage exists
  const initialDefaults = useMemo(() => ({
    prompt: imageDefaults.prompt ?? '',
    negative_prompt: imageDefaults.negative_prompt ?? '',
    model: imageDefaults.model ?? 'qwen_image',
    width: imageDefaults.width ?? 1280,
    aspectRatio: imageDefaults.aspectRatio ?? '1.78:1',
    steps: imageDefaults.steps ?? 20,
    stepsMode: imageDefaults.stepsMode ?? 'preset',
    guidance_scale: imageDefaults.guidance_scale ?? 5,
    loras: imageDefaults.loras ?? (imageDefaults.lora ? [{ key: imageDefaults.lora, multiplier: imageDefaults.lora_multiplier ?? 1.0 }] : []),
    seed: imageDefaults.seed ?? null,
    seedMode: imageDefaults.seedMode ?? SEED_MODES.RANDOM,
    lastUsedSeed: imageDefaults.lastUsedSeed ?? null,
    output_format: imageDefaults.output_format ?? 'png',
    edit_strength: imageDefaults.edit_strength ?? 0.85,
    detail_bias: imageDefaults.detail_bias ?? 0.9,
    exponential_shift_mu: imageDefaults.exponential_shift_mu ?? null,
    control_image_paths: imageDefaults.control_image_paths ?? [],
    eligen_source: imageDefaults.eligen_source ?? '',
    eligen_alpha: imageDefaults.eligen_alpha ?? 1.0,
    control_scale: imageDefaults.control_scale ?? 1.0,
    control_refine_drop_lora: imageDefaults.control_refine_drop_lora ?? true,
    control_refine_denoise: imageDefaults.control_refine_denoise ?? 0.4,
    control_defer_loras: imageDefaults.control_defer_loras ?? false,
    inpaint_image_path: imageDefaults.inpaint_image_path ?? '',
    inpaint_mask_path: imageDefaults.inpaint_mask_path ?? '',
    inpaint_feather: imageDefaults.inpaint_feather ?? 16,
    inpaint_preserve: imageDefaults.inpaint_preserve ?? true,
    vram_preset: config?.models?.vram_preset_default ?? 'low',
    precision: config?.models?.precision_default?.image ?? 'bf16',
    batchCount: 1,
  }), [imageDefaults]);
  
  // Fallback localStorage for when no project is loaded
  const [localFormData, setLocalFormData] = useLocalStorage('fuk_image_settings', initialDefaults);

  // Use project state if available, otherwise localStorage.
  // New format: tabs.image = { activeModel, modelSettings: { [key]: {...} } }
  // Old format: tabs.image = flat object (backward compat — detected by absence of modelSettings)
  const formData = useMemo(() => {
    const tabState = project?.projectState?.tabs?.image;
    if (tabState?.modelSettings) {
      const activeModel = tabState.activeModel || initialDefaults.model;
      const modelData = tabState.modelSettings[activeModel] || {};
      return { ...initialDefaults, ...modelData, model: activeModel };
    }
    if (tabState) {
      return { ...initialDefaults, ...tabState };
    }
    return { ...initialDefaults, ...localFormData };
  }, [project?.projectState?.tabs?.image, localFormData, initialDefaults]);

  // Migrate old lora/lora_multiplier fields from saved state to loras array
  const effectiveLoras = useMemo(() => {
    if (formData.loras?.length > 0) return formData.loras;
    if (formData.lora) return [{ key: formData.lora, multiplier: formData.lora_multiplier ?? 1.0 }];
    return [];
  }, [formData.loras, formData.lora, formData.lora_multiplier]);

  // Ref to track latest formData for setFormData callback
  const formDataRef = useRef(formData);
  useEffect(() => {
    formDataRef.current = formData;
  }, [formData]);

  // Ref to access current tab state in setFormData without adding it to deps
  const projectTabRef = useRef(null);
  useEffect(() => {
    projectTabRef.current = project?.projectState?.tabs?.image ?? null;
  }, [project?.projectState?.tabs?.image]);

  // Resolve alias model values to canonical keys when models config loads
  useEffect(() => {
    if (imageModels.length > 0 && formData.model) {
      const resolved = resolveModelKey(formData.model);
      if (resolved !== formData.model) {
        setFormData(prev => ({ ...prev, model: resolved }));
      }
    }
  }, [imageModels.length]);

  // Update function that writes to project or localStorage.
  // On model switch: saves current model's settings, then activates new model's saved settings.
  const setFormData = useCallback((updater) => {
    const currentData = formDataRef.current;
    const newData = typeof updater === 'function' ? updater(currentData) : updater;

    if (project?.isProjectLoaded && project?.updateTabState) {
      const currentModel = currentData.model;
      const newModel = newData.model;
      const existingModelSettings = projectTabRef.current?.modelSettings || {};

      if (newModel !== currentModel) {
        // Save current model's state, switch activeModel — formData recomputes from new model's saved settings
        project.updateTabState('image', {
          activeModel: newModel,
          modelSettings: { ...existingModelSettings, [currentModel]: currentData },
        });
      } else {
        project.updateTabState('image', {
          activeModel: currentModel,
          modelSettings: { ...existingModelSettings, [currentModel]: newData },
        });
      }
    } else {
      if (newData.model !== currentData.model) {
        setLocalFormData({ ...newData, control_image_paths: [], eligen_source: '', inpaint_image_path: '', inpaint_mask_path: '' });
      } else {
        setLocalFormData(newData);
      }
    }
  }, [project?.isProjectLoaded, project?.updateTabState, setLocalFormData]);

  // Precision is its own setting now. A preset saved before the split carried
  // precision inside it ("medium" = RAM offload + FP8 weights); convert it once
  // so both dropdowns show what will actually run.
  const precision = formData.precision || config?.models?.precision_default?.image || 'bf16';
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
    const newModel = updates.model ?? currentData.model;
    if (newModel === currentData.model) {
      setFormData(prev => ({ ...prev, ...updates }));
      return;
    }
    if (project?.isProjectLoaded && project?.updateTabState) {
      const existingModelSettings = projectTabRef.current?.modelSettings || {};
      project.updateTabState('image', {
        activeModel: newModel,
        modelSettings: {
          ...existingModelSettings,
          [currentData.model]: currentData,
          [newModel]: { ...(existingModelSettings[newModel] || {}), ...updates, model: newModel },
        },
      });
    } else {
      setLocalFormData({
        ...currentData, control_image_paths: [], eligen_source: '', inpaint_image_path: '', inpaint_mask_path: '',
        ...updates,
      });
    }
  }, [project?.isProjectLoaded, project?.updateTabState, setFormData, setLocalFormData]);

  // Generation state
  const {
    generating,
    generationId,
    progress,
    result,
    error,
    elapsedSeconds,
    consoleLog,
    showModal,
    startGeneration,
    stop,
    stopping,
    closeModal,
    reset: resetGeneration,
    setKeepModalOpen,
  } = useGeneration('image');

  // Saved seeds hook
  const savedSeedsHook = useSavedSeeds();

  // Reset generation result when switching project files
  useEffect(() => {
    if (project?.currentFilename) {
      resetGeneration();
    }
  }, [project?.currentFilename, resetGeneration]);

  // Get saved preview from project or use generation result
  const previewImage = useMemo(() => {
    if (result?.outputs?.png) {
      return result.outputs.png;
    }
    if (project?.projectState?.lastState?.lastImagePreview) {
      return project.projectState.lastState.lastImagePreview;
    }
    return null;
  }, [result, project?.projectState?.lastState?.lastImagePreview]);

  // Get current dimensions (pass aspectRatios from config)
  const getCurrentDimensions = useCallback(() => {
    return calculateDimensions(formData.aspectRatio, formData.width || 1024, aspectRatios);
  }, [formData.aspectRatio, formData.width, aspectRatios]);

  // Update height when aspect ratio changes
  const prevDimsRef = useRef({ aspectRatio: null, width: null });
  useEffect(() => {
    const { aspectRatio, width } = formData;
    const prev = prevDimsRef.current;
    
    if (prev.aspectRatio === aspectRatio && prev.width === width) {
      return;
    }
    
    prevDimsRef.current = { aspectRatio, width };
    
    const dims = calculateDimensions(aspectRatio, width || 1024, aspectRatios);
    if (dims.height !== formData.height) {
      setFormData(prev => ({ ...prev, height: dims.height }));
    }
  }, [formData.aspectRatio, formData.width, formData.height, aspectRatios, setFormData]);

  // Update last state and seed when generation completes
  useEffect(() => {
    if (result?.outputs?.png) {
      // Clear any metadata-dropped preview so the new result is shown
      setDroppedPreview(null);
      setMetaLoadedFrom(null);

      if (project?.updateLastState) {
        project.updateLastState({
          lastImagePreview: result.outputs.png,
          activeTab: 'image',
        });
      }
      
      if (result.seed_used !== undefined && result.seed_used !== null) {
        setFormData(prev => ({
          ...prev,
          lastUsedSeed: result.seed_used,
        }));
      }
      if (result.stack) {
        setStackData(result.stack);
      }
    }
  }, [result, project?.updateLastState, setFormData]);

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
  const batchQueueRef = useRef(null);
  const [batchProgress, setBatchProgress] = useState(null); // { current, total }
  // Snapshot of the run the modal is showing (outlives the queue, so the
  // finished batch stays on screen), and each finished item in order.
  const [batchRun, setBatchRun] = useState({ total: 1, livePreview: false });
  const [batchResults, setBatchResults] = useState([]); // [{ url, seed }]
  // Live diffusion preview — a per-browser preference, off by default.
  const [livePreview, setLivePreview] = useLocalStorage('fuk_image_live_preview', false);

  // Metadata reload from history drag
  const [metaDragOver, setMetaDragOver] = useState(false);
  const [droppedPreview, setDroppedPreview] = useState(null);
  const [metaLoadedFrom, setMetaLoadedFrom] = useState(null);
  const [maskPainterOpen, setMaskPainterOpen] = useState(false);
  const canInpaint = modelSupports(formData.model, 'inpaint');

  // [LAYER STACK DISABLED]
  // const [stackId, setStackId] = useState(null);
  // const [stackData, setStackData] = useState(null);
  // const [currentImagePath, setCurrentImagePath] = useState(null);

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

  // Image-tab cancel waits for the server to finish tearing the run down, so a
  // new Generate can't overlap it on the shared pipeline.
  const cancel = useCallback(() => stop('cancel'), [stop]);
  const skip = useCallback(() => stop('skip'), [stop]);

  // Chain next generation when previous completes (or is skipped)
  useEffect(() => {
    if (!result || result.error) return;
    if (result.skipped) {
      // Holds its slot so later items keep their positions.
      setBatchResults(prev => [...prev, { skipped: true }]);
    } else if (result.outputs?.png) {
      setBatchResults(prev => [...prev, { url: result.outputs.png, seed: result.seed_used ?? null }]);
    }
    if (!batchQueueRef.current) return;

    const queue = batchQueueRef.current;
    queue.index += 1;

    if (queue.index >= queue.seeds.length) {
      batchQueueRef.current = null;
      setBatchProgress(null);
      // Leave the modal open (keepModalOpen stays true) so the finished batch
      // can be reviewed; the next single run resets it.
      return;
    }

    const nextSeed = queue.seeds[queue.index];
    setBatchProgress({ current: queue.index + 1, total: queue.seeds.length });
    setKeepModalOpen(true); // keep modal open between items

    startImageGeneration({ ...queue.basePayload, seed: nextSeed })
      .then(data => startGeneration(data.generation_id))
      .catch(err => {
        console.error('Batch generation failed:', err);
        batchQueueRef.current = null;
        setBatchProgress(null);
        setKeepModalOpen(false);
      });
  }, [result]); // eslint-disable-line react-hooks/exhaustive-deps

  // A failed or cancelled item ends the batch; what finished stays visible.
  useEffect(() => {
    if (!error || !batchQueueRef.current) return;
    batchQueueRef.current = null;
    setBatchProgress(null);
  }, [error]);

  const handleGenerate = async () => {
    const dims = calculateDimensions(formData.aspectRatio, formData.width, aspectRatios);
    const effectiveSeed = getEffectiveSeed();
    const count = formData.batchCount || 1;
    setBatchResults([]);
    setBatchRun({ total: count, livePreview: !!livePreview });
    
    const basePayload = {
      ...formData,
      width: dims.width,
      height: dims.height,
      steps: formData.stepsMode === 'custom' ? formData.steps : parseInt(formData.steps),
      control_image_paths: formData.control_image_paths,
      control_image_path: formData.control_image_paths.length > 0 
        ? formData.control_image_paths[0] 
        : null,
      denoising_strength: formData.detail_bias != null && formData.detail_bias < 1.0
        ? formData.detail_bias
        : null,
      exponential_shift_mu: formData.exponential_shift_mu,
      eligen_source: formData.eligen_source || null,
      eligen_alpha: (formData.eligen_source || modelSupports(formData.model, 'context_image')) ? (formData.eligen_alpha ?? 1.0) : null,
      control_scale: modelSupports(formData.model, 'controlnet') ? (formData.control_scale ?? 1.0) : null,
      control_refine_drop_lora: modelSupports(formData.model, 'context_image') ? (formData.control_refine_drop_lora ?? true) : null,
      control_refine_denoise: modelSupports(formData.model, 'context_image') ? (formData.control_refine_denoise ?? 0.4) : null,
      control_defer_loras: modelSupports(formData.model, 'context_image') ? (formData.control_defer_loras ?? false) : null,
      // A mask means nothing without the picture it was painted on.
      inpaint_image_path: canInpaint ? (formData.inpaint_image_path || null) : null,
      inpaint_mask_path: canInpaint && formData.inpaint_image_path ? (formData.inpaint_mask_path || null) : null,
      inpaint_feather: formData.inpaint_feather ?? 16,
      inpaint_preserve: formData.inpaint_preserve ?? true,
      lora: null,
      lora_multiplier: 1.0,
      loras: effectiveLoras,
      live_preview: !!livePreview,
      // [LAYER STACK DISABLED]
      // stack_id: stackId || null,
      // layer_name: stackId ? (formData.prompt?.slice(0, 40) || 'edit') : null,
    };

    // Build seed queue for batch
    if (count > 1) {
      const seeds = buildBatchSeeds(formData.seedMode, effectiveSeed, count);
      batchQueueRef.current = { seeds, index: 0, basePayload };
      setBatchProgress({ current: 1, total: count });
      setKeepModalOpen(true);
      basePayload.seed = seeds[0];
    } else {
      batchQueueRef.current = null;
      setBatchProgress(null);
      setKeepModalOpen(false);
      basePayload.seed = effectiveSeed;
    }
    
    console.log('Generation payload:', basePayload);
    console.log(`Seed mode: ${formData.seedMode}, batch: ${count}, using seed: ${basePayload.seed}`);
    
    setFormData(prev => ({
      ...prev,
      lastUsedSeed: effectiveSeed,
      seed: prev.seedMode === SEED_MODES.INCREMENT ? effectiveSeed : prev.seed,
    }));
    
    try {
      const data = await startImageGeneration(basePayload);
      startGeneration(data.generation_id);
    } catch (err) {
      console.error('Generation failed:', err);
      batchQueueRef.current = null;
      setBatchProgress(null);
      alert('Failed to start generation');
    }
  };

  // Keyboard shortcut event listeners (dispatched by useKeyboardShortcuts in App)
  const generateRef = useRef(handleGenerate);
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
    window.addEventListener('fuk-shortcut-generate', onGenerate);
    window.addEventListener('fuk-shortcut-cancel', onCancel);
    window.addEventListener('fuk-shortcut-seed-mode', onSeedMode);
    return () => {
      window.removeEventListener('fuk-shortcut-generate', onGenerate);
      window.removeEventListener('fuk-shortcut-cancel', onCancel);
      window.removeEventListener('fuk-shortcut-seed-mode', onSeedMode);
    };
  }, [setFormData]);

  const handleImagesChange = (paths) => {
    setFormData(prev => ({ ...prev, control_image_paths: paths }));
  };

  // A mask belongs to the picture it was painted on, so a new picture drops it.
  const handleInpaintImageChange = (paths) => {
    const next = paths[0] || '';
    setFormData(prev => ({
      ...prev,
      inpaint_image_path: next,
      inpaint_mask_path: next === prev.inpaint_image_path ? prev.inpaint_mask_path : '',
    }));
  };

  const handleInpaintMaskChange = (paths) => {
    setFormData(prev => ({ ...prev, inpaint_mask_path: paths[0] || '' }));
  };

  // ── PhotoCraft bridge ──
  // An image and the mask made with it arrive together, so they are set in one
  // update (handleInpaintImageChange would drop the mask).
  const handlePhotoCraftInpaint = ({ image, mask }) => {
    setFormData(prev => ({
      ...prev,
      inpaint_image_path: image.url,
      inpaint_mask_path: mask?.url || '',
    }));
  };

  const handlePhotoCraftMask = ({ image, mask }) => {
    setFormData(prev => ({
      ...prev,
      inpaint_image_path: prev.inpaint_image_path || image.url,
      inpaint_mask_path: mask.url,
    }));
  };

  // EliGen masks need an EliGen model; applyRecalledSettings switches model
  // and sets the source in one update.
  const eligenModelKey = imageModels.find(m => m.supports?.includes('eligen'))?.key;
  const handlePhotoCraftEligen = (res) => {
    const model = modelSupports(formData.model, 'eligen') ? formData.model : eligenModelKey;
    if (!model) return;
    applyRecalledSettings({ model, eligen_source: res.eligen_source });
  };

  const [eligenPullState, setEligenPullState] = useState(null);
  const pullEligenHere = async () => {
    setEligenPullState('Pulling…');
    try {
      const res = await pullEligenFromPhotoCraft({});
      setFormData(prev => ({ ...prev, eligen_source: res.eligen_source }));
      setEligenPullState(`${res.entities.length} entities: ${res.entities.map(e => e.prompt).join(', ')}`);
    } catch (err) {
      setEligenPullState(err.message);
    }
  };

  const [sendState, setSendState] = useState(null);
  useEffect(() => { setSendState(null); }, [previewImage]);
  const handleSendToPhotoCraft = async () => {
    setSendState('Sending…');
    try {
      const res = await sendToPhotoCraft(previewImage);
      setSendState(`→ ${res.name}`);
    } catch (err) {
      setSendState(err.message);
    }
  };

  // [LAYER STACK DISABLED]
  // const handleInitLayers = async () => { ... };

  // Reload generation settings from a history item dropped onto the preview panel
  const handleMetaDrop = useCallback(async (e) => {
    e.preventDefault();
    setMetaDragOver(false);

    const fukGenData = e.dataTransfer.getData('application/x-fuk-generation');
    if (!fukGenData) return;

    let gen;
    try { gen = JSON.parse(fukGenData); } catch { return; }

    // Skip video-only types — their metadata doesn't map to image settings
    if (gen.type === 'video' || gen.type === 'interpolate') return;

    try {
      const res = await fetch(`${API_URL}/project/generations/${encodeURIComponent(gen.id)}/metadata`);
      if (!res.ok) return;
      const meta = await res.json();

      const updates = {};
      // Restore the RAW draft (with #markers intact), not the resolved string —
      // the resolved `prompt` has mood + expanded markers baked in, which would
      // re-bake into the editable field and stack "Mood: …" on the next gen.
      const draftPrompt = meta.prompt_source || meta.prompt;
      if (draftPrompt)                    updates.prompt                = draftPrompt;
      if (meta.negative_prompt)           updates.negative_prompt       = meta.negative_prompt;
      // Only image models — a preprocess or import records its own tool here.
      if (meta.model && getSelectedModel(meta.model)) updates.model = resolveModelKey(meta.model);
      if (meta.guidance_scale != null)    updates.guidance_scale        = meta.guidance_scale;
      if (meta.infer_steps != null)       updates.steps                 = meta.infer_steps;
      if (meta.denoising_strength != null) updates.detail_bias          = meta.denoising_strength;
      if (meta.exponential_shift_mu != null) updates.exponential_shift_mu = meta.exponential_shift_mu;
      if (meta.control_scale != null)     updates.control_scale         = meta.control_scale;
      // Only a two-stage run recorded a real choice; a single pass never refines.
      if (meta.control_refine_lora_dropped != null) updates.control_refine_drop_lora = meta.control_refine_lora_dropped;
      if (meta.control_refine_denoise != null)      updates.control_refine_denoise   = meta.control_refine_denoise;
      if (meta.control_loras_deferred != null)      updates.control_defer_loras      = meta.control_loras_deferred;
      // Prefer full loras array; fall back to legacy single lora field
      if (meta.loras?.length > 0) {
        updates.loras = meta.loras;
      } else if (meta.lora != null) {
        updates.loras = [{ key: meta.lora, multiplier: meta.lora_multiplier ?? 1.0 }];
      }
      if (meta.seed != null) {
        updates.seed     = meta.seed;
        updates.seedMode = SEED_MODES.FIXED;
      }
      if (meta.image_size?.[0] && meta.image_size?.[1]) {
        const w = meta.image_size[0];
        const h = meta.image_size[1];
        updates.width = w;
        // Find the closest preset aspect ratio so the height-sync effect computes the right height
        if (aspectRatios.length) {
          const targetRatio = w / h;
          const closest = aspectRatios.reduce((best, ar) =>
            Math.abs(ar.ratio - targetRatio) < Math.abs(best.ratio - targetRatio) ? ar : best
          , aspectRatios[0]);
          updates.aspectRatio = closest.value;
        }
      } else if (meta.image_size?.[0]) {
        updates.width = meta.image_size[0];
      }

      // Restore control images from the copies saved alongside the gen. Prefer
      // the stable in-project cache URLs; fall back to the raw control_image
      // paths for older entries generated before the copies existed.
      const ctrlPaths = meta.control_image_urls?.length
        ? meta.control_image_urls
        : (Array.isArray(meta.control_image) ? meta.control_image : []);
      if (ctrlPaths.length) updates.control_image_paths = ctrlPaths;
      const inpaintImage = meta.inpaint_image_url || meta.inpaint_image || '';
      if (inpaintImage) {
        updates.inpaint_image_path = inpaintImage;
        updates.inpaint_mask_path = meta.inpaint_mask_url || meta.inpaint_mask || '';
        if (meta.inpaint_feather != null)  updates.inpaint_feather  = meta.inpaint_feather;
        if (meta.inpaint_preserve != null) updates.inpaint_preserve = meta.inpaint_preserve;
      }

      applyRecalledSettings(updates);

      // Show the dropped gen's preview — droppedPreview takes priority over existing result
      const previewPath = gen.preview || gen.path;
      setDroppedPreview(previewPath ? buildImageUrl(previewPath) : null);
      setMetaLoadedFrom(gen.name || gen.id?.split('/').pop() || 'history');

    } catch (err) {
      console.error('[ImageTab] Metadata reload failed:', err);
    }
  }, [resolveModelKey, applyRecalledSettings, aspectRatios]);

  // --- Source image dimension check (for non-text-to-image modes) ---
  const isTextToImage = !modelSupports(formData.model, 'edit_image') &&
    !modelSupports(formData.model, 'context_image') &&
    !modelSupports(formData.model, 'controlnet') &&
    !modelSupports(formData.model, 'eligen');

  const [sourceImageDims, setSourceImageDims] = useState(null);
  const [dimsDismissed, setDimsDismissed] = useState(false);
  const [alignLoading, setAlignLoading] = useState(false);

  useEffect(() => {
    if (isTextToImage || formData.control_image_paths.length === 0) {
      setSourceImageDims(null);
      return;
    }
    const path = formData.control_image_paths[0];
    const img = new window.Image();
    img.onload = () => setSourceImageDims({ w: img.naturalWidth, h: img.naturalHeight });
    img.onerror = () => setSourceImageDims(null);
    img.src = buildImageUrl(path);
  }, [formData.control_image_paths, isTextToImage]);

  // Reset dismissed when images change
  useEffect(() => {
    setDimsDismissed(false);
  }, [formData.control_image_paths]);

  const roundUp16 = (n) => Math.ceil(n / 16) * 16;
  const isAligned16 = (n) => n % 16 === 0;

  const handleApplyAlign16 = async () => {
    if (!formData.control_image_paths.length) return;
    setAlignLoading(true);
    try {
      const res = await fetch('/api/image/align16', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source_path: formData.control_image_paths[0] }),
      });
      const data = await res.json();
      if (data.success && !data.already_aligned) {
        const newPaths = [data.output_url, ...formData.control_image_paths.slice(1)];
        setFormData(prev => ({ ...prev, control_image_paths: newPaths }));
        setDimsDismissed(true);
      }
    } catch (err) {
      console.error('[Align16] failed:', err);
    } finally {
      setAlignLoading(false);
    }
  };

  // Calculate CSS variable for dynamic aspect ratio
  const dims = getCurrentDimensions();
  const aspectRatioStyle = { '--preview-aspect': `${dims.width} / ${dims.height}` };

  return (
    <>
      {/* Preview Area — also acts as metadata drop target */}
      <div
        className={`fuk-preview-area ${metaDragOver ? 'meta-drag-over' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setMetaDragOver(true); }}
        onDragLeave={() => setMetaDragOver(false)}
        onDrop={handleMetaDrop}
      >
      {/* [LAYER STACK DISABLED]
      {modelSupports(formData.model, 'edit_image') && (
        <div className="fuk-layer-sidebar">
          <LayerStackPanel stackId={stackId} stackData={stackData} ... />
        </div>
      )} */}

        <div className="fuk-preview-single">
          {/* droppedPreview takes priority — shows reference gen while settings are loaded */}
          {droppedPreview ? (
            <div className="fuk-preview-container fuk-preview-container--meta">
              <ZoomableImage
                src={droppedPreview}
                alt="Loaded from history"
                className="fuk-preview-media fuk-preview-media--meta"
              />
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
          ) : previewImage ? (
            <div className="fuk-preview-container">
              <ZoomableImage
                src={buildImageUrl(previewImage)}
                alt="Generated"
                className="fuk-preview-media"
              />
              <div className="fuk-preview-info">
                <div className="fuk-preview-info-row">
                  <span>{dims.width}x{dims.height}</span>
                  <button
                    type="button"
                    className="fuk-photocraft-send"
                    onClick={handleSendToPhotoCraft}
                    disabled={sendState === 'Sending…'}
                    title={sendState && sendState !== 'Sending…' ? sendState : 'Add this image to the active PhotoCraft document as a new layer'}
                  >
                    {sendState === 'Sending…' ? 'Sending…' : '→ PhotoCraft'}
                  </button>
                  {result?.outputs?.png && (
                    <>
                      <span>Complete</span>
                      <span className="fuk-status-complete">
                        <CheckCircle className="fuk-icon--sm" />
                        {formatTime(elapsedSeconds)}
                      </span>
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
                <Camera className="fuk-placeholder-icon" />
                <p className="fuk-placeholder-text">
                  {dims.width} × {dims.height}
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
            // Accept either a `(key, value)` pair or a `{ key1, key2 }` patch
            // so callers can update multiple fields atomically — the tab's
            // setFormData reads from a ref, so two sequential calls in the
            // same tick would otherwise stomp each other.
            typeof keyOrPatch === 'object' && keyOrPatch !== null
              ? { ...prev, ...keyOrPatch }
              : { ...prev, [keyOrPatch]: value }
          ))}
          disabled={generating}
          model={formData.model}
          modelPipeline={getSelectedModel(formData.model)?.pipeline}
          loras={effectiveLoras}
          mode="image"
          framing={formData.framing}
        />
      </div>

      {/* Settings Area */}
      <div className="fuk-settings-area">
        <div className="fuk-settings-grid">
          <PhotoCraftCard
            active={activeTab === 'image'}
            disabled={generating}
            onEligen={handlePhotoCraftEligen}
          />

          {/* Preprocessed Image Card */}
          {project?.projectState?.lastState?.lastPreprocessedImage && (modelSupports(formData.model, 'edit_image') || modelSupports(formData.model, 'controlnet')) && (
            <div className="fuk-card">
              <h3 className="fuk-card-title fuk-card-title--highlight fuk-mb-3">
                Last Preprocessed Image
              </h3>
              
              <div className="fuk-preprocess-preview">
                <div className="fuk-preprocess-preview-thumb">
                  <ZoomableImage
                    src={project.projectState.lastState.lastPreprocessedImage}
                    alt="Preprocessed"
                    className="fuk-preprocess-preview-image"
                  />
                </div>
                
                <div className="fuk-preprocess-preview-info">
                  <div className="fuk-preprocess-preview-method">
                    <strong>Method:</strong> {project.projectState.lastState.lastPreprocessedMethod || 'unknown'}
                  </div>
                  
                  <button
                    className="fuk-btn fuk-btn-secondary"
                    onClick={() => {
                      const preprocessedUrl = project.projectState.lastState.lastPreprocessedImage;
                      const path = preprocessedUrl.replace(/^\/outputs\//, '').replace(/^\//, '');
                      
                      if (!formData.control_image_paths.includes(path)) {
                        setFormData(prev => ({
                          ...prev,
                          control_image_paths: [...prev.control_image_paths, path]
                        }));
                      }
                    }}
                    disabled={generating}
                  >
                    <Pipeline className="fuk-icon--md" />
                    Use as Control Image
                  </button>
                  
                  <p className="fuk-help-text">From Pre-Processors tab</p>
                </div>
              </div>
            </div>
          )}

          {/* Image Tools Card */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">Image Tools</h3>
            
            {/* Control Images — for edit, control-union and ControlNet models */}
            {(modelSupports(formData.model, 'edit_image') || modelSupports(formData.model, 'context_image') || modelSupports(formData.model, 'controlnet')) ? (
              <>
                <div className="fuk-form-group-compact">
                  <label className="fuk-label">
                    Control Images ({formData.control_image_paths.length})
                  </label>
                  <MediaUploader
                    images={formData.control_image_paths}
                    onImagesChange={handleImagesChange}
                    disabled={generating}
                    initialDir={project?.projectState?.lastState?.lastUploadDir}
                    onDirectorySelected={(dir) => project?.updateLastState?.({ lastUploadDir: dir })}
                  />
                  <PhotoCraftButton
                    mode="image"
                    disabled={generating}
                    onPulled={(url) => setFormData(prev => (
                      prev.control_image_paths.includes(url)
                        ? prev
                        : { ...prev, control_image_paths: [...prev.control_image_paths, url] }
                    ))}
                  />
                </div>
                
                {modelSupports(formData.model, 'context_image') && (
                  <div className="fuk-form-group-compact fuk-mt-4">
                    <label className="fuk-label">Control Strength</label>
                    <div className="fuk-input-inline">
                      <input
                        type="range"
                        className="fuk-slider fuk-input--flex-2"
                        value={formData.eligen_alpha ?? 1.0}
                        onChange={(e) => setFormData({...formData, eligen_alpha: parseFloat(e.target.value)})}
                        min={0}
                        max={2}
                        step={0.05}
                      />
                      <input
                        type="number"
                        className="fuk-input fuk-input--w-80"
                        value={formData.eligen_alpha ?? 1.0}
                        onChange={(e) => setFormData({...formData, eligen_alpha: parseFloat(e.target.value)})}
                        step={0.05}
                        min={0}
                        max={2}
                      />
                    </div>
                  </div>
                )}

                {modelSupports(formData.model, 'context_image') && (
                  <div className="fuk-form-group-compact fuk-mt-2">
                    <label className="fuk-checkbox-group">
                      <input
                        type="checkbox"
                        className="fuk-checkbox"
                        checked={formData.control_refine_drop_lora ?? true}
                        disabled={generating}
                        onChange={(e) => setFormData({...formData, control_refine_drop_lora: e.target.checked})}
                      />
                      <div>
                        <span className="fuk-label" title="Above about 1 MP, control runs in two stages: structure at the control LoRA's trained size, then a refine at full size. On, the refine runs without the control LoRA, which keeps skin and faces photoreal. Off keeps it on for the refine too. Has no effect on a single-pass run.">
                          Drop control LoRA for the full-res refine
                        </span>
                      </div>
                    </label>

                    <label className="fuk-checkbox-group fuk-mt-2">
                      <input
                        type="checkbox"
                        className="fuk-checkbox"
                        checked={formData.control_defer_loras ?? false}
                        disabled={generating}
                        onChange={(e) => setFormData({...formData, control_defer_loras: e.target.checked})}
                      />
                      <div>
                        <span className="fuk-label" title="Hold your LoRAs out of the control stage and apply them in the full-res refine only, so they can't weaken the control. For style LoRAs and LoRAs trained without control. Leave off for a LoRA trained with control: it belongs in the control stage. Has no effect on a single-pass run.">
                          Apply my LoRAs in the refine only
                        </span>
                      </div>
                    </label>

                    <div className="fuk-form-group-compact fuk-mt-2">
                      <label className="fuk-label" title="How much of the image the full-res refine redoes. Higher gives the refine (and your LoRAs, if deferred) more say and the control stage less; too high and the pose starts to drift. Only applies above about 1 MP.">
                        Refine Strength
                      </label>
                      <div className="fuk-input-inline">
                        <input
                          type="range"
                          className="fuk-slider fuk-input--flex-2"
                          value={formData.control_refine_denoise ?? 0.4}
                          onChange={(e) => setFormData({...formData, control_refine_denoise: parseFloat(e.target.value)})}
                          min={0.1}
                          max={0.9}
                          step={0.05}
                        />
                        <input
                          type="number"
                          className="fuk-input fuk-input--w-80"
                          value={formData.control_refine_denoise ?? 0.4}
                          onChange={(e) => setFormData({...formData, control_refine_denoise: parseFloat(e.target.value)})}
                          step={0.05}
                          min={0.1}
                          max={0.9}
                        />
                      </div>
                    </div>
                  </div>
                )}

                {modelSupports(formData.model, 'controlnet') && (
                  <div className="fuk-form-group-compact fuk-mt-4">
                    <label className="fuk-label">Control Strength</label>
                    <div className="fuk-input-inline">
                      <input
                        type="range"
                        className="fuk-slider fuk-input--flex-2"
                        value={formData.control_scale ?? 1.0}
                        onChange={(e) => setFormData({...formData, control_scale: parseFloat(e.target.value)})}
                        min={0}
                        max={1.5}
                        step={0.05}
                      />
                      <input
                        type="number"
                        className="fuk-input fuk-input--w-80"
                        value={formData.control_scale ?? 1.0}
                        onChange={(e) => setFormData({...formData, control_scale: parseFloat(e.target.value)})}
                        step={0.05}
                        min={0}
                        max={1.5}
                      />
                    </div>
                  </div>
                )}

                <p className="fuk-help-text">
                  {modelSupports(formData.model, 'controlnet') ? (
                    <>One control map — canny, depth, grayscale, HED, lineart,
                    MLSD, pose or scribble; the first image is used. Control
                    Strength 1.0 is the tightest the ControlNet was trained for;
                    lower it to loosen the structure. Add an inpaint image and
                    mask below to repaint part of a picture, with or without a
                    control map.</>
                  ) : (
                    <>Upload one or more images to guide the generation.</>
                  )}
                  {modelSupports(formData.model, 'context_image') && (
                    <> Control on this model is itself a LoRA, and any character
                    LoRAs you add stack onto the same weights — so a strong one can
                    drown the control out and the pose stops landing. Raise Control
                    Strength above 1.0 to win that back without weakening the
                    character, or lower the character LoRA instead.</>
                  )}
                </p>
              </>

            /* EliGen — entity composition masks */
            ) : modelSupports(formData.model, 'eligen') ? (
              <>
                <div className="fuk-form-group-compact">
                  <label className="fuk-label">Entity Masks</label>
                  <div className="fuk-input-inline">
                    <input
                      type="text"
                      className="fuk-input fuk-input--flex-2"
                      value={formData.eligen_source || ''}
                      onChange={(e) => setFormData({...formData, eligen_source: e.target.value})}
                      placeholder="/path/to/masks/ or .psd / .ora file"
                      disabled={generating}
                    />
                  </div>
                  <div className="fuk-input-inline fuk-mt-2">
                    <button
                      className="fuk-btn fuk-btn-secondary fuk-btn-full"
                      disabled={generating}
                      onClick={async () => {
                        try {
                          const data = await browseDirectory({ title: 'Select EliGen Masks Folder' });
                          if (data.success && data.directory) {
                            setFormData(prev => ({ ...prev, eligen_source: data.directory }));
                          }
                        } catch (err) { console.error('Browse folder failed:', err); }
                      }}
                    >
                      Browse Folder
                    </button>
                    <button
                      className="fuk-btn fuk-btn-secondary fuk-btn-full"
                      disabled={generating}
                      onClick={async () => {
                        try {
                          const data = await browseFiles({
                            title: 'Select EliGen Mask File (.psd / .ora)',
                            multiple: false,
                            detectSequences: false,
                            filter: 'layered',
                          });
                          if (data.success && data.files?.length > 0) {
                            setFormData(prev => ({ ...prev, eligen_source: data.files[0].path }));
                          }
                        } catch (err) { console.error('Browse file failed:', err); }
                      }}
                    >
                      Browse File
                    </button>
                  </div>
                  <button
                    type="button"
                    className="fuk-btn fuk-btn-secondary fuk-btn-full fuk-mt-2"
                    disabled={generating || eligenPullState === 'Pulling…'}
                    onClick={pullEligenHere}
                    title="Layers named @<prompt> in the active PhotoCraft document become entities"
                  >
                    {eligenPullState === 'Pulling…' ? eligenPullState : 'From PhotoCraft (@ layers)'}
                  </button>
                  {eligenPullState && eligenPullState !== 'Pulling…' && (
                    <p className="fuk-help-text fuk-mt-2">{eligenPullState}</p>
                  )}
                </div>
                
                {formData.eligen_source && (
                  <div className="fuk-form-group-compact fuk-mt-2">
                    <div className="fuk-eligen-path-display">
                      {formData.eligen_source}
                    </div>
                    <label className="fuk-label">EliGen Strength</label>
                    <div className="fuk-input-inline">
                      <input
                        type="range"
                        className="fuk-slider fuk-input--flex-2"
                        value={formData.eligen_alpha ?? 1.0}
                        onChange={(e) => setFormData({...formData, eligen_alpha: parseFloat(e.target.value)})}
                        min={0}
                        max={2}
                        step={0.05}
                      />
                      <input
                        type="number"
                        className="fuk-input fuk-input--w-80"
                        value={formData.eligen_alpha ?? 1.0}
                        onChange={(e) => setFormData({...formData, eligen_alpha: parseFloat(e.target.value)})}
                        step={0.05}
                        min={0}
                        max={2}
                      />
                    </div>
                  </div>
                )}

                <p className="fuk-help-text fuk-mt-2">
                  Point to a folder of mask PNGs (filename = entity prompt) or a 
                  layered file (.psd / .ora — layer name = entity prompt).
                  Paint white where each entity goes, black elsewhere.
                </p>
              </>

            ) : !canInpaint ? (
              <div className="fuk-empty-state">
                <Camera className="fuk-empty-state-icon" />
                <p className="fuk-empty-state-text">
                  Select an Edit, Control, or EliGen model<br />to enable image tools
                </p>
              </div>
            ) : null}

            {/* Inpaint — repaint a masked part of an existing picture */}
            {canInpaint && (
              <>
                <div className="fuk-form-group-compact fuk-mt-4">
                  <label className="fuk-label">Inpaint Image</label>
                  <MediaUploader
                    images={formData.inpaint_image_path ? [formData.inpaint_image_path] : []}
                    onImagesChange={handleInpaintImageChange}
                    disabled={generating}
                    multiple={false}
                    accept="images"
                    detectSequences={false}
                    label="Drop the image to repaint or click to browse"
                    initialDir={project?.projectState?.lastState?.lastUploadDir}
                    onDirectorySelected={(dir) => project?.updateLastState?.({ lastUploadDir: dir })}
                  />
                  <PhotoCraftButton mode="inpaint" disabled={generating} onPulled={handlePhotoCraftInpaint} />
                </div>

                {formData.inpaint_image_path && (
                  <>
                    <div className="fuk-form-group-compact fuk-mt-2">
                      <label className="fuk-label">Mask</label>
                      <MediaUploader
                        images={formData.inpaint_mask_path ? [formData.inpaint_mask_path] : []}
                        onImagesChange={handleInpaintMaskChange}
                        disabled={generating}
                        multiple={false}
                        accept="images"
                        detectSequences={false}
                        label="Drop a mask file or click to browse"
                        initialDir={project?.projectState?.lastState?.lastUploadDir}
                        onDirectorySelected={(dir) => project?.updateLastState?.({ lastUploadDir: dir })}
                      />
                      <button
                        type="button"
                        className="fuk-btn fuk-btn-secondary fuk-btn-full fuk-mt-2"
                        onClick={() => setMaskPainterOpen(true)}
                        disabled={generating}
                      >
                        {formData.inpaint_mask_path ? 'Edit Mask' : 'Paint Mask'}
                      </button>
                      <PhotoCraftButton mode="mask" disabled={generating} onPulled={handlePhotoCraftMask} />
                    </div>

                    <div className="fuk-form-group-compact fuk-mt-2">
                      <label className="fuk-label" title="Width of the soft edge between the repainted area and the rest.">
                        Mask Feather <span className="fuk-label-description">(px)</span>
                      </label>
                      <div className="fuk-input-inline">
                        <input
                          type="range"
                          className="fuk-slider fuk-input--flex-2"
                          value={formData.inpaint_feather ?? 16}
                          onChange={(e) => setFormData({...formData, inpaint_feather: parseInt(e.target.value)})}
                          min={0}
                          max={128}
                          step={4}
                        />
                        <input
                          type="number"
                          className="fuk-input fuk-input--w-80"
                          value={formData.inpaint_feather ?? 16}
                          onChange={(e) => setFormData({...formData, inpaint_feather: parseInt(e.target.value) || 0})}
                          min={0}
                          max={128}
                          step={4}
                        />
                      </div>
                    </div>

                    <div className="fuk-form-group-compact fuk-mt-2">
                      <label className="fuk-checkbox-group">
                        <input
                          type="checkbox"
                          className="fuk-checkbox"
                          checked={formData.inpaint_preserve ?? true}
                          disabled={generating}
                          onChange={(e) => setFormData({...formData, inpaint_preserve: e.target.checked})}
                        />
                        <div>
                          <span className="fuk-label" title="Paste the original pixels back over everything outside the mask. Without this the whole picture comes back through the model's decoder and shifts slightly.">
                            Keep original pixels outside the mask
                          </span>
                        </div>
                      </label>
                    </div>
                  </>
                )}

                <p className="fuk-help-text fuk-mt-2">
                  Paint over the part of the image to replace and describe what
                  should be there. The output takes this image's size. White in
                  a mask file is repainted, black is kept.
                </p>
              </>
            )}
          </div>

          {/* Model & LoRA Card */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">Model & Style</h3>
            
            <div className="fuk-form-group-compact">
              <label className="fuk-label">Model</label>
              <select
                className="fuk-select"
                value={formData.model}
                onChange={(e) => setFormData({...formData, model: e.target.value})}
              >
                {imageModels.map(model => (
                  <option key={model.key} value={model.key}>{model.description}</option>
                ))}
              </select>
            </div>
            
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
                      setFormData({...formData, loras: updated, lora: null, lora_multiplier: 1.0});
                    }}
                  >
                    <option value="">None</option>
                    {config?.models?.loras
                      ?.filter(l => {
                        if (typeof l === 'string' || !l.model) return true;
                        const models = Array.isArray(l.model) ? l.model : [l.model];
                        return models.includes(formData.model);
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
                      setFormData({...formData, loras: updated, lora: null, lora_multiplier: 1.0});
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
                      setFormData({...formData, loras: updated, lora: null, lora_multiplier: 1.0});
                    }}
                  >⊘</button>
                  <button
                    type="button"
                    className="lora-row-btn"
                    onClick={() => setFormData({...formData, loras: effectiveLoras.filter((_, i) => i !== idx), lora: null, lora_multiplier: 1.0})}
                  >×</button>
                </div>
              ))}
            </div>
          </div>
          
          {/* Generation Settings Card */}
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
            
            <div className="fuk-form-group-compact">
              <label className="fuk-label">Guidance Scale</label>
              <input
                type="number"
                className="fuk-input"
                value={formData.guidance_scale}
                onChange={(e) => setFormData({...formData, guidance_scale: parseFloat(e.target.value)})}
                step={0.1}
                min={1}
                max={10}
              />
            </div>
            
            <div className="fuk-form-group-compact">
              <label className="fuk-label">Detail Bias</label>
              <div className="fuk-input-inline">
                <input
                  type="range"
                  className="fuk-slider fuk-input--flex-2"
                  value={formData.detail_bias ?? 0.9}
                  onChange={(e) => setFormData({...formData, detail_bias: parseFloat(e.target.value)})}
                  min={0.85}
                  max={1}
                  step={0.01}
                />
                <input
                  type="number"
                  className="fuk-input fuk-input--w-80"
                  value={formData.detail_bias ?? 0.9}
                  onChange={(e) => setFormData({...formData, detail_bias: parseFloat(e.target.value)})}
                  step={0.01}
                  min={0.85}
                  max={1}
                />
              </div>
            </div>

            <div className="fuk-form-group-compact">
              <label className="fuk-label">
                Exponential Shift Mu
                <span className="fuk-help-text-inline"> (auto if blank)</span>
              </label>
              <input
                type="number"
                className="fuk-input"
                value={formData.exponential_shift_mu ?? ''}
                onChange={(e) => setFormData({
                  ...formData, 
                  exponential_shift_mu: e.target.value ? parseFloat(e.target.value) : null
                })}
                placeholder="auto"
                step={0.1}
                min={1}
                max={10}
              />
              <p className="fuk-help-text fuk-mt-1">
                Controls sampling timestep distribution. Leave blank for auto-calculation.
              </p>
            </div>
            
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
              model={formData.model}
              prompt={formData.prompt}
              savedSeeds={savedSeedsHook.getSeedsForModel(formData.model)}
              isSeedSaved={savedSeedsHook.isSeedSaved}
              onSeedChange={(seed) => setFormData({...formData, seed})}
              onSeedModeChange={(seedMode) => setFormData({...formData, seedMode})}
              onSaveSeed={(seed, note, prompt) => savedSeedsHook.saveSeed(formData.model, seed, note, prompt)}
              onRemoveSeed={savedSeedsHook.removeSeed}
              onSelectSavedSeed={(seed) => setFormData({...formData, seed})}
              disabled={generating}
            />
          </div>

          {/* Dimensions Card */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">Dimensions</h3>

            {isTextToImage ? (
              <>
                <div className="fuk-form-group-compact">
                  <label className="fuk-label">Aspect Ratio</label>
                  <select
                    className="fuk-select"
                    value={formData.aspectRatio}
                    onChange={(e) => setFormData({...formData, aspectRatio: e.target.value})}
                  >
                    {aspectRatios.map(ar => (
                      <option key={ar.value} value={ar.value}>{ar.label}</option>
                    ))}
                  </select>
                </div>

                <div className="fuk-form-group-compact">
                  <label className="fuk-label">Width (Height auto-calculated)</label>
                  <div className="fuk-input-inline">
                    <input
                      type="number"
                      className="fuk-input"
                      value={formData.width || ''}
                      onChange={(e) => {
                        const val = e.target.value === '' ? '' : parseInt(e.target.value);
                        const newDims = calculateDimensions(formData.aspectRatio, val || 1024, aspectRatios);
                        setFormData({...formData, width: val, height: newDims.height});
                      }}
                      onBlur={(e) => {
                        const val = parseInt(e.target.value) || 1024;
                        const clamped = Math.max(512, Math.min(2048, val));
                        const newDims = calculateDimensions(formData.aspectRatio, clamped, aspectRatios);
                        setFormData({...formData, width: clamped, height: newDims.height});
                      }}
                      step={16}
                      min={512}
                      max={2048}
                      placeholder="1024"
                    />
                    <span className="fuk-input-suffix">
                      = {dims.width}x{dims.height}
                    </span>
                  </div>
                </div>
              </>
            ) : (
              <>
                {sourceImageDims ? (
                  <>
                    <div className="fuk-form-group-compact">
                      <label className="fuk-label">Source Image</label>
                      <div className="fuk-dims-display">
                        {sourceImageDims.w} × {sourceImageDims.h}px
                      </div>
                    </div>

                    {(!isAligned16(sourceImageDims.w) || !isAligned16(sourceImageDims.h)) && !dimsDismissed ? (
                      <div className="fuk-warning-block">
                        <div className="fuk-warning-title">
                          Dimensions not multiples of 16
                        </div>
                        <div className="fuk-warning-body">
                          May cause generation errors. Nearest aligned size:&nbsp;
                          <strong>
                            {roundUp16(sourceImageDims.w)} × {roundUp16(sourceImageDims.h)}px
                          </strong>
                        </div>
                        <div className="fuk-warning-actions">
                          <button
                            className="fuk-btn fuk-btn-secondary"
                            onClick={handleApplyAlign16}
                            disabled={alignLoading || generating}
                          >
                            {alignLoading ? 'Padding...' : `Pad to ${roundUp16(sourceImageDims.w)}×${roundUp16(sourceImageDims.h)}`}
                          </button>
                          <button
                            className="fuk-btn fuk-btn-secondary"
                            onClick={() => setDimsDismissed(true)}
                          >
                            Ignore
                          </button>
                        </div>
                      </div>
                    ) : !dimsDismissed ? (
                      <p className="fuk-help-text fuk-mt-1 fuk-text-success">
                        Dimensions are 16px-aligned
                      </p>
                    ) : null}
                  </>
                ) : (
                  <p className="fuk-help-text">
                    Dimensions inherited from source image.{' '}
                    {formData.control_image_paths.length === 0 && 'Add a control image above to check alignment.'}
                  </p>
                )}
              </>
            )}
          </div>

        </div>
      </div>

      {/* Footer */}
      <Footer
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        generating={generating}
        progress={progress}
        elapsedSeconds={elapsedSeconds}
        onGenerate={handleGenerate}
        onCancel={cancel}
        canGenerate={!!formData.prompt}
        generateLabel="Generate Image"
        generatingLabel={batchProgress ? `Generating ${batchProgress.current}/${batchProgress.total}...` : 'Generating...'}
        batchCount={formData.batchCount}
        onBatchCountChange={(val) => setFormData(prev => ({ ...prev, batchCount: val }))}
        previewToggle={{ checked: livePreview, onChange: setLivePreview }}
      />

      {/* Generation Modal */}
      <GenerationModal
        isOpen={showModal}
        type="image"
        generating={generating}
        progress={progress}
        elapsedSeconds={elapsedSeconds}
        consoleLog={consoleLog}
        error={error}
        onCancel={cancel}
        onSkip={skip}
        stopping={stopping}
        onClose={closeModal}
        batchTotal={batchRun.total}
        results={batchResults}
        livePreview={batchRun.livePreview}
      />

      {maskPainterOpen && formData.inpaint_image_path && (
        <MaskPainter
          imagePath={formData.inpaint_image_path}
          maskPath={formData.inpaint_mask_path || null}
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