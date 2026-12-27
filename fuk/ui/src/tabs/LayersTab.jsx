/**
 * Layers Tab
 * Generate and manage AOV layers (Arbitrary Output Variables)
 * Layers: Depth, Normals, Cryptomatte
 * Supports both images and frame-by-frame video processing
 * 
 * Features:
 * - Persists last result in project state for cross-tab restoration
 * - On-demand loading of previews to prevent UI hangs
 */

import { useState, useMemo, useCallback, useRef, useEffect } from 'react';
import { Layers, AlertCircle, Film } from '../components/Icons';
import MediaUploader, { isVideoFile } from '../components/MediaUploader';
import ZoomableImage from '../components/ZoomableImage';
import GenerationModal from '../components/GenerationModal';
import { useGeneration } from '../hooks/useGeneration';
import { startTask } from '../utils/api';
import { useLocalStorage } from '../hooks/useLocalStorage';
import { buildImageUrl } from '../utils/constants';
import Footer from '../components/Footer';

const API_URL = '/api';

const DEFAULT_SETTINGS = {
  // Active layers to generate
  layers: {
    depth: true,
    normals: true,
    crypto: false,
  },
  
  // Depth settings
  depthModel: 'da3_mono_large',
  depthInvert: false,
  depthNormalize: true,
  depthRangeMin: 0.0,
  depthRangeMax: 1.0,
  
  // Normals settings
  normalsMethod: 'lotus',          // 'lotus' | 'from_depth'
  normalsMethodChosen: false,      // set once the user picks a method (see migration below)
  normalsResolution: 1024,         // Lotus: longest edge it runs at
  normalsDepthModel: 'da3_mono_large',
  normalsSpace: 'tangent',
  normalsFlipY: false,
  normalsIntensity: 1.0,
  normalsFovDeg: 60.0,
  firstFrameOnly: false,

  // Temporal stabilisation (video depth and normals)
  depthTemporalAlign: true,
  depthTemporalSmooth: 5,
  
  // Cryptomatte settings
  cryptoMode: 'auto',          // 'auto' (SAM2 everything) | 'concepts' (SAM 3 text prompts)
  cryptoConcepts: '',
  cryptoModel: 'sam2_hiera_large',
  cryptoMaxObjects: 50,
  cryptoMinArea: 500,
  cryptoRedetectInterval: 20,
  cryptoGranularity: 'fine',   // 'fine' (parts: face / hair / jacket) | 'coarse' (whole objects)
};

// Lotus-D predicts normals from the image; from_depth derives them from a DA3
// depth pass. Lotus is the default: depth-derived normals turn any shape error
// in the depth into a fold or noise.
const NORMALS_METHOD_OPTIONS = [
  { value: 'lotus', label: 'Lotus-D (predicted from the image)' },
  { value: 'from_depth', label: 'From depth (DA3)' },
];

// Longest edge Lotus runs at. Higher resolves more detail but starts to invent
// it: at 1536, eyes looking down came out open on the test frame.
const NORMALS_RESOLUTION_OPTIONS = [
  { value: 768, label: '768 (softest)' },
  { value: 1024, label: '1024 (default)' },
  { value: 1536, label: '1536 (most detail, can invent facial features)' },
];

// DA3 checkpoints. DA3-LARGE / DA3-GIANT weights are CC BY-NC 4.0 — fine to
// try, not for paid work — so they're labelled. The rest are Apache 2.0.
const DEPTH_MODEL_OPTIONS = [
  { value: 'da3_mono_large', label: 'DA3 Mono Large (Best detail)' },
  { value: 'da3_metric_large', label: 'DA3 Metric (Real-world scale)' },
  { value: 'da3_base', label: 'DA3 Base (Multi-view, steadiest on camera moves)' },
  { value: 'da3_large', label: 'DA3 Large (Multi-view) — non-commercial' },
  { value: 'da3_giant', label: 'DA3 Giant (Multi-view) — non-commercial' },
];

// Passes the viewer can show, in selector order. Source is the input itself.
const VIEW_ORDER = ['source', 'depth', 'normals', 'crypto'];
const VIEW_LABELS = { source: 'Source', depth: 'Depth', normals: 'Normals', crypto: 'Cryptomatte' };

export default function LayersTab({ config, activeTab, setActiveTab, project }) {
  // Settings (localStorage fallback)
  const [localSettings, setLocalSettings] = useLocalStorage('fuk_layers_settings', DEFAULT_SETTINGS);
  
  const settings = useMemo(() => {
    // Valid depth models (only DA3 family now)
    const validDepthModels = DEPTH_MODEL_OPTIONS.map(o => o.value);
    
    let mergedSettings;
    if (project?.projectState?.tabs?.layers) {
      mergedSettings = { ...DEFAULT_SETTINGS, ...project.projectState.tabs.layers };
    } else {
      mergedSettings = { ...DEFAULT_SETTINGS, ...localSettings };
    }
    
    // Validate and migrate depth model settings
    // If stored value is not a valid DA3 model, reset to default
    if (!validDepthModels.includes(mergedSettings.depthModel)) {
      console.warn(`[Layers] Invalid depthModel '${mergedSettings.depthModel}', resetting to 'da3_mono_large'`);
      mergedSettings.depthModel = 'da3_mono_large';
    }
    
    if (!validDepthModels.includes(mergedSettings.normalsDepthModel)) {
      console.warn(`[Layers] Invalid normalsDepthModel '${mergedSettings.normalsDepthModel}', resetting to 'da3_mono_large'`);
      mergedSettings.normalsDepthModel = 'da3_mono_large';
    }

    // Normals method. Until Lotus arrived, from_depth was the only option, so
    // a saved 'from_depth' without normalsMethodChosen was never a choice: it
    // moves to the new default. Retired methods (DSINE...) do too.
    const validNormalsMethods = NORMALS_METHOD_OPTIONS.map(o => o.value);
    if (!validNormalsMethods.includes(mergedSettings.normalsMethod) ||
        (mergedSettings.normalsMethod === 'from_depth' && !mergedSettings.normalsMethodChosen)) {
      mergedSettings.normalsMethod = 'lotus';
    }
    if (!NORMALS_RESOLUTION_OPTIONS.some(o => o.value === mergedSettings.normalsResolution)) {
      mergedSettings.normalsResolution = DEFAULT_SETTINGS.normalsResolution;
    }
    
    return mergedSettings;
  }, [project?.projectState?.tabs?.layers, localSettings]);
  
  const updateSettings = useCallback((updates) => {
    const newSettings = { ...settings, ...updates };
    
    if (project?.isProjectLoaded && project.updateTabState) {
      project.updateTabState('layers', newSettings);
    } else {
      setLocalSettings(newSettings);
    }
  }, [project, settings, setLocalSettings]);
  
  // Persist migrated settings to localStorage on first load
  useEffect(() => {
    // Only run if not using project state
    if (project?.projectState?.tabs?.layers) return;
    
    // Check if we need to persist migration
    const needsMigration = 
      localSettings.depthModel !== settings.depthModel ||
      localSettings.normalsDepthModel !== settings.normalsDepthModel ||
      localSettings.normalsMethod !== settings.normalsMethod;
    
    if (needsMigration) {
      console.log('[Layers] Persisting migrated depth model settings to localStorage');
      setLocalSettings(settings);
    }
  }, [settings, localSettings, project?.projectState?.tabs?.layers, setLocalSettings]);
  
  // UI state
  const [sourceInput, setSourceInput] = useState(null);
  const [generatedLayers, setGeneratedLayers] = useState({});
  const [errors, setErrors] = useState({});

  const {
    generating: processing,
    progress,
    result: genResult,
    error: genError,
    elapsedSeconds: elapsedTime,
    consoleLog,
    showModal,
    generationId,
    startGeneration,
    cancel,
    closeModal,
  } = useGeneration();
  
  // Timer ref

  const mountedRef = useRef(true);
  
  // Track if we've restored from project state
  const hasRestoredRef = useRef(false);
  
  // Detect if input is video
  const isVideo = useMemo(() => isVideoFile(sourceInput), [sourceInput]);
  
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  
  // Reset restoration flag when project file changes. Declared before the
  // restore effect so that on mount (when this also fires) the restore wins.
  useEffect(() => {
    console.log('[Layers] Reset effect fired - currentFilename changed to:', project?.currentFilename);
    hasRestoredRef.current = false;
    setGeneratedLayers({});
    setErrors({});
  }, [project?.currentFilename]);

  // Restore last preview (or just the loaded source) from project state
  useEffect(() => {
    // Only restore once per project file and when no current layers
    if (Object.keys(generatedLayers).length > 0 || hasRestoredRef.current) return;

    const lastState = project?.projectState?.lastState;
    const meta = lastState?.lastLayersMeta || {};
    if (!lastState?.lastLayersPreview && !meta.sourceInput) return;

    // Restore generatedLayers object from meta
    if (lastState.lastLayersPreview && meta.generatedLayers && typeof meta.generatedLayers === 'object') {
      const restored = {};
      for (const [name, layer] of Object.entries(meta.generatedLayers)) {
        restored[name] = { ...layer, isVideo: isVideoFile(layer.preview_url || layer.url) };
      }
      setGeneratedLayers(restored);
    }

    // Restore source input if available
    if (meta.sourceInput) {
      setSourceInput(meta.sourceInput);
    }

    hasRestoredRef.current = true;
  }, [project?.projectState?.lastState, generatedLayers]);

  // Handle source input (MediaUploader passes array of media objects)
  const handleSourceChange = (media) => {
    const first = media[0];
    const newPath = first?.path || first || null;
    setSourceInput(newPath);
    setGeneratedLayers({});
    setErrors({});
    // Remember the source before anything is run, so it survives a tab
    // switch. The saved layers no longer match it, so drop them.
    project?.updateLastState?.({
      lastLayersPreview: null,
      lastLayersMeta: { sourceInput: newPath },
    });
  };
  
  const updateLayer = (layerName, enabled) => {
    updateSettings({
      layers: {
        ...settings.layers,
        [layerName]: enabled,
      }
    });
  };
  
  const handleGenerate = async () => {
    if (!sourceInput) {
      alert('Please select a source image or video');
      return;
    }

    setGeneratedLayers({});
    setErrors({});

    try {
      let taskType, payload;

      if (isVideo) {
        taskType = 'layers_video';
        payload = {
          video_path: sourceInput,
          layers: settings.layers,
          depth_model: settings.depthModel,
          depth_invert: settings.depthInvert,
          depth_normalize: settings.depthNormalize,
          depth_range_min: settings.depthRangeMin ?? 0.0,
          depth_range_max: settings.depthRangeMax ?? 1.0,
          normals_method: settings.normalsMethod,
          normals_depth_model: settings.normalsDepthModel,
          normals_space: settings.normalsSpace,
          normals_flip_y: settings.normalsFlipY,
          normals_intensity: settings.normalsIntensity,
          normals_fov_deg: settings.normalsFovDeg,
          normals_resolution: settings.normalsResolution,
          depth_temporal_align: settings.depthTemporalAlign,
          depth_temporal_smooth: settings.depthTemporalSmooth,
          crypto_mode: settings.cryptoMode,
          crypto_concepts: settings.cryptoConcepts,
          crypto_model: settings.cryptoModel,
          crypto_max_objects: settings.cryptoMaxObjects,
          crypto_min_area: settings.cryptoMinArea,
          crypto_redetect_interval: settings.cryptoRedetectInterval,
          crypto_granularity: settings.cryptoGranularity,
          first_frame_only: settings.firstFrameOnly,
        };
      } else {
        taskType = 'layers';
        payload = {
          image_path: sourceInput,
          layers: settings.layers,
          depth_model: settings.depthModel,
          depth_invert: settings.depthInvert,
          depth_normalize: settings.depthNormalize,
          depth_range_min: settings.depthRangeMin ?? 0.0,
          depth_range_max: settings.depthRangeMax ?? 1.0,
          normals_method: settings.normalsMethod,
          normals_depth_model: settings.normalsDepthModel,
          normals_space: settings.normalsSpace,
          normals_flip_y: settings.normalsFlipY,
          normals_intensity: settings.normalsIntensity,
          normals_fov_deg: settings.normalsFovDeg,
          normals_resolution: settings.normalsResolution,
          crypto_mode: settings.cryptoMode,
          crypto_concepts: settings.cryptoConcepts,
          crypto_model: settings.cryptoModel,
          crypto_max_objects: settings.cryptoMaxObjects,
          crypto_min_area: settings.cryptoMinArea,
        };
      }

      const data = await startTask(taskType, payload);
      startGeneration(data.generation_id);
    } catch (err) {
      console.error('Layer generation failed:', err);
      setErrors({ general: err.message });
    }
  };
  
  const handleCancel = () => {
    cancel();
  };
  
  // Bridge: extract layers from task result
  useEffect(() => {
    if (!genResult || genResult.status !== 'complete' || !genResult.result) return;

    const data = genResult.result;
    console.log('[LayersTab] Task complete:', data);

    if (data.layers) {
      const newLayers = {};
      for (const [name, info] of Object.entries(data.layers)) {
        // Build proper layer object for preview renderer
        // Backend returns { url, path, ... } for both image and video layers
        const layerObj = typeof info === 'string' ? { url: info } : { ...info };
        // Add display name (capitalize first letter)
        layerObj.name = name.charAt(0).toUpperCase() + name.slice(1);
        // Decide from the file itself: a first-frame preview of a video
        // source comes back as PNGs, which must not go into a <video>.
        layerObj.isVideo = isVideoFile(layerObj.preview_url || layerObj.url);
        // Build info string from backend metadata
        if (layerObj.frame_count) {
          layerObj.info = `${layerObj.frame_count} frames`;
        } else if (layerObj.model) {
          layerObj.info = layerObj.model;
        } else if (layerObj.method) {
          layerObj.info = layerObj.method;
        } else if (layerObj.num_objects != null) {
          layerObj.info = `${layerObj.num_objects} objects`;
        }
        newLayers[name] = layerObj;
      }
      setGeneratedLayers(newLayers);
    }
    if (data.errors) {
      setErrors(data.errors);
    }

    // Save to project lastState
    if (project?.updateLastState) {
      // Build the same layer objects we stored in state
      const layersForSave = {};
      if (data.layers) {
        for (const [name, info] of Object.entries(data.layers)) {
          const layerObj = typeof info === 'string' ? { url: info } : { ...info };
          layerObj.name = name.charAt(0).toUpperCase() + name.slice(1);
          layerObj.isVideo = isVideoFile(layerObj.preview_url || layerObj.url);
          layersForSave[name] = layerObj;
        }
      }
      project.updateLastState({
        lastLayersPreview: data.layers,
        lastLayersMeta: {
          sourceInput,
          isVideo,
          layers: settings.layers,
          generatedLayers: layersForSave,
        },
        activeTab: 'layers',
      });
    }

    window.dispatchEvent(new CustomEvent('fuk-generation-complete', {
      detail: { type: 'layers', result: data }
    }));
  }, [genResult]);

  // ---- Single-pass viewer -------------------------------------------------
  // One pass at full frame, picked from a selector. Switching between video
  // passes keeps the playhead, so the same frame can be compared across them.
  const views = useMemo(() => {
    const v = {};
    if (sourceInput) {
      v.source = { url: sourceInput, isVideo, info: isVideo ? 'input video' : 'input image' };
    }
    for (const key of VIEW_ORDER) {
      if (key !== 'source' && generatedLayers[key]) v[key] = generatedLayers[key];
    }
    return v;
  }, [sourceInput, isVideo, generatedLayers]);

  const availableViews = VIEW_ORDER.filter((key) => views[key]);
  const generatedKey = Object.keys(generatedLayers).sort().join(',');
  const [activeView, setActiveView] = useState(null);
  const videoRef = useRef(null);
  const playheadRef = useRef({ time: 0, playing: false });

  // New results: show the first generated pass. Source only, or the current
  // pass went away: fall back to whatever is available.
  useEffect(() => {
    playheadRef.current = { time: 0, playing: false };
    const firstPass = availableViews.find((key) => key !== 'source');
    setActiveView(firstPass || availableViews[0] || null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [generatedKey]);

  useEffect(() => {
    if (activeView && views[activeView]) return;
    setActiveView(availableViews[0] || null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [availableViews.join(',')]);

  const selectView = (key) => {
    const v = videoRef.current;
    if (v) playheadRef.current = { time: v.currentTime, playing: !v.paused };
    setActiveView(key);
  };

  const restorePlayhead = (e) => {
    const el = e.currentTarget;
    const { time, playing } = playheadRef.current;
    if (time && Number.isFinite(el.duration)) el.currentTime = Math.min(time, el.duration);
    if (playing) el.play().catch(() => {});
  };

  const current = activeView ? views[activeView] : null;

  const enabledLayersCount = Object.values(settings.layers).filter(v => v).length;
  const hasErrors = Object.keys(errors).length > 0;
  
  // Format elapsed time
  const formatTime = (seconds) => {
    if (seconds < 60) return `${seconds}s`;
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}m ${secs}s`;
  };
  
  return (
    <>
      {/* Preview Area - one pass at a time, chosen from the selector */}
      <div className="fuk-preview-area">
        <div className="fuk-preview-container">
          {current ? (
            <div className="fuk-layer-viewer">
              <div className="fuk-layer-viewer-bar">
                <div className="fuk-tabs" role="tablist" aria-label="Pass to view">
                  {availableViews.map((key) => (
                    <button
                      key={key}
                      type="button"
                      role="tab"
                      aria-selected={activeView === key}
                      className={`fuk-tab ${activeView === key ? 'active' : ''}`}
                      onClick={() => selectView(key)}
                    >
                      <span>{VIEW_LABELS[key]}</span>
                    </button>
                  ))}
                </div>
                <div className="fuk-layer-viewer-info">
                  {current.isVideo && <Film className="fuk-icon--sm" />}
                  {current.info}
                  {processing && <span>· generating {formatTime(elapsedTime)}</span>}
                </div>
              </div>

              <div className="fuk-layer-viewer-stage">
                {current.isVideo ? (
                  <video
                    key={activeView}
                    ref={videoRef}
                    src={buildImageUrl(current.preview_url || current.url)}
                    controls
                    muted
                    loop
                    preload="metadata"
                    onLoadedMetadata={restorePlayhead}
                    className="fuk-layer-viewer-media"
                  />
                ) : (
                  <ZoomableImage
                    key={activeView}
                    src={buildImageUrl(current.url)}
                    alt={VIEW_LABELS[activeView]}
                    className="fuk-layer-viewer-media"
                  />
                )}
              </div>

              {hasErrors && (
                <div className="fuk-alert fuk-alert--error fuk-alert--block">
                  <div className="fuk-alert-header">
                    <AlertCircle className="fuk-alert-icon" />
                    <span className="fuk-alert-title">Some layers failed</span>
                  </div>
                  {Object.entries(errors).map(([layer, error]) => (
                    <p key={layer} className="fuk-alert-detail">
                      {layer}: {typeof error === 'string' ? error : JSON.stringify(error)}
                    </p>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="fuk-placeholder-card">
              <div className="fuk-placeholder">
                <Layers className="fuk-placeholder-icon" />
                <p className="fuk-placeholder-text">
                  {processing 
                    ? `Generating layers... ${formatTime(elapsedTime)}`
                    : 'Select source and layers, then click Generate'
                  }
                </p>
                {processing && isVideo && (
                  <p className="fuk-placeholder-subtext">
                    Tracking and stabilising passes across frames
                  </p>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Settings Area */}
      <div className="fuk-settings-area">
        <div className="fuk-settings-grid">
          {/* Source Input Card */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">Source Input</h3>
            
            <MediaUploader
              media={sourceInput ? [{ path: sourceInput }] : []}
              onMediaChange={handleSourceChange}
              disabled={processing}
              accept="all"
              initialDir={project?.projectState?.lastState?.lastUploadDir}
              onDirectorySelected={(dir) => project?.updateLastState?.({ lastUploadDir: dir })}
            />
            
            <p className="fuk-help-text">
              Drag from History or upload an image/video
            </p>
            
            {isVideo && (
              <div className="fuk-mt-3">
                <div className="fuk-alert fuk-alert--info">
                  <Film className="fuk-alert-icon" />
                  <span className="fuk-alert-text">Video: passes are tracked and stabilised across frames</span>
                </div>
                <label className="fuk-checkbox-group fuk-mt-2">
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={settings.firstFrameOnly}
                    onChange={(e) => updateSettings({ firstFrameOnly: e.target.checked })}
                    disabled={processing}
                  />
                  <span className="fuk-checkbox-label">Preview first frame only</span>
                </label>
              </div>
            )}
          </div>

          {/* Layer Selection Card */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">Active Layers</h3>
            
            <div className="fuk-layer-toggle">
              <label className="fuk-layer-toggle-item">
                <input
                  type="checkbox"
                  className="fuk-checkbox"
                  checked={settings.layers.depth}
                  onChange={(e) => updateLayer('depth', e.target.checked)}
                  disabled={processing}
                />
                <div className="fuk-layer-toggle-content">
                  <span className="fuk-layer-toggle-name">Depth (Z)</span>
                  <span className="fuk-layer-toggle-desc">Distance from camera</span>
                </div>
              </label>
              
              <label className="fuk-layer-toggle-item">
                <input
                  type="checkbox"
                  className="fuk-checkbox"
                  checked={settings.layers.normals}
                  onChange={(e) => updateLayer('normals', e.target.checked)}
                  disabled={processing}
                />
                <div className="fuk-layer-toggle-content">
                  <span className="fuk-layer-toggle-name">Normals (N)</span>
                  <span className="fuk-layer-toggle-desc">Surface orientation</span>
                </div>
              </label>
              
              <label className="fuk-layer-toggle-item">
                <input
                  type="checkbox"
                  className="fuk-checkbox"
                  checked={settings.layers.crypto}
                  onChange={(e) => updateLayer('crypto', e.target.checked)}
                  disabled={processing}
                />
                <div className="fuk-layer-toggle-content">
                  <span className="fuk-layer-toggle-name">Cryptomatte</span>
                  <span className="fuk-layer-toggle-desc">Per-object ID masks</span>
                </div>
              </label>
            </div>
            
            <p className="fuk-help-text fuk-mt-3">
              {enabledLayersCount} layer{enabledLayersCount !== 1 ? 's' : ''} selected
              {isVideo && ` (video frames)`}
            </p>
          </div>

          {/* Temporal stabilisation (video only) */}
          {isVideo && (settings.layers.depth || settings.layers.normals) && (
            <div className="fuk-card">
              <h3 className="fuk-card-title fuk-mb-3">Temporal Stability</h3>

              <div className="fuk-form-group-compact">
                <label className="fuk-checkbox-group">
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={settings.depthTemporalAlign}
                    onChange={(e) => updateSettings({ depthTemporalAlign: e.target.checked })}
                    disabled={processing}
                  />
                  <span className="fuk-checkbox-label">Align depth scale frame to frame</span>
                </label>
              </div>

              <div className="fuk-form-group-compact">
                <label className="fuk-label">Temporal Smoothing</label>
                <select
                  className="fuk-select"
                  value={settings.depthTemporalSmooth}
                  onChange={(e) => updateSettings({ depthTemporalSmooth: parseInt(e.target.value) })}
                  disabled={processing}
                >
                  <option value={0}>Off</option>
                  <option value={3}>Light (3 frames)</option>
                  <option value={5}>Medium (5 frames)</option>
                  <option value={9}>Strong (9 frames)</option>
                </select>
              </div>

              <p className="fuk-help-text">
                Alignment applies to depth; smoothing applies to depth and
                normals. Smoothing only averages where the picture is still, so
                moving edges don't ghost.
              </p>
            </div>
          )}

          {/* Depth Settings */}
          {settings.layers.depth && (
            <div className="fuk-card">
              <h3 className="fuk-card-title fuk-mb-3">Depth Settings</h3>
              
              <div className="fuk-form-group-compact">
                <label className="fuk-label">Depth Model</label>
                <select
                  className="fuk-select"
                  value={settings.depthModel}
                  onChange={(e) => updateSettings({ depthModel: e.target.value })}
                  disabled={processing}
                >
                  {DEPTH_MODEL_OPTIONS.map(o => (
                    <option key={o.value} value={o.value}>{o.label}</option>
                  ))}
                </select>
              </div>
              
              <div className="fuk-form-group-compact">
                <label className="fuk-label">
                  Range Min: {(settings.depthRangeMin ?? 0).toFixed(2)}
                </label>
                <div className="fuk-input-inline">
                  <input
                    type="range"
                    className="fuk-slider fuk-input--flex-2"
                    value={settings.depthRangeMin ?? 0}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      const updates = { depthRangeMin: val };
                      if (val >= (settings.depthRangeMax ?? 1)) {
                        updates.depthRangeMax = Math.min(val + 0.01, 1.0);
                      }
                      updateSettings(updates);
                    }}
                    min={0}
                    max={1}
                    step={0.01}
                    disabled={processing}
                  />
                  <input
                    type="number"
                    className="fuk-input fuk-input--w-80"
                    value={settings.depthRangeMin ?? 0}
                    onChange={(e) => updateSettings({ depthRangeMin: parseFloat(e.target.value) || 0 })}
                    min={0}
                    max={1}
                    step={0.01}
                    disabled={processing}
                  />
                </div>
              </div>
              
              <div className="fuk-form-group-compact">
                <label className="fuk-label">
                  Range Max: {(settings.depthRangeMax ?? 1).toFixed(2)}
                </label>
                <div className="fuk-input-inline">
                  <input
                    type="range"
                    className="fuk-slider fuk-input--flex-2"
                    value={settings.depthRangeMax ?? 1}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      const updates = { depthRangeMax: val };
                      if (val <= (settings.depthRangeMin ?? 0)) {
                        updates.depthRangeMin = Math.max(val - 0.01, 0.0);
                      }
                      updateSettings(updates);
                    }}
                    min={0}
                    max={1}
                    step={0.01}
                    disabled={processing}
                  />
                  <input
                    type="number"
                    className="fuk-input fuk-input--w-80"
                    value={settings.depthRangeMax ?? 1}
                    onChange={(e) => updateSettings({ depthRangeMax: parseFloat(e.target.value) || 1 })}
                    min={0}
                    max={1}
                    step={0.01}
                    disabled={processing}
                  />
                </div>
              </div>
              
              <div className="fuk-form-group-compact">
                <label className="fuk-checkbox-group">
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={settings.depthNormalize}
                    onChange={(e) => updateSettings({ depthNormalize: e.target.checked })}
                    disabled={processing}
                  />
                  <span className="fuk-checkbox-label">Normalize to 0-1 range</span>
                </label>
              </div>
              
              <div className="fuk-form-group-compact">
                <label className="fuk-checkbox-group">
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={settings.depthInvert}
                    onChange={(e) => updateSettings({ depthInvert: e.target.checked })}
                    disabled={processing}
                  />
                  <span className="fuk-checkbox-label">Invert (near = black)</span>
                </label>
              </div>
            </div>
          )}

          {/* Normals Settings */}
          {settings.layers.normals && (
            <div className="fuk-card">
              <h3 className="fuk-card-title fuk-mb-3">Normals Settings</h3>

              <div className="fuk-form-group-compact">
                <label className="fuk-label">Method</label>
                <select
                  className="fuk-select"
                  value={settings.normalsMethod}
                  onChange={(e) => updateSettings({ normalsMethod: e.target.value, normalsMethodChosen: true })}
                  disabled={processing}
                >
                  {NORMALS_METHOD_OPTIONS.map(o => (
                    <option key={o.value} value={o.value}>{o.label}</option>
                  ))}
                </select>
              </div>

              {settings.normalsMethod === 'lotus' && (
                <div className="fuk-form-group-compact">
                  <label className="fuk-label">Resolution</label>
                  <select
                    className="fuk-select"
                    value={settings.normalsResolution}
                    onChange={(e) => updateSettings({ normalsResolution: parseInt(e.target.value) })}
                    disabled={processing}
                  >
                    {NORMALS_RESOLUTION_OPTIONS.map(o => (
                      <option key={o.value} value={o.value}>{o.label}</option>
                    ))}
                  </select>
                </div>
              )}

              {settings.normalsMethod === 'from_depth' && (
                <div className="fuk-form-group-compact">
                  <label className="fuk-label">Depth Model</label>
                  <select
                    className="fuk-select"
                    value={settings.normalsDepthModel}
                    onChange={(e) => updateSettings({ normalsDepthModel: e.target.value })}
                    disabled={processing}
                  >
                    {DEPTH_MODEL_OPTIONS.map(o => (
                      <option key={o.value} value={o.value}>{o.label}</option>
                    ))}
                  </select>
                  {isVideo && settings.layers.depth && settings.normalsDepthModel === settings.depthModel && (
                    <p className="fuk-help-text">Reuses the depth layer's pass — no second inference</p>
                  )}
                </div>
              )}

              <div className="fuk-form-group-compact">
                <label className="fuk-label">Intensity: {settings.normalsIntensity.toFixed(1)}</label>
                <input
                  type="range"
                  className="fuk-slider"
                  min="0.1"
                  max="3.0"
                  step="0.1"
                  value={settings.normalsIntensity}
                  onChange={(e) => updateSettings({ normalsIntensity: parseFloat(e.target.value) })}
                  disabled={processing}
                />
                <div className="fuk-range-labels">
                  <span>Subtle</span>
                  <span>Strong</span>
                </div>
              </div>

              {settings.normalsMethod === 'from_depth' && (
                <div className="fuk-form-group-compact">
                  <label className="fuk-label">Camera FOV: {settings.normalsFovDeg.toFixed(0)}°</label>
                  <input
                    type="range"
                    className="fuk-slider"
                    min="30"
                    max="120"
                    step="5"
                    value={settings.normalsFovDeg}
                    onChange={(e) => updateSettings({ normalsFovDeg: parseFloat(e.target.value) })}
                    disabled={processing}
                  />
                  <div className="fuk-range-labels">
                    <span>Tele (30°)</span>
                    <span>Wide (120°)</span>
                  </div>
                </div>
              )}
              
              <div className="fuk-form-group-compact">
                <label className="fuk-label">Normal Space</label>
                <select
                  className="fuk-select"
                  value={settings.normalsSpace}
                  onChange={(e) => updateSettings({ normalsSpace: e.target.value })}
                  disabled={processing}
                >
                  <option value="tangent">Tangent Space</option>
                  <option value="object">Object Space</option>
                  <option value="world">World Space</option>
                </select>
              </div>
              
              <div className="fuk-form-group-compact">
                <label className="fuk-checkbox-group">
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={settings.normalsFlipY}
                    onChange={(e) => updateSettings({ normalsFlipY: e.target.checked })}
                    disabled={processing}
                  />
                  <span className="fuk-checkbox-label">Flip Y (OpenGL ↔ DirectX)</span>
                </label>
              </div>
              
              <p className="fuk-help-text">Normals encoded as RGB (XYZ → RGB)</p>
            </div>
          )}

          {/* Cryptomatte Settings */}
          {settings.layers.crypto && (
            <div className="fuk-card">
              <h3 className="fuk-card-title fuk-mb-3">Cryptomatte Settings</h3>
              
              <div className="fuk-form-group-compact">
                <label className="fuk-label">Mode</label>
                <select
                  className="fuk-select"
                  value={settings.cryptoMode}
                  onChange={(e) => updateSettings({ cryptoMode: e.target.value })}
                  disabled={processing}
                >
                  <option value="auto">Everything (SAM 2, automatic)</option>
                  <option value="concepts">Named concepts (SAM 3, text prompts)</option>
                </select>
              </div>

              {settings.cryptoMode === 'concepts' ? (
                <>
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label">Concepts</label>
                    <input
                      type="text"
                      className="fuk-input"
                      placeholder="person, car, chair"
                      value={settings.cryptoConcepts}
                      onChange={(e) => updateSettings({ cryptoConcepts: e.target.value })}
                      disabled={processing}
                    />
                  </div>
                  <p className="fuk-help-text">
                    Every instance of each concept gets its own matte, named after
                    the prompt (person_1, person_2…). Objects entering later are
                    picked up automatically.
                  </p>
                </>
              ) : (
                <>
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label">SAM2 Model</label>
                    <select
                      className="fuk-select"
                      value={settings.cryptoModel}
                      onChange={(e) => updateSettings({ cryptoModel: e.target.value })}
                      disabled={processing}
                    >
                      <option value="sam2_hiera_large">Large (Best Quality)</option>
                      <option value="sam2_hiera_base_plus">Base+ (Good)</option>
                      <option value="sam2_hiera_small">Small (Balanced)</option>
                      <option value="sam2_hiera_tiny">Tiny (Fast)</option>
                    </select>
                  </div>
              
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label">Max Objects: {settings.cryptoMaxObjects}</label>
                    <input
                      type="range"
                      className="fuk-slider"
                      min="10"
                      max="100"
                      step="5"
                      value={settings.cryptoMaxObjects}
                      onChange={(e) => updateSettings({ cryptoMaxObjects: parseInt(e.target.value) })}
                      disabled={processing}
                    />
                    <div className="fuk-range-labels">
                      <span>10</span>
                      <span>100</span>
                    </div>
                  </div>
              
                  <div className="fuk-form-group-compact">
                    <label className="fuk-label">Min Area: {settings.cryptoMinArea}px</label>
                    <input
                      type="range"
                      className="fuk-slider"
                      min="100"
                      max="2000"
                      step="100"
                      value={settings.cryptoMinArea}
                      onChange={(e) => updateSettings({ cryptoMinArea: parseInt(e.target.value) })}
                      disabled={processing}
                    />
                    <div className="fuk-range-labels">
                      <span>Small</span>
                      <span>Large only</span>
                    </div>
                  </div>
              

                  {isVideo && (
                    <div className="fuk-form-group-compact">
                      <label className="fuk-label">Detail</label>
                      <select
                        className="fuk-select"
                        value={settings.cryptoGranularity}
                        onChange={(e) => updateSettings({ cryptoGranularity: e.target.value })}
                        disabled={processing}
                      >
                        <option value="fine">Parts (face, hair, clothing…)</option>
                        <option value="coarse">Whole objects</option>
                      </select>
                    </div>
                  )}

                  {isVideo && (
                    <div className="fuk-form-group-compact">
                      <label className="fuk-label">Re-detect every: {settings.cryptoRedetectInterval || 'off'}{settings.cryptoRedetectInterval ? ' frames' : ''}</label>
                      <input
                        type="range"
                        className="fuk-slider"
                        min="0"
                        max="60"
                        step="5"
                        value={settings.cryptoRedetectInterval}
                        onChange={(e) => updateSettings({ cryptoRedetectInterval: parseInt(e.target.value) })}
                        disabled={processing}
                      />
                      <div className="fuk-range-labels">
                        <span>Off</span>
                        <span>60</span>
                      </div>
                    </div>
                  )}

                  <p className="fuk-help-text">Per-object mattes from Segment Anything 2; re-detection picks up objects that enter or re-appear</p>
                </>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Footer */}
      <Footer
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        generating={processing}
        progress={processing ? { progress: 0.5, phase: 'generating_layers' } : null}
        elapsedSeconds={elapsedTime}
        onGenerate={handleGenerate}
        onCancel={handleCancel}
        canGenerate={!!sourceInput && enabledLayersCount > 0}
        generateLabel={isVideo ? "Generate Video Layers" : "Generate Layers"}
        generatingLabel={isVideo ? "Generating Video Layers..." : "Generating..."}
      />
      <GenerationModal
        isOpen={showModal}
        jobId={generationId}
        type="layers"
        generating={processing}
        progress={progress}
        elapsedSeconds={elapsedTime}
        consoleLog={consoleLog}
        error={genError}
        onCancel={cancel}
        onClose={closeModal}
      />
    </>
  );
}