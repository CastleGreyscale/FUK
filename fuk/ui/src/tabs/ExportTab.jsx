/**
 * Export Tab
 * Export AOV layers to multi-layer EXR for compositing
 * Supports both single image and video sequence export
 */

import { useState, useEffect, useMemo, useCallback, useRef } from 'react';
import { CheckCircle, Download, AlertCircle, Film, Folder } from '../components/Icons';
import InlineImageInput from '../components/InlineImageInput';
import ZoomableImage from '../components/ZoomableImage';
import GenerationModal from '../components/GenerationModal';
import { useLocalStorage } from '../hooks/useLocalStorage';
import { useGeneration } from '../hooks/useGeneration';
import { takeHandoff } from '../hooks/useOpenResult';
import { startTask } from '../utils/api';
import { browseDirectory } from '../utils/fileBrowser';
import { buildImageUrl, API_URL } from '../utils/constants';
import { formatTime } from '../utils/helpers';
import { noteOpened } from '../utils/jobRegistry';
import Footer from '../components/Footer';


const EMPTY_LAYERS = {
  beauty: null,
  depth: null,
  normals: null,
  crypto: null,
};

const DEFAULT_SETTINGS = {
  exports: {
    multiLayerEXR: true,
    singleLayerEXRs: false,
  },
  exrBitDepth: 32,
  exrCompression: 'ZIP',
  exrColorSpace: 'Linear',
  exportFilename: 'export',
  exportPath: '',
  bracketedLatent: false,
  noiseBracketedLatent: false,
  // Bracket tuning. Empty string = "let the backend default apply", so these
  // stay in sync with BRACKET_SCALES / BRACKET_SIGMAS in core/exr_exporter.py
  // instead of restating them here.
  bracketScales: '',
  bracketSigmas: '',
  bracketSeed: '',
  bracketFusion: 'mertens',
  // Tiled VAE decode. Off by default: seams show when blacks are lifted.
  tiledDecode: false,
  // Video sequence settings
  sequenceStartFrame: 1,
  sequencePattern: '{name}.{frame:04d}',
};

// Shown only if /api/export/capabilities cannot be reached. These two are the
// hand-rolled targets, so they are always available — anything wide-gamut needs
// OCIO and has to come from the probe.
const FALLBACK_COLOR_SPACES = [
  { value: 'Linear', name: 'Linear Rec.709 (default)' },
  { value: 'sRGB', name: 'sRGB (display-referred, no transform)' },
];

// Parse a comma/space separated bracket list into numbers.
// Returns null for blank or unparseable input so the backend applies its own
// default rather than receiving a half-parsed list.
const parseFloatList = (text) => {
  if (!text || !text.trim()) return null;
  const parts = text.split(/[,\s]+/).filter(Boolean).map(Number);
  if (!parts.length || parts.some((n) => !Number.isFinite(n))) return null;
  return parts;
};

// Helper to check if a path is a video file
const isVideoPath = (path) => {
  if (!path) return false;
  const ext = path.split('.').pop()?.toLowerCase();
  return ['mp4', 'mov', 'avi', 'webm', 'mkv'].includes(ext);
};

// The generation folder a sequence export works from: the directory of any
// loaded layer, e.g. "api/project/cache/video_layers_007/depth.mp4" ->
// "api/project/cache/video_layers_007". Works for absolute paths too.
const generationPathFor = (layers) => {
  const anyLayerPath = layers.beauty || layers.depth || layers.normals || layers.crypto;
  if (!anyLayerPath) return null;
  const lastSlash = anyLayerPath.lastIndexOf('/');
  return lastSlash > 0 ? anyLayerPath.substring(0, lastSlash) : anyLayerPath;
};

// Offered when the beauty is an ACEScg HDR sequence. Writing ACEScg from an
// ACEScg source is an identity in the exporter and needs no OCIO, so it is
// valid even on a seat whose capabilities probe left ACEScg out.
const ACES_PASSTHROUGH_OPTION = { value: 'ACEScg', name: 'ACEScg (AP1) — passthrough' };

export default function ExportTab({ config, activeTab, setActiveTab, project }) {
  // Settings
  const [localSettings, setLocalSettings] = useLocalStorage('fuk_export_settings', DEFAULT_SETTINGS);
  
  const settings = useMemo(() => {
    if (project?.projectState?.tabs?.export) {
      return { ...DEFAULT_SETTINGS, ...project.projectState.tabs.export };
    }
    return { ...DEFAULT_SETTINGS, ...localSettings };
  }, [project?.projectState?.tabs?.export, localSettings]);
  
  const updateSettings = useCallback((updates) => {
    const newSettings = { ...settings, ...updates };
    
    if (project?.isProjectLoaded && project.updateTabState) {
      project.updateTabState('export', newSettings);
    } else {
      setLocalSettings(newSettings);
    }
  }, [project, settings, setLocalSettings]);
  
  // Layer inputs
  const [layers, setLayers] = useState(EMPTY_LAYERS);

  // Video mode - auto-detected from dropped layers
  const [isVideoMode, setIsVideoMode] = useState(false);

  // Restore the loaded layer inputs from project lastState, once per project
  // file, so they survive tab switches and reloads.
  const restoredFileRef = useRef(null);
  useEffect(() => {
    const filename = project?.currentFilename;
    if (!filename || restoredFileRef.current === filename) return;
    restoredFileRef.current = filename;
    const saved = project.projectState?.lastState?.lastExportInputs;
    setLayers({ ...EMPTY_LAYERS, ...saved?.layers });
    setIsVideoMode(saved?.isVideoMode ?? false);
    setExportResult(takeHandoff('export_exr') || takeHandoff('export_exr_sequence'));
  }, [project?.currentFilename, project?.projectState]);

  const rememberInputs = (newLayers, videoMode) => {
    project?.updateLastState?.({
      lastExportInputs: { layers: newLayers, isVideoMode: videoMode },
    });
  };

  // UI state
  const [exportResult, setExportResult] = useState(null);
  const runShotRef = useRef(null);      // the shot the running job was started in
  const [localError, setLocalError] = useState(null);  // For validation errors only

  // Export capabilities, fetched once. The colour space list is probed against
  // the loaded OCIO config on the backend — a target the seat's config cannot
  // resolve never reaches this dropdown.
  const [capabilities, setCapabilities] = useState(null);

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_URL}/api/export/capabilities`)
      .then((r) => r.json())
      .then((data) => { if (!cancelled) setCapabilities(data); })
      .catch((err) => console.warn('[ExportTab] capabilities unavailable:', err));
    return () => { cancelled = true; };
  }, []);

  const ocio = capabilities?.exr?.ocio;

  // Beauty source detection. An SDR -> HDR pass has no latent; its beauty is
  // an ACEScg float EXR (a sequence for video, one file for a still), and
  // the export uses it in place of the 8-bit preview. Exporting that with
  // the saved default (usually Linear Rec.709) runs the AP1 -> 709 matrix on
  // footage already in the working space, so for an ACES source the target
  // defaults to ACEScg — an untouched passthrough.
  //
  // The override is per source and never written to settings: the saved
  // default still applies to latent exports, and loading a different source
  // starts fresh. Changing the dropdown while an ACES source is loaded
  // changes only the override.
  const generationPath = useMemo(() => generationPathFor(layers), [layers]);
  const [beautySource, setBeautySource] = useState(null);
  const [sourceColorOverride, setSourceColorOverride] = useState(null);

  useEffect(() => {
    setBeautySource(null);
    setSourceColorOverride(null);
    if (!generationPath) return;
    let cancelled = false;
    fetch(`${API_URL}/api/export/beauty-source?generation_path=${encodeURIComponent(generationPath)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (cancelled || !data) return;
        setBeautySource(data);
        if (data.is_aces) setSourceColorOverride('ACEScg');
      })
      .catch((err) => console.warn('[ExportTab] beauty source probe failed:', err));
    return () => { cancelled = true; };
  }, [generationPath]);

  const beautyIsAces = !!beautySource?.is_aces;
  const effectiveColorSpace = sourceColorOverride ?? settings.exrColorSpace;

  const colorSpaces = useMemo(() => {
    const base = capabilities?.exr?.color_spaces || FALLBACK_COLOR_SPACES;
    if (!beautyIsAces) return base;
    return [ACES_PASSTHROUGH_OPTION, ...base.filter((cs) => cs.value !== 'ACEScg')];
  }, [capabilities, beautyIsAces]);

  const handleColorSpaceChange = (value) => {
    if (beautyIsAces) setSourceColorOverride(value);
    else updateSettings({ exrColorSpace: value });
  };


  // Generation state (replaces local processing/timer)
const {
    generating: exporting,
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

  // Combine errors from both sources
  const error = genError || localError;

  // Detect if any layer is a video
  const hasVideoLayers = useMemo(() => {
    return Object.values(layers).some(path => isVideoPath(path));
  }, [layers]);
  
  const updateLayer = (layerName, path) => {
    const newLayers = { ...layers, [layerName]: path };
    setLayers(newLayers);
    setExportResult(null);
    setLocalError(null);

    // Auto-detect video mode when a video is added
    const videoMode = isVideoMode || isVideoPath(path);
    setIsVideoMode(videoMode);
    rememberInputs(newLayers, videoMode);
  };
  
  // Handle layers pack drop - populate all layer inputs at once
  const handleLayersPackDrop = useCallback((genData) => {
    console.log('[ExportTab] Layers pack detected:', genData.metadata);
    
    // Check if this is a video layers pack
    const isVideo = genData.metadata?.is_video || false;
    
    // Populate all available layers
    const newLayers = { ...layers };
    const availableLayers = genData.metadata.available_layers || {};
    
    // Get layers from available_layers (includes beauty if present)
    if (availableLayers.beauty) {
      newLayers.beauty = availableLayers.beauty;
    }
    if (availableLayers.depth) {
      newLayers.depth = availableLayers.depth;
    }
    if (availableLayers.normals) {
      newLayers.normals = availableLayers.normals;
    }
    if (availableLayers.crypto) {
      newLayers.crypto = availableLayers.crypto;
    }
    
    // Fallback: if no beauty in available_layers, try preview path
    if (!newLayers.beauty && genData.preview) {
      if (genData.preview.includes('source.mp4') || genData.preview.includes('source.png')) {
        newLayers.beauty = genData.preview;
      }
    }
    
    setLayers(newLayers);
    setIsVideoMode(isVideo);
    setExportResult(null);
    setLocalError(null);
    rememberInputs(newLayers, isVideo);

    console.log('[ExportTab] Populated layers:', newLayers, 'video mode:', isVideo);
  }, [layers, project?.updateLastState]);
  
  const updateExport = (exportName, enabled) => {
    updateSettings({
      exports: {
        ...settings.exports,
        [exportName]: enabled,
      }
    });
  };
  
  // Browse for export directory
  const handleBrowseSaveLocation = async () => {
    try {
      const lastExportDir = project?.projectState?.lastState?.lastExportDir;
      const data = await browseDirectory({
        title: isVideoMode ? 'Select Output Directory' : 'Select Export Directory',
        initialDir: settings.exportPath || lastExportDir || project?.projectFolder || null,
      });

      if (data.success && data.directory) {
        updateSettings({ exportPath: data.directory });
        // Persist last used export directory to project file
        if (project?.updateLastState) {
          project.updateLastState({ lastExportDir: data.directory });
        }
      }
    } catch (err) {
      console.error('Browse failed:', err);
    }
  };

  const handleExport = async () => {
    if (!layers.beauty && !layers.depth && !layers.normals && !layers.crypto) {
      setLocalError('Please add at least one layer to export');
      return;
    }

    if (!settings.exports.multiLayerEXR && !settings.exports.singleLayerEXRs) {
      setLocalError('Please select at least one export type');
      return;
    }

    setExportResult(null);
    setLocalError(null);

    try {
      const taskType = isVideoMode ? 'export_exr_sequence' : 'export_exr';

      // Bracket options, shared by both payloads. The sequence payload used to
      // omit these entirely, so ticking a bracket box in video mode silently
      // exported a plain single decode.
      const bracketOptions = {
        bracketed_latent: settings.bracketedLatent,
        noise_bracketed_latent: settings.noiseBracketedLatent,
        bracket_fusion: settings.bracketFusion || null,
        bracket_scales: parseFloatList(settings.bracketScales),
        noise_bracket_sigmas: parseFloatList(settings.bracketSigmas),
        bracket_seed: settings.bracketSeed === '' ? null : parseInt(settings.bracketSeed, 10),
        tiled_decode: settings.tiledDecode,
      };

      let payload;

      if (isVideoMode) {
        // EXRSequenceExportRequest needs generation_path or beauty_latent + aov_layers.
        // generationPath is derived from the loaded layers (generationPathFor).

        // Build aov_layers (everything except beauty)
        const aovLayers = {};
        if (layers.depth) aovLayers.depth = layers.depth;
        if (layers.normals) aovLayers.normals = layers.normals;
        if (layers.crypto) aovLayers.crypto = layers.crypto;

        payload = {
          generation_path: generationPath,
          aov_layers: aovLayers,
          bit_depth: settings.exrBitDepth,
          compression: settings.exrCompression,
          // Sent for the sequence too, or the sequence and the still of one
          // generation land in different colour spaces without saying so.
          color_space: effectiveColorSpace,
          filename: settings.exportFilename,
          export_path: settings.exportPath || null,
          start_frame: settings.sequenceStartFrame,
          filename_pattern: `${settings.exportFilename}.{frame:04d}.exr`,
          ...bracketOptions,
        };
      } else {
        // ExportEXRRequest accepts layers directly
        payload = {
          layers: {
            beauty: layers.beauty,
            depth: layers.depth,
            normals: layers.normals,
            crypto: layers.crypto,
          },
          bit_depth: settings.exrBitDepth,
          compression: settings.exrCompression,
          color_space: effectiveColorSpace,
          multi_layer: settings.exports.multiLayerEXR,
          single_files: settings.exports.singleLayerEXRs,
          filename: settings.exportFilename,
          export_path: settings.exportPath || null,
          use_latent: true,
          ...bracketOptions,
        };
      }

      runShotRef.current = project?.currentFilename;
      const data = await startTask(taskType, payload);
      startGeneration(data.generation_id);
    } catch (err) {
      console.error('Export failed:', err);
      setLocalError(err.message);
    }
  };

  useEffect(() => {
    if (!genResult || genResult.status !== 'complete' || !genResult.result) return;
    // Another shot is open by now: the job strip's link leads back.
    if (runShotRef.current !== project?.currentFilename) return;
    setExportResult(genResult.result);
    noteOpened(generationId);
  }, [genResult]);

  const availableLayersCount = Object.values(layers).filter(v => v !== null).length;
  const canExport = availableLayersCount > 0 && (settings.exports.multiLayerEXR || settings.exports.singleLayerEXRs);
  
  // Get the largest layer for main preview
  const mainPreview = layers.beauty || layers.depth || layers.normals || layers.crypto;
  const mainPreviewIsVideo = isVideoPath(mainPreview);
  
  return (
    <>
      {/* Preview Area */}
      <div className="fuk-preview-area">
        <div className="fuk-preview-centered">
          {/* Main preview */}
          <div className="fuk-preview-main">
            {mainPreview ? (
              <div className="fuk-media-container">
                {mainPreviewIsVideo ? (
                  <video
                    src={buildImageUrl(mainPreview)}
                    controls
                    muted
                    loop
                    className="fuk-media-preview"
                  />
                ) : (
                  <ZoomableImage
                    src={buildImageUrl(mainPreview)}
                    alt="Preview"
                    className="fuk-preview-media"
                  />
                )}
              </div>
            ) : (
              <div className="fuk-placeholder-card fuk-placeholder-card--ratio">
                <div className="fuk-placeholder">
                  <Download className="fuk-placeholder-icon" />
                  <p className="fuk-placeholder-text">Drag layers from History to export</p>
                </div>
              </div>
            )}
          </div>
          
          {/* Video Mode Indicator */}
          {isVideoMode && (
            <div className="fuk-video-mode-badge">
              <Film className="fuk-icon fuk-icon--sm" />
              <span>Video Sequence Export</span>
            </div>
          )}
          
          {/* Export Result */}
          {exportResult && (
            <div className="fuk-result-banner fuk-result-banner--success">
              <div className="fuk-result-content">
                <CheckCircle className="fuk-icon fuk-icon--lg" />
                <span className="fuk-result-text">
                  {isVideoMode 
                    ? `Exported ${exportResult.frame_count} frames`
                    : 'Export Complete'}
                </span>
              </div>
              {exportResult.output_path && (
                <p className="fuk-text-sm fuk-text-muted fuk-mt-1">
                  {exportResult.output_path}
                </p>
              )}
              {exportResult.output_dir && (
                <p className="fuk-text-sm fuk-text-muted fuk-mt-1">
                  {exportResult.output_dir}
                </p>
              )}
              {exportResult.total_size_mb && (
                <p className="fuk-text-sm fuk-text-muted">
                  Total size: {exportResult.total_size_mb.toFixed(2)} MB
                </p>
              )}
              {exportResult.beauty_source === 'hdr_exr' && (
                <p className="fuk-text-sm fuk-text-muted">
                  Beauty from the SDR → HDR float EXR (no latent)
                </p>
              )}
            </div>
          )}
          
          {/* Error */}
          {error && (
            <div className="fuk-result-banner fuk-result-banner--error">
              <div className="fuk-result-content fuk-result-content--error">
                <AlertCircle className="fuk-icon fuk-icon--lg" />
                <span className="fuk-result-text">{error}</span>
              </div>
            </div>
          )}
        </div>
      </div>
      
      {/* Sidebar */}
      <div className="fuk-settings-area">
        <div className="fuk-settings-grid">
          {/* Layer Inputs */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">
              AOV Layers
              {isVideoMode && <span className="fuk-badge fuk-badge--info fuk-ml-2">Video</span>}
            </h3>
            
            <div className="layer-inputs-grid">
              <InlineImageInput
                label="Beauty"
                required
                value={layers.beauty}
                onChange={(path) => updateLayer('beauty', path)}
                onLayersPackDrop={handleLayersPackDrop}
                disabled={exporting}
                placeholder="Beauty pass"
              />
              
              <InlineImageInput
                label="Depth"
                value={layers.depth}
                onChange={(path) => updateLayer('depth', path)}
                onLayersPackDrop={handleLayersPackDrop}
                disabled={exporting}
                placeholder="Depth map"
              />
              
              <InlineImageInput
                label="Normals"
                value={layers.normals}
                onChange={(path) => updateLayer('normals', path)}
                onLayersPackDrop={handleLayersPackDrop}
                disabled={exporting}
                placeholder="Normal map"
              />
              
              <InlineImageInput
                label="Crypto"
                value={layers.crypto}
                onChange={(path) => updateLayer('crypto', path)}
                onLayersPackDrop={handleLayersPackDrop}
                disabled={exporting}
                placeholder="Cryptomatte"
              />
            </div>
            
            <p className="fuk-help-text fuk-help-text--sm">
              Drag from History or click to upload
            </p>
          </div>

          {/* Save Location */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-3">Save Location</h3>
            
            <div className="export-filename-group">
              <label className="fuk-label">
                {isVideoMode ? 'Sequence Name' : 'Filename'}
              </label>
              <div className="export-filename-row">
                <input
                  type="text"
                  className="fuk-input"
                  value={settings.exportFilename}
                  onChange={(e) => updateSettings({ exportFilename: e.target.value })}
                  placeholder="export"
                  disabled={exporting}
                />
                <span className="extension">
                  {isVideoMode ? '.####.exr' : '.exr'}
                </span>
              </div>
              {isVideoMode && (
                <p className="fuk-help-text fuk-help-text--sm fuk-help-text--inline">
                  Output: {settings.exportFilename}.0001.exr, {settings.exportFilename}.0002.exr, ...
                </p>
              )}
            </div>
            
            {/* Video-specific: Start Frame */}
            {isVideoMode && (
              <div className="fuk-form-section">
                <label className="fuk-label">Start Frame</label>
                <input
                  type="number"
                  className="fuk-input fuk-input--compact"
                  value={settings.sequenceStartFrame}
                  onChange={(e) => updateSettings({ sequenceStartFrame: parseInt(e.target.value) || 1 })}
                  min={0}
                  disabled={exporting}
                />
              </div>
            )}
            
            <div className="fuk-form-section">
              <label className="fuk-label">Export To</label>
              <div className="save-location-row">
                <input
                  type="text"
                  className={`fuk-input ${settings.exportPath ? 'fuk-input--readonly-filled' : 'fuk-input--readonly'}`}
                  value={settings.exportPath || '(project cache)'}
                  readOnly
                />
                <button
                  className="fuk-btn fuk-btn-secondary"
                  onClick={handleBrowseSaveLocation}
                  disabled={exporting}
                  title="Browse for export directory"
                >
                  <Folder className="fuk-icon fuk-icon--md" />
                </button>
              </div>

              <p className="fuk-help-text fuk-help-text--sm fuk-help-text--inline">
                Leave empty to save in project cache
              </p>
            </div>
          </div>

          {/* Export Options - Compact */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-2">Export Format</h3>
            
            <div className="fuk-export-format-group">
              <label className="fuk-checkbox-group fuk-export-format-item">
                <input
                  type="checkbox"
                  className="fuk-checkbox"
                  checked={settings.exports.multiLayerEXR}
                  onChange={(e) => updateExport('multiLayerEXR', e.target.checked)}
                  disabled={exporting}
                />
                <div>
                  <span className="fuk-export-format-label">Multi-Layer</span>
                  <span className="fuk-export-format-desc">
                    {isVideoMode ? 'All AOVs per frame' : 'All AOVs in one file'}
                  </span>
                </div>
              </label>
              
              <label className="fuk-checkbox-group fuk-export-format-item">
                <input
                  type="checkbox"
                  className="fuk-checkbox"
                  checked={settings.exports.singleLayerEXRs}
                  onChange={(e) => updateExport('singleLayerEXRs', e.target.checked)}
                  disabled={exporting}
                />
                <div>
                  <span className="fuk-export-format-label">Separate Files</span>
                  <span className="fuk-export-format-desc">
                    {isVideoMode ? 'One sequence per AOV' : 'One file per AOV'}
                  </span>
                </div>
              </label>
            </div>
          </div>

          {/* EXR Settings - Compact Row Layout */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-2">EXR Settings</h3>
            
            <div className="fuk-form-stack">
              <div className="compact-form-row">
                <label className="fuk-label">Bit Depth</label>
                <select
                  className="fuk-select fuk-select--compact"
                  value={settings.exrBitDepth}
                  onChange={(e) => updateSettings({ exrBitDepth: parseInt(e.target.value) })}
                  disabled={exporting}
                >
                  <option value="16">16-bit Half</option>
                  <option value="32">32-bit Float</option>
                </select>
              </div>
              
              <div className="compact-form-row">
                <label className="fuk-label">Compress</label>
                <select
                  className="fuk-select fuk-select--compact"
                  value={settings.exrCompression}
                  onChange={(e) => updateSettings({ exrCompression: e.target.value })}
                  disabled={exporting}
                >
                  <option value="ZIP">ZIP</option>
                  <option value="PIZ">PIZ</option>
                  <option value="PXR24">PXR24</option>
                  <option value="DWAA">DWAA</option>
                  <option value="NONE">None</option>
                </select>
              </div>
              
              <div className="compact-form-row">
                <label className="fuk-label">Color</label>
                <select
                  className="fuk-select fuk-select--compact"
                  value={effectiveColorSpace}
                  onChange={(e) => handleColorSpaceChange(e.target.value)}
                  disabled={exporting}
                  title={
                    'Output color space for the beauty pass. AOVs (depth, normals, '
                    + 'cryptomatte) are never transformed.\n\n'
                    + 'Output is treated as sRGB-encoded because that is what the '
                    + 'model was trained on. That is an assumption, not a '
                    + 'measurement — but it is the right one for web-scraped '
                    + 'training data and there is no better one available.'
                  }
                >
                  {/* A saved project can name a target this seat can no longer
                      deliver (config changed, OCIO uninstalled). Keep it
                      selected and say so rather than showing a blank select —
                      the backend falls back to linear Rec.709 either way. */}
                  {!colorSpaces.some((cs) => cs.value === effectiveColorSpace) && (
                    <option value={effectiveColorSpace}>
                      {effectiveColorSpace} (unavailable — exports as Linear)
                    </option>
                  )}
                  {colorSpaces.map((cs) => (
                    <option key={cs.value} value={cs.value}>{cs.name || cs.value}</option>
                  ))}
                </select>
              </div>

              {beautySource?.kind === 'exr' && (
                <p className="fuk-help-text fuk-help-text--sm">
                  {beautyIsAces
                    ? (effectiveColorSpace === 'ACEScg'
                        ? `${beautySource.label} HDR source detected (${beautySource.folder}) — `
                          + (beautySource.colorspace === 'acescct'
                              ? 'decoded to linear ACEScg, no gamut change.'
                              : 'written untouched, no transform.')
                        : `${beautySource.label} HDR source — converting AP1 → ${effectiveColorSpace}. `
                          + 'Pick ACEScg for a passthrough.')
                    : `HDR source detected (${beautySource.label}, ${beautySource.folder}).`}
                </p>
              )}

              {/* Which config is in play. An artist needs to see that FUK
                  picked up the facility config and did not silently fall back. */}
              {ocio && (
                <p className="fuk-help-text fuk-help-text--sm">
                  {ocio.available
                    ? `OCIO ${ocio.version} · ${ocio.config_source} config · ${ocio.config_path}`
                    : `OpenColorIO unavailable${ocio.error ? ` (${ocio.error})` : ''} — `
                      + 'only Linear Rec.709 and sRGB are offered. Install with '
                      + 'pip install opencolorio'}
                </p>
              )}

              <label className="fuk-checkbox-group" style={{alignItems: 'flex-start'}}>
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={settings.tiledDecode}
                    onChange={(e) => updateSettings({ tiledDecode: e.target.checked })}
                    disabled={exporting}
                    style={{marginTop: '0.1rem'}}
                  />
                  <div>
                    <span className="fuk-label">Tiled Decode</span>
                    <p className="fuk-help-text fuk-help-text--sm">
                      Decode in tiles so it fits on the GPU instead of falling
                      back to a slow CPU decode. Tile seams can show when black
                      levels are lifted in grade
                    </p>
                  </div>
                </label>

              <label className="fuk-checkbox-group" style={{alignItems: 'flex-start'}}>
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={settings.bracketedLatent}
                    onChange={(e) => updateSettings({ bracketedLatent: e.target.checked })}
                    disabled={exporting}
                    style={{marginTop: '0.1rem'}}
                  />
                  <div>
                    <span className="fuk-label">Bracketed Latent</span>
                    <p className="fuk-help-text fuk-help-text--sm">
                      Fuse 0.85× / 1.0× / 1.15× decodes for extended dynamic range
                    </p>
                  </div>
                </label>

              <label className="fuk-checkbox-group" style={{alignItems: 'flex-start'}}>
                  <input
                    type="checkbox"
                    className="fuk-checkbox"
                    checked={settings.noiseBracketedLatent}
                    onChange={(e) => updateSettings({ noiseBracketedLatent: e.target.checked })}
                    disabled={exporting}
                    style={{marginTop: '0.1rem'}}
                  />
                  <div>
                    <span className="fuk-label">Noise Bracketed Latent</span>
                    <p className="fuk-help-text fuk-help-text--sm">
                      Fuse σ=0 / 0.025 / 0.05 noise-perturbed decodes for softer shadow detail
                    </p>
                  </div>
                </label>

              {(settings.bracketedLatent || settings.noiseBracketedLatent) && (
                <>
                  <div className="compact-form-row">
                    <label className="fuk-label">Fusion</label>
                    <select
                      className="fuk-select fuk-select--compact"
                      value={settings.bracketFusion}
                      onChange={(e) => updateSettings({ bracketFusion: e.target.value })}
                      disabled={exporting}
                    >
                      <option value="mertens">Mertens (bounded 0–1)</option>
                      <option value="debevec">Debevec (true HDR, &gt;1)</option>
                      <option value="average">Average (linear mean)</option>
                    </select>
                  </div>

                  {settings.bracketedLatent && (
                    <div className="compact-form-row">
                      <label className="fuk-label">Scales</label>
                      <input
                        type="text"
                        className="fuk-input fuk-input--compact"
                        value={settings.bracketScales}
                        onChange={(e) => updateSettings({ bracketScales: e.target.value })}
                        placeholder="0.85, 1.0, 1.15"
                        disabled={exporting}
                      />
                    </div>
                  )}

                  {settings.noiseBracketedLatent && (
                    <>
                      <div className="compact-form-row">
                        <label className="fuk-label">Sigmas</label>
                        <input
                          type="text"
                          className="fuk-input fuk-input--compact"
                          value={settings.bracketSigmas}
                          onChange={(e) => updateSettings({ bracketSigmas: e.target.value })}
                          placeholder="0.0, 0.025, 0.05"
                          disabled={exporting}
                        />
                      </div>
                      <div className="compact-form-row">
                        <label className="fuk-label">Seed</label>
                        <input
                          type="number"
                          className="fuk-input fuk-input--compact"
                          value={settings.bracketSeed}
                          onChange={(e) => updateSettings({ bracketSeed: e.target.value })}
                          placeholder="42"
                          disabled={exporting}
                        />
                      </div>
                    </>
                  )}

                  <p className="fuk-help-text fuk-help-text--sm">
                    Blank = backend default. Mertens fuses for looks and cannot
                    exceed 1.0 whatever the spread; only Debevec writes true
                    over-range, and it needs a dark bracket to recover from —
                    0.85× caps recovery at about a quarter stop, try 0.25×.
                  </p>
                </>
              )}
            </div>
          </div>

          {/* Channel Summary - Compact */}
          <div className="fuk-card">
            <h3 className="fuk-card-title fuk-mb-2">Channels</h3>
            
            <div className="fuk-channel-grid">
              <div className={`fuk-channel-item ${layers.beauty ? 'fuk-channel-item--active' : ''}`}>
                <span className="fuk-channel-name">R,G,B</span>
                <span className={`fuk-channel-status ${layers.beauty ? 'fuk-channel-status--active' : ''}`}>
                  {layers.beauty ? '✓' : '—'}
                </span>
              </div>
              <div className={`fuk-channel-item ${layers.depth ? 'fuk-channel-item--active' : ''}`}>
                <span className="fuk-channel-name">Z</span>
                <span className={`fuk-channel-status ${layers.depth ? 'fuk-channel-status--active' : ''}`}>
                  {layers.depth ? '✓' : '—'}
                </span>
              </div>
              <div className={`fuk-channel-item ${layers.normals ? 'fuk-channel-item--active' : ''}`}>
                <span className="fuk-channel-name">N.XYZ</span>
                <span className={`fuk-channel-status ${layers.normals ? 'fuk-channel-status--active' : ''}`}>
                  {layers.normals ? '✓' : '—'}
                </span>
              </div>
              <div className={`fuk-channel-item ${layers.crypto ? 'fuk-channel-item--active' : ''}`}>
                <span className="fuk-channel-name">Crypto</span>
                <span className={`fuk-channel-status ${layers.crypto ? 'fuk-channel-status--active' : ''}`}>
                  {layers.crypto ? '✓' : '—'}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Footer */}
      <Footer
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        generating={exporting}
        progress={exporting ? { progress: 0.5, phase: 'exporting' } : null}
        elapsedSeconds={elapsedTime}
        onGenerate={handleExport}
        onCancel={cancel}
        canGenerate={canExport}
        generateLabel={isVideoMode 
          ? `Export Sequence${settings.exportFilename ? ` (${settings.exportFilename})` : ''}`
          : `Export EXR${settings.exportFilename ? ` (${settings.exportFilename})` : ''}`
        }
        generatingLabel={isVideoMode ? "Exporting Sequence..." : "Exporting..."}
      />
      <GenerationModal
        isOpen={showModal}
        jobId={generationId}
        type="export"
        generating={exporting}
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