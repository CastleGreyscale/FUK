/**
 * What the Pre-Processors, Post-Processors and Layers tabs show and remember of
 * a finished task. Used by the tabs when a job ends in front of them, and by
 * the job strip's link (useOpenResult) when it ended while you were elsewhere.
 */

import { isVideoFile } from '../components/MediaUploader';

/** The picture of a preprocess result; a sequence has a preview of its own. */
export const preprocessUrl = (data) => (data.is_sequence
  ? (data.preview_url || data.output_url)
  : (data.output_url || data.url));

export const preprocessState = (data, { sourceInput, method, isVideo, params }) => ({
  lastPreprocessPreview: preprocessUrl(data),
  lastPreprocessMeta: {
    isVideo,
    isSequence: data.is_sequence || false,
    method,
    sourceInput,
    frameCount: data.frame_count || 0,
    params,
  },
});

export function postprocessResult(data) {
  const common = {
    url: data.output_url,
    path: data.output_path,
    method: data.method,
  };
  if (data.is_hdr) {
    // SDR → HDR. What shows here is a tonemapped preview; the EXRs and the
    // HLG master (a single EXR, for a still) are the outputs.
    return {
      ...common,
      type: data.is_still ? 'image' : 'video',
      inputSize: data.input_size,
      outputSize: data.output_size,
      frameCount: data.frame_count,
      isHdr: true,
      exrDir: data.exr_dir,
      exrPath: data.exr_path,
      exrFrames: data.exr_frames,
      hdrStats: data.hdr_stats,
      exrColorspace: data.exr_colorspace,
      hlgPath: data.hlg_path,
    };
  }
  if (data.frame_count || data.output_size) {     // an upscaled video, or image
    return {
      ...common,
      type: data.frame_count ? 'video' : 'image',
      inputSize: data.input_size,
      outputSize: data.output_size,
      scale: data.scale,
      ...(data.frame_count ? { frameCount: data.frame_count } : {}),
    };
  }
  return {                                        // interpolation
    ...common,
    type: 'video',
    sourceFps: data.source_fps,
    targetFps: data.target_fps,
    multiplier: data.multiplier,
  };
}

export const postprocessState = (result, { sourceInput, processType }) => ({
  lastPostprocessPreview: result.url,
  lastPostprocessMeta: {
    isVideo: result.type === 'video',
    processType,
    sourceInput,
    scale: result.scale,
    inputSize: result.inputSize,
    outputSize: result.outputSize,
    method: result.method,
    frameCount: result.frameCount,
    targetFps: result.targetFps,
    sourceFps: result.sourceFps,
    multiplier: result.multiplier,
    isHdr: result.isHdr,
    exrDir: result.exrDir,
    exrPath: result.exrPath,
    exrFrames: result.exrFrames,
    hdrStats: result.hdrStats,
    exrColorspace: result.exrColorspace,
    hlgPath: result.hlgPath,
  },
});

/** The server's layers ({ url, path, ... } each) as the preview shows them. */
export function layerObjects(layers) {
  const out = {};
  for (const [name, info] of Object.entries(layers || {})) {
    const layer = typeof info === 'string' ? { url: info } : { ...info };
    layer.name = name.charAt(0).toUpperCase() + name.slice(1);
    // Decide from the file itself: a first-frame preview of a video
    // source comes back as PNGs, which must not go into a <video>.
    layer.isVideo = isVideoFile(layer.preview_url || layer.url);
    if (layer.frame_count) layer.info = `${layer.frame_count} frames`;
    else if (layer.model) layer.info = layer.model;
    else if (layer.method) layer.info = layer.method;
    else if (layer.num_objects != null) layer.info = `${layer.num_objects} objects`;
    out[name] = layer;
  }
  return out;
}

export const layersState = (data, { sourceInput, isVideo, layers }) => ({
  lastLayersPreview: data.layers,
  lastLayersMeta: { sourceInput, isVideo, layers, generatedLayers: layerObjects(data.layers) },
});
