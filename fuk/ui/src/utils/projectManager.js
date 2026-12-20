/**
 * FUK Project Manager
 * Handles project file discovery, loading, saving, and versioning
 */

/**
 * Deep merge two objects
 * Recursively merges nested objects, with source taking precedence
 */
function deepMerge(target, source) {
  const result = { ...target };
  
  for (const key in source) {
    if (source[key] !== undefined) {
      if (source[key] && typeof source[key] === 'object' && !Array.isArray(source[key])) {
        // Recursively merge objects
        result[key] = deepMerge(target[key] || {}, source[key]);
      } else {
        // Direct assignment for primitives and arrays
        result[key] = source[key];
      }
    }
  }
  
  return result;
}

// Default config - can be overridden by user config
const DEFAULT_PROJECT_CONFIG = {
  versionFormat: 'date',  // 'date' (251229) or 'sequential' (v01)
  cacheFolder: 'cache',   // Relative to Fuk project folder
  autoSaveInterval: null, // null = disabled, or milliseconds
};

/**
 * Generate version string based on format
 */
export function generateVersion(format = 'date') {
  if (format === 'date') {
    const now = new Date();
    const yy = String(now.getFullYear()).slice(-2);
    const mm = String(now.getMonth() + 1).padStart(2, '0');
    const dd = String(now.getDate()).padStart(2, '0');
    return `${yy}${mm}${dd}`;
  } else {
    // Sequential - caller needs to provide context
    return 'v01';
  }
}

/**
 * Generate next sequential version
 */
export function getNextSequentialVersion(existingVersions) {
  const versionNumbers = existingVersions
    .filter(v => v.startsWith('v'))
    .map(v => parseInt(v.slice(1), 10))
    .filter(n => !isNaN(n));
  
  const maxVersion = versionNumbers.length > 0 ? Math.max(...versionNumbers) : 0;
  return `v${String(maxVersion + 1).padStart(2, '0')}`;
}

/**
 * Shot file names: `{project}_{id}_{version}.json`.
 *
 * Shot id is alphanumeric + hyphens (`01`, `01a`, `intro`, `Main-2`). No
 * underscores in shot ids — they're the field separator.
 *
 * Older FUK wrote `{project}_shot{id}_{version}.json`. Those still parse, with
 * the `shot` marker stripped (`proj_shot01_251229.json` is shot `01`), so a
 * new shot id may not start with "shot". "storyboard" is reserved too:
 * storyboard snapshots are `{project}_storyboard_{YYMMDD}.json`.
 *
 * shot_files.py mirrors these rules; change both together.
 */
const SHOT_ID_RE_SOURCE = '[A-Za-z0-9][A-Za-z0-9-]*';
export const SHOT_ID_PATTERN = new RegExp(`^${SHOT_ID_RE_SOURCE}$`);
const SHOT_FILENAME_RE = new RegExp(`^(.+)_(${SHOT_ID_RE_SOURCE})_(\\d{6}[a-z]*|v\\d+)$`);
const LEGACY_SEGMENT_RE = new RegExp(`^shot(${SHOT_ID_RE_SOURCE})$`, 'i');
const LEGACY_LOOSE_RE = new RegExp(`^(.+)_shot(${SHOT_ID_RE_SOURCE})_(.+)$`, 'i');
const RESERVED_SHOT_IDS = new Set(['storyboard']);

export function isValidShotId(id) {
  return typeof id === 'string' && SHOT_ID_PATTERN.test(id);
}

/** Why `id` can't name a new shot, or null if it can. */
export function newShotIdProblem(id) {
  if (!isValidShotId(id) || id.length > 32) {
    return 'Shot id: 1-32 chars, alphanumeric or hyphens, must start alphanumeric. No underscores or spaces.';
  }
  if (id.toLowerCase().startsWith('shot')) {
    return 'Shot id can\'t start with "shot": old shot files use that prefix.';
  }
  if (RESERVED_SHOT_IDS.has(id.toLowerCase())) {
    return `"${id}" is reserved; pick another shot id.`;
  }
  return null;
}

export function parseProjectFilename(filename) {
  const base = filename.replace(/\.json$/, '');

  // Greedy `.+` finds the LAST `_{id}_{version}` pair, which is what we want
  // when project names themselves contain underscores.
  const match = base.match(SHOT_FILENAME_RE);
  if (match) {
    const legacy = match[2].match(LEGACY_SEGMENT_RE);
    if (!legacy && RESERVED_SHOT_IDS.has(match[2].toLowerCase())) return null;
    return {
      projectName: match[1],
      shotNumber: legacy ? legacy[1] : match[2],
      version: match[3],
      filename: filename,
    };
  }

  // Old files with a version outside the shapes above.
  const loose = base.match(LEGACY_LOOSE_RE);
  if (loose) {
    return {
      projectName: loose[1],
      shotNumber: loose[2],
      version: loose[3],
      filename: filename,
    };
  }

  return null;
}

/**
 * Generate a project filename from components. Shot id is written verbatim —
 * no zero-padding and no prefix, so `1` stays `1` and `intro` stays `intro`.
 */
export function generateProjectFilename(projectName, shotNumber, version) {
  return `${projectName}_${shotNumber}_${version}.json`;
}

/**
 * Create empty project state structure
 * This is what gets saved to the .json file
 * 
 * Field names must match defaults.json exactly (camelCase).
 * 
 * @param {Object} defaults - User defaults from defaults.json (optional)
 */
export function createEmptyProjectState(defaults = {}) {
  const imageDefaults = defaults.image || {};
  const videoDefaults = defaults.video || {};
  const preprocessDefaults = defaults.preprocess || {};
  const postprocessDefaults = defaults.postprocess || {};
  const layersDefaults = defaults.layers || {};
  const exportDefaults = defaults.export || {};
  
  return {
    // Metadata
    meta: {
      version: '1.0',
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      fukVersion: '1.0.0',
    },
    
    // Project info (derived from filename, but stored for reference)
    project: {
      name: '',
      shot: '01',
      version: '',
    },
    
    // Tab states - all generation settings.
    // Per-model format: { activeModel, modelSettings: { [modelKey]: {...} } }
    tabs: {
      image: {
        activeModel: imageDefaults.model || 'qwen_image',
        modelSettings: {},
      },
      video: {
        activeModel: videoDefaults.task || 'i2v-A14B',
        modelSettings: {},
      },
      preprocess: preprocessDefaults,
      postprocess: postprocessDefaults,
      layers: layersDefaults,
      export: exportDefaults,
    },
    
    // Imported assets (control images, reference images, etc.)
    assets: {
      controlImages: [],
      referenceImages: [],
      inputVideos: [],
    },
    
    // Last state for "restore where you left off"
    lastState: {
      activeTab: 'image',
      lastCacheFolder: null,
      lastImagePreview: null,
      lastVideoPreview: null,
      lastPreprocessPreview: null,
      lastPreprocessMeta: null,
      lastPostprocessPreview: null,
      lastPostprocessMeta: null,
      lastLayersPreview: null,
      lastLayersMeta: null,
      lastExportPath: null,
      lastUploadDir: null,    // Last directory used when browsing for source files
      lastExportDir: null,    // Last directory used when choosing export destination
    },
    
    notes: '',
    pinnedGenerations: [],
  };
}
/**
 * Migrate old flat tab state to per-model format.
 * Old: { prompt, model, steps, ... }
 * New: { activeModel, modelSettings: { [modelKey]: {...} } }
 */
function migrateTabToPerModel(loaded, emptyTab) {
  if (!loaded) return emptyTab;
  if (loaded.modelSettings) {
    // Already new format — deep merge with empty to fill any missing structure
    return deepMerge(emptyTab, loaded);
  }
  // Old flat format — wrap into per-model structure
  const modelKey = loaded.model || loaded.task || emptyTab.activeModel;
  return {
    activeModel: modelKey,
    modelSettings: { [modelKey]: loaded },
  };
}

/**
 * Merge loaded state with defaults (handles version upgrades)
 * Uses deep merge to properly handle nested configuration objects
 *
 * @param {Object} loadedState - State loaded from .json file
 * @param {Object} defaults - User defaults from defaults.json (optional)
 */
export function mergeWithDefaults(loadedState, defaults = {}) {
  const emptyState = createEmptyProjectState(defaults);

  return {
    meta: deepMerge(emptyState.meta, loadedState.meta || {}),
    project: deepMerge(emptyState.project, loadedState.project || {}),
    tabs: {
      image: migrateTabToPerModel(loadedState.tabs?.image, emptyState.tabs.image),
      video: migrateTabToPerModel(loadedState.tabs?.video, emptyState.tabs.video),
      preprocess: deepMerge(emptyState.tabs.preprocess, loadedState.tabs?.preprocess || {}),
      postprocess: deepMerge(emptyState.tabs.postprocess, loadedState.tabs?.postprocess || {}),
      layers: deepMerge(emptyState.tabs.layers, loadedState.tabs?.layers || {}),
      export: deepMerge(emptyState.tabs.export, loadedState.tabs?.export || {}),
    },
    assets: deepMerge(emptyState.assets, loadedState.assets || {}),
    lastState: deepMerge(emptyState.lastState, loadedState.lastState || {}),
    notes: loadedState.notes || '',
    pinnedGenerations: loadedState.pinnedGenerations || [],
  };
}

/**
 * Group project files by shot and version
 */
export function organizeProjectFiles(files) {
  const shots = {};
  
  files.forEach(file => {
    const parsed = parseProjectFilename(file.name);
    if (!parsed) return;
    
    const shotKey = parsed.shotNumber;
    if (!shots[shotKey]) {
      shots[shotKey] = {
        number: shotKey,
        versions: [],
      };
    }
    
    shots[shotKey].versions.push({
      version: parsed.version,
      filename: file.name,
      path: file.path,
      modifiedAt: file.modifiedAt,
    });
  });
  
  // Sort versions within each shot (newest first for dates, highest first for sequential)
  Object.values(shots).forEach(shot => {
    shot.versions.sort((a, b) => {
      // Try to sort as dates first (YYMMDD)
      if (/^\d{6}$/.test(a.version) && /^\d{6}$/.test(b.version)) {
        return b.version.localeCompare(a.version); // Descending
      }
      // Try sequential (v01, v02)
      if (a.version.startsWith('v') && b.version.startsWith('v')) {
        return parseInt(b.version.slice(1)) - parseInt(a.version.slice(1));
      }
      // Fallback to string compare
      return b.version.localeCompare(a.version);
    });
  });
  
  return shots;
}

/**
 * Generate cache folder path for a new generation
 */
export function generateCachePath(baseCacheFolder, generationType = 'img_gen') {
  const now = new Date();
  const timestamp = now.toISOString()
    .replace(/[-:]/g, '')
    .replace('T', '_')
    .slice(0, 15); // YYYYMMDD_HHMMSS
  
  return `${baseCacheFolder}/${generationType}_${timestamp}`;
}