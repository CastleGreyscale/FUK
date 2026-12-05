/**
 * FUK UI Constants
 * 
 * Static values only - user-configurable defaults come from backend /api/config/defaults
 */

// API base - in dev, Vite proxies /api to localhost:8000
export const API_URL = '/api';

// Seed mode options (enum - structure won't change)
export const SEED_MODES = {
  FIXED: 'fixed',       // Use exact seed value
  RANDOM: 'random',     // Generate new random seed each time
  INCREMENT: 'increment', // Increment seed by 1 after each generation
};

// Generate a random seed (0 to 2^32-1) using crypto RNG for proper distribution
export function generateRandomSeed() {
  const arr = new Uint32Array(1);
  crypto.getRandomValues(arr);
  return arr[0];
}

const SIZEABLE_EXTS = ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.exr'];

/**
 * URL for a cached downscale of a project image: `thumb` (384 px long edge,
 * for tiles and popups) or `preview` (1920 px). Takes a URL from
 * buildImageUrl. Only the project file endpoints understand `size`, so
 * anything else (videos, blob/data URLs, legacy mounts) comes back unchanged.
 */
export function sizedImageUrl(url, size) {
  if (!url || !/^\/api\/project\/(cache|files)\//.test(url)) return url;
  const path = url.split('?')[0].toLowerCase();
  if (!SIZEABLE_EXTS.some(ext => path.endsWith(ext))) return url;
  return `${url}${url.includes('?') ? '&' : '?'}size=${size}`;
}

/**
 * True for a filesystem-absolute path on either OS: `/home/...` or `C:\...`
 * / `C:/...`. Windows paths have no leading slash, so `startsWith('/')` alone
 * sends them to /outputs and every external image 404s.
 */
export function isAbsolutePath(path) {
  return typeof path === 'string' && (path.startsWith('/') || /^[A-Za-z]:[\\/]/.test(path));
}

/**
 * URL for an absolute path through /api/project/files. Separators become `/`
 * and the leading slash is dropped; the server rebuilds the path (drive letter
 * included) in project_endpoints.url_path_to_abs.
 */
export function externalFileUrl(path) {
  return `/api/project/files/${path.replace(/\\/g, '/').replace(/^\/+/, '')}`;
}

/**
 * Build proper image URL from backend path
 * Handles both project-cache paths and output paths
 */
export function buildImageUrl(path) {
  if (!path) return null;
  
  // New dynamic cache endpoint (project-specific)
  if (path.startsWith('api/project/cache/')) {
    return `/${path}`;
  }
  
  // External files endpoint (for imports) - new format
  if (path.startsWith('api/project/files/')) {
    return `/${path}`;
  }
  
  // Legacy external files endpoint (for backwards compatibility)
  if (path.startsWith('api/files/')) {
    // Convert to new format
    const absolutePath = path.replace('api/files/', '');
    return `/api/project/files/${absolutePath}`;
  }
  
  // Legacy static cache mount (fallback)
  if (path.startsWith('project-cache/')) {
    return `/${path}`;
  }
  
  // Absolute paths need to go through api/project/files endpoint
  if (isAbsolutePath(path)) {
    return externalFileUrl(path);
  }
  
  return `/outputs/${path}`;
}