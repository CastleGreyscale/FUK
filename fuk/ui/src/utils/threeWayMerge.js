/**
 * Three-way merge of plain JSON values, for a shot file the server changed
 * while this browser had it open (the PhotoCraft panel writes prompts and
 * seeds into the shot).
 *
 * `base` is the state both sides last agreed on, `local` this browser's,
 * `remote` the file on disk. Whatever changed on only one side is kept; where
 * both changed the same leaf, the disk wins (it is the newer write).
 */

const isObject = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);

export function jsonEqual(a, b) {
  if (a === b) return true;
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length
      && a.every((v, i) => jsonEqual(v, b[i]));
  }
  if (!isObject(a) || !isObject(b)) return false;
  const ka = Object.keys(a);
  return ka.length === Object.keys(b).length && ka.every(k => k in b && jsonEqual(a[k], b[k]));
}

export function threeWayMerge(base, local, remote) {
  if (jsonEqual(remote, base)) return local;
  if (jsonEqual(local, base)) return remote;
  if (!isObject(local) || !isObject(remote)) return remote;
  const b = isObject(base) ? base : {};
  const out = {};
  for (const k of new Set([...Object.keys(local), ...Object.keys(remote)])) {
    const inL = k in local;
    const inR = k in remote;
    if (inL && inR) out[k] = threeWayMerge(b[k], local[k], remote[k]);
    else if (inR) { if (!(k in b) || !jsonEqual(remote[k], b[k])) out[k] = remote[k]; }  // local deleted it: keep unless remote changed it
    else if (!(k in b) || !jsonEqual(local[k], b[k])) out[k] = local[k];                  // remote deleted it: same rule
  }
  return out;
}
