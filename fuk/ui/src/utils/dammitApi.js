/**
 * FUK → DAMMIT handoff (server routes in fuk/ui/dammit_link.py).
 */

/** The DAMMIT URL that opens this history clip in DAMMIT's Match tab. */
export async function sendToDammit(path) {
  const r = await fetch('/api/dammit/send', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path }),
  });
  let data = {};
  try { data = await r.json(); } catch { /* empty body */ }
  if (!r.ok) throw new Error(data.detail || `Send to DAMMIT: HTTP ${r.status}`);
  return data.url;
}
