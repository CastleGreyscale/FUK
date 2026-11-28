"""
Hugging Face access token — for gated downloads (SAM 3, Krea 2, FLUX.2, ...).

Storage
    huggingface_hub's own login()/logout(), so the token lands where every HF
    consumer already looks: transformers' from_pretrained, hub downloads, the
    `hf` CLI. huggingface_hub writes it with os.open(..., 0o600) into a 0700
    directory (HF_HOME, default ~/.cache/huggingface). FUK keeps no copy of its
    own — no config file, no project state, no browser storage.

Never sent back
    Status reports where the token comes from, the account it belongs to, its
    permission level and a masked tail (hf_…a1b2). The value itself never
    leaves this process, and nothing here logs it.

Who may change it
    Only requests from this machine, from a page served on localhost. The
    server's CORS policy admits every origin, so a loopback check alone would
    let any website open in the same browser plant or delete a token (its
    request arrives from 127.0.0.1); the Origin check closes that. In --lan
    mode other devices see whether a token is set, but cannot change it.

An HF_TOKEN environment variable outranks the saved file in huggingface_hub.
When one is set (RunPod pods get theirs from the hf_token secret) the panel
says so instead of pretending a saved token is in use.
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

# Gated repos FUK can use that aren't in models.json, as repo -> label.
EXTRA_GATED_REPOS = {
    "facebook/sam3": "SAM 3 — Cryptomatte named concepts",
}

_LOCAL_NAMES = {"localhost", "127.0.0.1", "::1"}
_WHOAMI_TTL = 300.0
_ACCESS_TTL = 600.0

_lock = threading.Lock()
_whoami_cache: Dict[str, Tuple[float, dict]] = {}
_access_cache: Dict[Tuple[str, str], Tuple[float, dict]] = {}


# ---------------------------------------------------------------------------
# Request guard
# ---------------------------------------------------------------------------

def _is_loopback(host: Optional[str]) -> bool:
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_local_request(request) -> bool:
    """True only for a request from this machine, made by a localhost page (or no page)."""
    hosts = [request.client.host if request.client else None]
    # The Vite dev server proxies with xfwd on, so a LAN browser behind it is
    # still seen as itself rather than as the proxy's 127.0.0.1.
    xff = request.headers.get("x-forwarded-for")
    if xff:
        hosts += [h.strip() for h in xff.split(",")]
    if not all(_is_loopback(h) for h in hosts):
        return False
    origin = request.headers.get("origin")
    if origin is not None:
        # "null" (sandboxed frames, file://) has no hostname and is refused.
        if urlparse(origin).hostname not in _LOCAL_NAMES:
            return False
    return True


# ---------------------------------------------------------------------------
# Token lookup
# ---------------------------------------------------------------------------

def _env_token() -> Optional[str]:
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    return t.strip() or None


def _file_token() -> Optional[str]:
    from huggingface_hub import constants
    try:
        return Path(constants.HF_TOKEN_PATH).read_text().strip() or None
    except (FileNotFoundError, OSError):
        return None


def active_token() -> Tuple[Optional[str], Optional[str]]:
    """(token, source) in huggingface_hub's own precedence: environment, then file."""
    env = _env_token()
    if env:
        return env, "environment"
    f = _file_token()
    if f:
        return f, "saved"
    return None, None


def _key(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def mask(token: Optional[str]) -> Optional[str]:
    if not token:
        return None
    if len(token) <= 10:
        return "…"
    return f"{token[:3]}…{token[-4:]}"


def _whoami(token: str, force: bool = False) -> dict:
    """Validated account info for a token, cached briefly. Never raises."""
    k = _key(token)
    now = time.time()
    with _lock:
        hit = _whoami_cache.get(k)
        if hit and not force and now - hit[0] < _WHOAMI_TTL:
            return hit[1]
    from huggingface_hub import whoami
    try:
        info = whoami(token=token)
        access = (info.get("auth") or {}).get("accessToken") or {}
        result = {
            "valid": True,
            "username": info.get("name"),
            "token_name": access.get("displayName"),
            "role": access.get("role"),     # read / write / fineGrained
        }
    except Exception as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403):
            result = {"valid": False, "error": "Hugging Face rejected this token"}
        else:
            # Offline or the hub is down: say we couldn't check, not that it's bad.
            result = {"valid": None, "error": f"could not reach Hugging Face ({type(e).__name__})"}
    with _lock:
        _whoami_cache[k] = (now, result)
    return result


def status(local: bool, force: bool = False) -> dict:
    token, source = active_token()
    saved = _file_token()
    out = {
        "configured": bool(token),
        "source": source,
        "can_edit": local,
        # A saved token that an environment variable is shadowing.
        "shadowed_by_env": bool(saved) and source == "environment",
    }
    if not local or not token:
        return out
    from huggingface_hub import constants
    out.update({
        "masked": mask(token),
        "token_path": str(constants.HF_TOKEN_PATH) if source == "saved" else None,
        **_whoami(token, force=force),
    })
    return out


# ---------------------------------------------------------------------------
# Save / clear
# ---------------------------------------------------------------------------

def save(token: str) -> None:
    """Validate against the hub and store via huggingface_hub. Raises ValueError on bad input."""
    token = (token or "").strip()
    if not token or any(c.isspace() for c in token):
        raise ValueError("Paste the token on its own, with no spaces")
    if not (8 <= len(token) <= 512):
        raise ValueError("That doesn't look like a Hugging Face token")
    if token.startswith("api_org"):
        raise ValueError("Use a personal access token, not an organisation token")

    check = _whoami(token, force=True)
    if check.get("valid") is False:
        raise ValueError(check["error"])
    if check.get("valid") is None:
        raise ValueError(f"Couldn't verify the token — {check.get('error')}. Try again when online.")

    from huggingface_hub import login, constants
    login(token=token, add_to_git_credential=False, skip_if_logged_in=False)
    # huggingface_hub already writes 0600 in a 0700 dir; re-assert in case the
    # files pre-existed with looser modes from an older version.
    for p in (constants.HF_TOKEN_PATH, constants.HF_STORED_TOKENS_PATH):
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    _forget_access()


def clear() -> None:
    """Remove the saved token (same as `hf auth logout`). An env token, if any, stays."""
    from huggingface_hub import logout
    try:
        logout()
    except OSError:
        # Raised when HF_TOKEN is still set in the environment after the files
        # are gone — the files are removed either way, which is what we asked.
        pass
    _forget_access()


def _forget_access() -> None:
    with _lock:
        _access_cache.clear()
        _whoami_cache.clear()


# ---------------------------------------------------------------------------
# Gated repo access
# ---------------------------------------------------------------------------

def _check_repo(repo_id: str, token: Optional[str]) -> dict:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    api = HfApi()
    try:
        info = api.model_info(repo_id, token=token)
    except RepositoryNotFoundError:
        return {"gated": None, "access": "not_found"}
    except Exception as e:
        return {"gated": None, "access": "unknown", "error": type(e).__name__}
    gated = getattr(info, "gated", False) or False
    if not gated:
        return {"gated": False, "access": "open"}
    if not token:
        return {"gated": gated, "access": "no_token"}
    try:
        api.auth_check(repo_id, token=token)
        return {"gated": gated, "access": "granted"}
    except GatedRepoError:
        # Not requested, still pending, or a fine-grained token without
        # "read access to public gated repos" — the hub doesn't say which.
        return {"gated": gated, "access": "no_access"}
    except Exception as e:
        return {"gated": gated, "access": "unknown", "error": type(e).__name__}


def access(repos: Dict[str, str], force: bool = False) -> List[dict]:
    """Access state for each repo, gated ones only, using the active token."""
    token, _ = active_token()
    tk = _key(token) if token else "-"
    now = time.time()

    def one(repo_id: str) -> dict:
        ck = (tk, repo_id)
        with _lock:
            hit = _access_cache.get(ck)
            if hit and not force and now - hit[0] < _ACCESS_TTL:
                return hit[1]
        r = _check_repo(repo_id, token)
        with _lock:
            _access_cache[ck] = (time.time(), r)
        return r

    ids = list(repos)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one, ids))
    out = []
    for repo_id, r in zip(ids, results):
        if r.get("gated") or r.get("access") in ("unknown",):
            out.append({
                "repo_id": repo_id,
                "label": repos[repo_id],
                "url": f"https://huggingface.co/{repo_id}",
                **r,
            })
    out.sort(key=lambda x: (x["access"] != "granted", x["label"]))
    return out


def auth_headers() -> Dict[str, str]:
    """Authorization header for raw hub API calls, when a token is available."""
    token, _ = active_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def candidate_repos(labels: Iterable[Tuple[str, str]]) -> Dict[str, str]:
    """repo -> label for the given (repo, label) pairs plus EXTRA_GATED_REPOS."""
    repos = dict(EXTRA_GATED_REPOS)
    for repo_id, label in labels:
        repos.setdefault(repo_id, label)
    return repos
