"""
Model Manager endpoints — /api/models/manage/*

Backs the Utilities → Models panel, which replaces download_models.sh as the
primary way to acquire and enable models. The script stays for headless runs.

Two kinds of thing appear in the panel and they behave differently on purpose:

  Tools    Ollama, SeedVR2, LTX SDR→HDR, TRELLIS, TRELLIS.2, VGGT, SAM2, Depth-Anything-3.
           Status, green or red, exactly as they already report elsewhere in
           the app. They are installed by `fuk setup`, not from here, so the panel
           surfaces their existing availability checks and the hint each one
           already carries rather than inventing new ones. The exception is a
           tool whose weights nothing else fetches (LTX SDR→HDR), or that a
           pod should be able to prefetch (SeedVR2): those are listed in
           _TOOL_DOWNLOADS and get a download button for whatever is missing.

  Models   Registry entries from models.json. Each gets a download button and
           an active checkbox. Unchecking one unregisters it: it disappears
           from the generation dropdowns but stays listed here, so turning it
           back on is one click and does not need a re-download.

           A model may also carry add-on LoRAs — LTX-2's camera moves and
           in-context controls, which are its function variants rather than
           optional extras. Those are declared in defaults_loras.json, download
           individually, and never count toward whether the model is complete.

  Storage A read-speed check over the weights, and a rewrite pass for whatever
          has gone slow. Flash loses charge; files written once and never
          touched read slower every month. The work is in
          fuk/utils/nand_refresh.py, which also runs headless.

  HF token A Hugging Face access token for gated repos (SAM 3, Krea 2,
          FLUX.2...). Stored by huggingface_hub itself, owner-only, never
          returned to the browser, changeable only from this machine — see
          hf_token.py.

Downloads prefer HuggingFace. DiffSynth defaults to ModelScope, but HF is
usually faster and steadier, and the per-component fallback in
fuk/utils/download_models.py means the ModelScope-only repos (the DiffSynth
converted Wan safetensors, LTX-2-Repackage, the PAI mirrors) still resolve.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from fuk.paths import models_root
from typing import Any, Callable, Dict, List, Optional

from fastapi import HTTPException, Request
from pydantic import BaseModel

import hf_token
import model_downloads


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class SetEnabledRequest(BaseModel):
    enabled: bool


class DownloadRequest(BaseModel):
    # Omitted means "everything this model needs". Named components let the UI
    # retry only the pieces that failed rather than re-walking a 60GB model.
    patterns: Optional[List[str]] = None


class LoraDownloadRequest(BaseModel):
    # Relative paths, as listed in the model's `addons`. Omitted means "every
    # one that is not already on disk" — the panel sends an explicit list so a
    # user can take one camera move without the other eleven.
    paths: Optional[List[str]] = None


class MaintenanceRequest(BaseModel):
    # "scan" measures and changes nothing; "refresh" rewrites what it finds slow.
    mode: str = "scan"
    threshold_mbps: Optional[float] = None
    min_size_mb: Optional[int] = None
    # Rewrite everything regardless of measured speed. For the case where the
    # threshold is wrong rather than the drive.
    rewrite_all: bool = False


class HfTokenRequest(BaseModel):
    token: str


class DeleteRequest(BaseModel):
    # Deletion is two-step on purpose. Without confirm the endpoint returns the
    # plan — what would go, what is shared and therefore kept, how much is
    # reclaimed — and touches nothing. The UI shows that, then re-posts with
    # confirm=true. Nothing here is recoverable except by re-downloading.
    confirm: bool = False


# ---------------------------------------------------------------------------
# Download jobs
#
# Downloads run on a thread rather than in the request: these are tens of GB
# and the panel has to stay responsive. State is in-process and deliberately
# not persisted — a job that dies with the server is a job the user restarts,
# and every download is resumable because already-present files are skipped.
# ---------------------------------------------------------------------------

_jobs: Dict[str, dict] = {}
_job_targets: Dict[str, set] = {}
_jobs_lock = threading.Lock()


def _new_job(model_key: str, targets: List[tuple]) -> tuple:
    """(job id, joined). joined means a running job already covers these targets.

    The pod prefetch, a pod job and a click in the panel can all ask for the
    same model; they follow one download instead of starting three.
    """
    job_id = uuid.uuid4().hex[:12]
    wanted = set(targets)
    with _jobs_lock:
        for job in _jobs.values():
            if (job["model"] == model_key and job["status"] == "running"
                    and wanted <= _job_targets.get(job["id"], set())):
                return job["id"], True
        _job_targets[job_id] = wanted
        _jobs[job_id] = {
            "id": job_id,
            "model": model_key,
            "status": "running",
            "started_at": time.time(),
            "total": len(targets),
            "completed": 0,
            "current": None,
            "failed": [],
            "error": None,
        }
    return job_id, False


def _update_job(job_id: str, **fields):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job:
            job.update(fields)


def _run_download_job(job_id: str, job_key: str, targets: List[tuple],
                      models_root: Path, log) -> None:
    """Fetch (label, model_id, pattern) targets in order, recording progress.

    Shared by registry models and the tools that carry their own weights, so
    both report through the same job shape the panel already polls.
    """
    # HuggingFace first — faster and steadier — with a per-component fallback
    # to ModelScope inside the worker for the repos HF does not carry.
    _run_fetches(job_id, job_key, [
        {"label": label, "model_id": model_id, "pattern": pattern, "file": pattern,
         "request": {"op": "component", "label": label,
                     "model_id": model_id, "pattern": pattern}}
        for label, model_id, pattern in targets], models_root, log)


def _run_fetches(job_id: str, job_key: str, steps: List[dict], models_root: Path, log) -> None:
    """Run one job's downloads: check they fit, then fetch them one by one.

    Each step carries label / model_id / pattern (how a failure is listed),
    file (its path or glob inside the repo) and the request for the worker
    process. See model_downloads for the safeguards.
    """
    _update_job(job_id, current="checking sizes and free space")
    done, failed, error = 0, [], None
    try:
        roots = [models_root / m for m in {s["model_id"] for s in steps if s["model_id"]}]
        freed = sum(model_downloads.sweep_leftovers(r) for r in roots)
        if freed:
            log.info("ModelManager",
                     f"{job_key}: deleted {freed / 1e9:.1f} GB of unfinished downloads")
        files: Dict[Path, int] = {}
        for s in steps:
            if s["model_id"]:
                for path, size in (_pattern_matches(s["model_id"], s["file"]) or {}).items():
                    files[models_root / s["model_id"] / path] = size
        model_downloads.check_space(job_id, job_key, files, roots)

        with model_downloads.Downloader(models_root) as downloader:
            for s in steps:
                repo = s["model_id"] or ""
                current = f"{s['label']}: {repo or s['file']} → {s['file']}"
                waiting = f"{s['label']}: waiting for another download from {repo}"
                with model_downloads.repo_lock(
                        repo, lambda text=waiting: _update_job(job_id, current=text)):
                    _update_job(job_id, current=current)
                    result = downloader.fetch(s["request"], models_root / repo)
                if result.get("error"):
                    log.warning("ModelManager", f"{job_key} {s['label']}: {result['error']}")
                # An empty path covers a source that resolved without producing
                # files, and that is not a success.
                if result.get("path"):
                    done += 1
                else:
                    failed.append({k: s[k] for k in ("label", "model_id", "pattern")})
                _update_job(job_id, completed=done, failed=failed)
    except model_downloads.DiskFull as e:
        error = str(e)
    except Exception as e:  # noqa: BLE001 — a job must never be left "running"
        error = f"{type(e).__name__}: {e}"
    finally:
        model_downloads.release_space(job_id)

    if error:
        _update_job(job_id, status="failed", error=error, current=None, finished_at=time.time())
        log.warning("ModelManager", f"{job_key} download failed: {error}")
        return
    _update_job(
        job_id,
        status="completed" if not failed else "partial",
        current=None,
        finished_at=time.time(),
    )
    log.info("ModelManager",
             f"{job_key} download finished: {done}/{len(steps)}"
             + (f", {len(failed)} failed" if failed else ""))


def _nand_refresh():
    """The storage maintenance utility from fuk/utils.

    Imported by adding fuk/utils to sys.path, the same way the download worker
    reaches download_models. Always under this one bare name: the module holds
    its running sweep in module-level state, and a second module object would
    mean the status endpoint polling a job that the start endpoint never created.
    """
    utils_dir = str(Path(__file__).resolve().parent.parent / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)
    import nand_refresh
    return nand_refresh


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------

# Pipelines whose entries are DiffSynth models with downloadable components.
# threed entries are listed too, but their weights arrive through
# install_trellis_env.sh / install_trellis2_env.sh or on first use, so they
# carry no components.
_CATEGORY_BY_PIPELINE = {
    "qwen": "image",
    "flux2": "image",
    "krea2": "image",
    "wan": "video",
    "ltx2": "video",
    "minimax_h3": "video",
    "qwen_video_edit": "video",
    "threed": "threed",
}


def _iter_models(models_config: dict):
    """Yield (key, entry) for real model entries, skipping comment keys."""
    for key, entry in models_config.items():
        if key.startswith("_") or not isinstance(entry, dict):
            continue
        if "pipeline" not in entry:
            continue
        yield key, entry


def _entry_targets(entry: dict) -> List[tuple]:
    """Every (label, model_id, pattern) a model needs on disk.

    Mirrors download_all_models in fuk/utils/download_models.py — components
    plus the tokenizer/processor/lora/stage2_lora sections — so the panel and
    the CLI downloader agree on what "complete" means.
    """
    base = entry["model_id"]
    targets = [
        (f"Component {i}", c.get("model_id", base), c["pattern"])
        for i, c in enumerate(entry.get("components", []), 1)
    ]
    for section, label in (("tokenizer", "Tokenizer"),
                           ("processor", "Processor"),
                           ("lora", "LoRA"),
                           ("stage2_lora", "Stage-2 LoRA")):
        if section in entry:
            spec = entry[section]
            targets.append((label, spec.get("model_id", base), spec["pattern"]))
    return targets


def _expand_pattern(pattern: str) -> str:
    """Match DiffSynth's ModelConfig.parse_original_file_pattern."""
    if pattern in (None, "", "./"):
        return "*"
    if pattern.endswith("/"):
        return pattern + "*"
    return pattern


def _target_status(models_root: Path, model_id: str, pattern: str) -> dict:
    """Whether one download target is present, and how big it is on disk."""
    root = models_root / model_id
    matches = glob.glob(_expand_pattern(pattern), root_dir=str(root)) if root.exists() else []
    size = 0
    files = []
    for m in matches:
        p = root / m
        if p.is_file():
            size += p.stat().st_size
            files.append(p)
        elif p.is_dir():
            size += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    # Any match used to count as present, so a download cut short (a missing
    # shard, a truncated file) read as complete and failed at load with
    # DiffSynth's "Cannot detect the model type … Model hash".
    from cuss.weights import weight_problems
    problems = weight_problems(files)
    return {"present": bool(matches) and not problems, "files": len(matches),
            "size_bytes": size, "problems": problems}


def _on_disk_bytes(models_root: Path, entry: dict) -> int:
    """Bytes this model occupies locally, counting each file once.

    Deduplicated for the same reason as the remote estimate: a model's patterns
    overlap, so summing per pattern reports more than the disk actually holds.
    """
    seen: Dict[Path, int] = {}
    for _, model_id, pattern in _entry_targets(entry):
        root = models_root / model_id
        if not root.exists():
            continue
        for m in glob.glob(_expand_pattern(pattern), root_dir=str(root)):
            p = root / m
            if p.is_file():
                seen[p] = p.stat().st_size
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file():
                        seen[f] = f.stat().st_size
    return sum(seen.values())


# ---------------------------------------------------------------------------
# Add-on LoRAs
#
# LTX-2 ships its function variants as LoRAs on one shared 35GB base rather than
# as separate checkpoints, so "download LTX-2" and "download the dolly-in move"
# are two different questions and the panel has to ask both. These are declared
# in defaults_loras.json, not models.json, because FUK's LoRA registry resolves
# them by path under defined_loras_path; an entry belongs to a model when its
# path is prefixed with the model key and its "model" list names that key —
# the same rule fuk/utils/download_models.py uses for headless runs.
# ---------------------------------------------------------------------------

def _load_loras_config(config_dir: Path) -> dict:
    """defaults_loras.json, or an empty config when it is missing or broken."""
    path = Path(config_dir) / "defaults_loras.json"
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _defined_loras_root(loras_config: dict) -> Optional[Path]:
    base = loras_config.get("defined_loras_path")
    return Path(base).expanduser() if base else None


def _addon_loras(loras_config: dict, model_key: str) -> List[dict]:
    """Panel rows for the LoRAs that download alongside one model."""
    base = _defined_loras_root(loras_config)
    prefix = f"{model_key}/"
    rows = []
    for entry in loras_config.get("loras", []):
        rel = str(entry.get("path", ""))
        if model_key not in (entry.get("model") or []) or not rel.startswith(prefix):
            continue
        dest = (base / rel) if base else None
        # stat() follows the symlink these are normally installed as, so this
        # is the real weight size rather than the link's few bytes.
        present = bool(dest and dest.exists())
        # Repos come from the entry. download_models.py can also derive one from
        # the filename, but importing it here would pull diffsynth into a plain
        # listing request, so an entry without "repo" simply has no size or link
        # to show — the download still tries, and derives it in the worker.
        repo = entry.get("repo")
        rows.append({
            "name": entry.get("name") or Path(rel).stem,
            "path": rel,
            "filename": Path(rel).name,
            "repo": repo,
            "huggingface_url": f"https://huggingface.co/{repo}" if repo else None,
            "trigger_word": entry.get("trigger_word") or "",
            "present": present,
            "size_bytes": dest.stat().st_size if present else 0,
            "install_path": str(dest) if dest else None,
        })
    return rows


def _model_status(models_root: Path, key: str, entry: dict,
                  addons: Optional[List[dict]] = None) -> dict:
    """Full panel row for one registry entry."""
    targets = _entry_targets(entry)
    parts, present_count = [], 0
    total_bytes = _on_disk_bytes(models_root, entry)
    for label, model_id, pattern in targets:
        st = _target_status(models_root, model_id, pattern)
        present_count += bool(st["present"])
        parts.append({
            "label": label,
            "model_id": model_id,
            "pattern": pattern,
            "present": st["present"],
            "problems": st["problems"],
            "size_bytes": st["size_bytes"],
            "install_path": str(models_root / model_id),
        })

    repos = sorted({model_id for _, model_id, _ in targets})
    pipeline = entry.get("pipeline", "")

    return {
        "key": key,
        "name": entry.get("name", key),
        "description": entry.get("description", ""),
        "pipeline": pipeline,
        "category": entry.get("category") or _CATEGORY_BY_PIPELINE.get(pipeline, "other"),
        "aliases": entry.get("aliases", []),
        # Absent means enabled: every model predating this panel stays visible.
        "enabled": entry.get("enabled", True),
        "downloaded": bool(targets) and present_count == len(targets),
        "partial": 0 < present_count < len(targets),
        "components_present": present_count,
        "components_total": len(targets),
        "size_on_disk_bytes": total_bytes,
        # Declared in the registry where known; the panel shows on-disk size
        # once something is present, so this only has to cover the "not yet
        # downloaded, how big is this?" case.
        "size_gb_estimate": entry.get("size_gb"),
        "components": parts,
        "repos": [
            {
                "model_id": mid,
                "huggingface_url": f"https://huggingface.co/{mid}",
                "modelscope_url": f"https://modelscope.cn/models/{mid}",
                "install_path": str(models_root / mid),
            }
            for mid in repos
        ],
        # threed entries have no components — their weights come from
        # the install_trellis*_env.sh scripts or on first use.
        "downloadable": bool(targets),
        "notes": entry.get("notes"),
        # Optional per-function LoRAs. Deliberately not folded into
        # components_present/downloaded: a model with none of them installed is
        # still complete and generates fine.
        "addons": addons or [],
    }


# ---------------------------------------------------------------------------
# Remote size estimates
#
# The panel can only show on-disk size for what is already downloaded, which is
# exactly backwards from what you need when deciding whether to download. These
# ask the hub how big a model would be. Cached in-process because a cold lookup
# is a network round trip per repo and the answer does not change.
# ---------------------------------------------------------------------------

_repo_cache: Dict[str, Optional[List[dict]]] = {}
_repo_cache_lock = threading.Lock()


def _fetch_repo_files(model_id: str) -> Optional[List[dict]]:
    """List a repo's files as [{path, size}], HuggingFace first then ModelScope.

    Returns None when neither host can be reached or the repo is gated — the
    caller reports "unknown" rather than guessing, because a wrong number here
    would be worse than no number.
    """
    with _repo_cache_lock:
        if model_id in _repo_cache:
            return _repo_cache[model_id]

    import urllib.request

    def _get(url, timeout=12, extra_headers=None):
        req = urllib.request.Request(
            url, headers={"User-Agent": "FUK-ModelManager", **(extra_headers or {})})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    files = None
    try:
        # With a token, gated repos the account can access list like any other.
        # Only ever sent to huggingface.co — never to the ModelScope fallback.
        d = _get(f"https://huggingface.co/api/models/{model_id}?blobs=true",
                 extra_headers=hf_token.auth_headers())
        files = [{"path": s["rfilename"], "size": s.get("size") or 0}
                 for s in d.get("siblings", [])]
    except Exception:
        try:
            d = _get("https://www.modelscope.cn/api/v1/models/"
                     f"{model_id}/repo/files?Revision=master")
            files = [{"path": f["Path"], "size": f.get("Size") or 0}
                     for f in d.get("Data", {}).get("Files", [])
                     if f.get("Type") != "tree"]
        except Exception:
            files = None

    with _repo_cache_lock:
        _repo_cache[model_id] = files
    return files


def _pattern_matches(model_id: str, pattern: str) -> Optional[Dict[str, int]]:
    """{path: size} for the files one pattern matches, or None if unknown."""
    files = _fetch_repo_files(model_id)
    if files is None:
        return None
    import fnmatch
    expanded = _expand_pattern(pattern)
    return {f["path"]: f["size"] for f in files
            if fnmatch.fnmatch(f["path"], expanded)}


def _estimate_model_size(entry: dict) -> dict:
    """Remote download size for a model, and how much is already local.

    Sizes are accumulated per unique (repo, file) rather than summed per
    pattern, because a model's patterns routinely overlap: a tokenizer entry
    with an empty pattern expands to "*" and re-matches the very safetensors
    the component pattern already counted. Summing naively inflated Krea-2 by
    the whole 8.3GB text encoder and LTX-2 by the 22.7GB Gemma encoder.

    `remaining_bytes` is the honest number for a download button: the total
    minus whatever is already on disk, which for anything sharing the Qwen VAE
    or a Wan text encoder is a meaningfully smaller figure.
    """
    seen: Dict[tuple, int] = {}
    unknown = []
    for label, model_id, pattern in _entry_targets(entry):
        matches = _pattern_matches(model_id, pattern)
        if matches is None:
            unknown.append(f"{model_id} → {pattern}")
            continue
        for path, size in matches.items():
            seen[(model_id, path)] = size
    return {
        "total_bytes": sum(seen.values()),
        "file_count": len(seen),
        "unknown_targets": unknown,
        "complete": not unknown,
    }


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------

def _shared_targets(models_config: dict, model_key: str) -> Dict[tuple, List[str]]:
    """Map every (model_id, pattern) this model uses to the OTHER models using it.

    Sharing is not an edge case here: the Qwen-Image VAE backs eight models and
    the Wan T5 encoder five, so deleting a model's files naively would quietly
    break most of the registry.
    """
    entry = models_config[model_key]
    mine = {(mid, pat) for _, mid, pat in _entry_targets(entry)}
    others: Dict[tuple, List[str]] = {t: [] for t in mine}
    for key, other in _iter_models(models_config):
        if key == model_key:
            continue
        for _, mid, pat in _entry_targets(other):
            if (mid, pat) in others:
                others[(mid, pat)].append(key)
    return others


def _delete_plan(models_root: Path, models_config: dict, model_key: str) -> dict:
    """What deleting this model would remove, and what it would leave alone."""
    entry = models_config[model_key]
    shared = _shared_targets(models_config, model_key)

    removable, kept, files = [], [], []
    reclaim = 0
    for label, model_id, pattern in _entry_targets(entry):
        st = _target_status(models_root, model_id, pattern)
        sharers = shared.get((model_id, pattern), [])
        row = {
            "label": label, "model_id": model_id, "pattern": pattern,
            "present": st["present"], "size_bytes": st["size_bytes"],
        }
        if sharers:
            kept.append({**row, "shared_with": sharers})
            continue
        if not st["present"]:
            continue
        removable.append(row)
        reclaim += st["size_bytes"]
        root = models_root / model_id
        for m in glob.glob(_expand_pattern(pattern), root_dir=str(root)):
            files.append(str(root / m))

    return {
        "key": model_key,
        "removable": removable,
        "kept_shared": kept,
        "files": files,
        "reclaim_bytes": reclaim,
    }


# ---------------------------------------------------------------------------
# Tool status
# ---------------------------------------------------------------------------

def _vendor_dir(name: str) -> Path:
    return Path(__file__).resolve().parent.parent / "vendor" / name


def _ltx_hdr_targets() -> List[tuple]:
    from core import ltx_hdr_backend
    return [(f"LTX HDR {w['key']}", w["model_id"], w["pattern"])
            for w in ltx_hdr_backend.missing_weights()]


def _lotus_normals_targets() -> List[tuple]:
    from core.preprocessors import lotus_normals
    return [(m["label"], m["model_id"], m["pattern"]) for m in lotus_normals.missing_weights()]


def _seedvr2_targets() -> List[tuple]:
    """Missing default SeedVR2 files as (label, "seedvr2", filename).

    Only for listing and job progress: _run_seedvr2_job fetches them through
    the engine's own SHA-checked downloader, not download_model_component.
    """
    from core import seedvr2_backend
    return [(f["label"], "seedvr2", f["filename"])
            for f in seedvr2_backend.download_files() if not f["present"]]


_SEEDVR2_DOWNLOAD_SCRIPT = (
    "import json, sys\n"
    "from core import seedvr2_backend\n"
    "print('RESULT ' + json.dumps(seedvr2_backend.download_weights([sys.argv[1]])), flush=True)\n"
)


def _run_seedvr2_job(job_id: str, job_key: str, targets: List[tuple],
                     models_root: Path, log) -> None:
    """SeedVR2's download job: one engine download per missing file."""
    from core import seedvr2_backend
    by_file = {f["filename"]: f["key"] for f in seedvr2_backend.download_files()}
    done, failed = 0, []
    folder = seedvr2_backend.weights_dir()
    files = {folder / f["filename"]: size for f in seedvr2_backend.download_files()
             for size in (_pattern_matches(f["repo"], f["filename"]) or {}).values()}
    try:
        model_downloads.check_space(job_id, job_key, files, [])
    except model_downloads.DiskFull as e:
        _update_job(job_id, status="failed", error=str(e), finished_at=time.time())
        log.warning("ModelManager", f"{job_key} download failed: {e}")
        return
    for label, model_id, filename in targets:
        _update_job(job_id, current=f"{label}: {filename}")
        # Every engine download also fetches the VAE, so a VAE-only gap goes
        # through the default variant (already on disk: a cached hash check).
        variant = by_file.get(filename)
        if variant in (None, "vae"):
            variant = seedvr2_backend.DEFAULT_VARIANT
        # In a child process: the engine's downloader imports its package as
        # a top-level `src`, which loads its model classes and touches CUDA —
        # none of which belongs in the server process.
        try:
            r = subprocess.run(
                [sys.executable, "-c", _SEEDVR2_DOWNLOAD_SCRIPT, variant],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True, text=True, timeout=6 * 3600)
            result = next((json.loads(line[7:]) for line in r.stdout.splitlines()
                           if line.startswith("RESULT ")), None)
            ok = bool(result) and variant in result["fetched"]
            if not ok:
                log.warning("ModelManager", f"{job_key} {label} failed: "
                            + (r.stderr or r.stdout).strip()[-400:])
        except Exception as e:
            ok = False
            log.warning("ModelManager", f"{job_key} {label} raised: {e}")
        if ok:
            done += 1
        else:
            failed.append({"label": label, "model_id": model_id, "pattern": filename})
        _update_job(job_id, completed=done, failed=failed)
    model_downloads.release_space(job_id)
    _update_job(job_id, status="completed" if not failed else "partial",
                current=None, finished_at=time.time())
    log.info("ModelManager", f"{job_key} download finished: {done}/{len(targets)}"
             + (f", {len(failed)} failed" if failed else ""))


SAM3_REPO = "facebook/sam3"


def _sam3_cached() -> Optional[str]:
    """Path of SAM 3's config in the HF cache (or the local override), else None."""
    local = models_root() / "sam3"
    if (local / "config.json").exists():
        return str(local)
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(SAM3_REPO, "config.json")
        return hit if isinstance(hit, str) else None
    except Exception:
        return None


def _sam3_targets() -> List[tuple]:
    return [] if _sam3_cached() else [("SAM 3", SAM3_REPO, "*")]


def _run_sam3_job(job_id: str, job_key: str, targets: List[tuple],
                  models_root: Path, log) -> None:
    """Fetch SAM 3 into the HF cache, where transformers' from_pretrained looks.

    Gated: needs an accepted licence on the model page plus a token (the HF
    token card). The original .pt checkpoint is skipped — transformers loads
    the safetensors build.
    """
    _update_job(job_id, current=f"SAM 3: {SAM3_REPO}")
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError
        try:
            snapshot_download(SAM3_REPO, ignore_patterns=["*.pt", "*.pth"])
            _update_job(job_id, completed=1, status="completed",
                        current=None, finished_at=time.time())
            log.info("ModelManager", f"{job_key} download finished")
            return
        except GatedRepoError:
            err = ("access not granted — accept the SAM License on the model page, "
                   "and add a Hugging Face token above")
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    _update_job(job_id, status="failed", error=err, current=None,
                failed=[{"label": "SAM 3", "model_id": SAM3_REPO, "pattern": "*"}],
                finished_at=time.time())
    log.warning("ModelManager", f"{job_key} failed: {err}")


# Tools that need weights nothing else fetches. Most tools install through
# setup.sh or pull weights on first use; these need ~40GB up front, which is too
# much to start silently from a Postprocess click, so the panel offers it
# explicitly. Each lister returns the (label, model_id, pattern) targets still
# missing, in the shape _run_download_job takes. SeedVR2 would fetch on first
# use, but listing it here lets a pod prefetch it (tool:seedvr2).
_TOOL_DOWNLOADS: Dict[str, Callable[[], List[tuple]]] = {
    "ltx_hdr": _ltx_hdr_targets,
    "lotus_normals": _lotus_normals_targets,
    "seedvr2": _seedvr2_targets,
    "sam3": _sam3_targets,
}

# Tools whose files don't follow the models_root/<model_id>/<pattern> layout
# get their own job runner (same signature as _run_download_job).
_TOOL_RUNNERS: Dict[str, Callable[..., None]] = {
    "seedvr2": _run_seedvr2_job,
    "sam3": _run_sam3_job,
}


def _tool_size_units(key: str, models_root: Path) -> Optional[List[tuple]]:
    """Every file a tool download covers, as (local_root, repo, pattern) — for sizing."""
    if key == "ltx_hdr":
        from core import ltx_hdr_backend
        return [(models_root / m, m, p) for m, p in ltx_hdr_backend.WEIGHTS.values()]
    if key == "lotus_normals":
        from core.preprocessors import lotus_normals
        return [(models_root / lotus_normals.REPO, lotus_normals.REPO, p)
                for _label, p in lotus_normals.COMPONENTS]
    if key == "seedvr2":
        from core import seedvr2_backend
        d = seedvr2_backend.weights_dir()
        return [(d, f["repo"], f["filename"]) for f in seedvr2_backend.download_files()]
    return None


def _unit_files(local_root: Optional[Path], repo: Optional[str],
                pattern: str) -> Optional[Dict[tuple, int]]:
    """{(repo, path): bytes} for one download target, or None if unknown.

    The hub listing first, so a half-downloaded model still counts in full;
    local files when the hub can't say (gated, ModelScope-only, offline).
    Keyed by repo path so a file two items share is counted once.
    """
    if repo:
        remote = _pattern_matches(repo, pattern)
        if remote:
            return {(repo, p): size for p, size in remote.items()}
    if local_root is None or not local_root.exists():
        return None
    files: Dict[tuple, int] = {}
    for m in glob.glob(_expand_pattern(pattern), root_dir=str(local_root)):
        p = local_root / m
        if p.is_file():
            files[(repo or str(local_root), m)] = p.stat().st_size
        elif p.is_dir():
            for f in p.rglob("*"):
                if f.is_file():
                    files[(repo or str(local_root), str(f.relative_to(local_root)))] = f.stat().st_size
    return files or None


# Vendor trees ship inside release installs; only a git checkout can be
# missing one, and there `fuk vendor sync` (or ./setup.sh) restores it.
_REVENDOR_HINT = "Reinstall FUK, or in a git checkout run `fuk vendor sync`"


def _tool_status(generation_backend, log) -> List[dict]:
    """Aggregate the availability checks the app already performs.

    Each tool reports through its own existing check so the panel cannot drift
    from what the feature itself believes. Failures are caught per tool: one
    unreachable service should grey out its own row, not blank the panel.
    """
    tools: List[dict] = []

    def add(key, name, description, checker, hint=None, docs_url=None):
        try:
            state = checker()
        except Exception as e:
            state = {"available": False, "missing": [f"{type(e).__name__}: {e}"]}
        # Missing weights the panel can fetch itself; None for install-only tools.
        downloads = None
        if key in _TOOL_DOWNLOADS:
            try:
                downloads = [{"label": l, "model_id": m, "pattern": p}
                             for l, m, p in _TOOL_DOWNLOADS[key]()]
            except Exception as e:
                log.warning("ModelManager", f"{key} download targets failed: {e}")
        tools.append({
            "key": key,
            "name": name,
            "description": description,
            "available": bool(state.get("available")),
            "missing": state.get("missing") or [],
            "hint": state.get("hint") or hint,
            "detail": state.get("detail"),
            "docs_url": docs_url,
            "downloads": downloads,
        })

    # Ollama — powers Describe & Tag and the prompt LLM features.
    def _ollama():
        from llm_endpoints import _ollama_health
        h = _ollama_health()
        if not h.get("available"):
            return {"available": False,
                    "missing": ["Ollama server not reachable"],
                    "hint": "Start it with `ollama serve`"}
        if not h.get("model_present"):
            return {"available": False,
                    "missing": [f"model '{h.get('model')}' not pulled"],
                    "hint": f"ollama pull {h.get('model')}",
                    "detail": f"server up, {len(h.get('models', []))} other models present"}
        return {"available": True, "detail": f"model {h.get('model')} ready"}

    add("ollama", "Ollama — Describe & Tag",
        "Vision-language model that writes cinematographer-style descriptions and prompt tags.",
        _ollama, docs_url="https://ollama.com")

    # SeedVR2 — temporal video restoration in Postprocess.
    def _seedvr2():
        from core import seedvr2_backend
        st = seedvr2_backend.availability()
        n = len(st.get("downloaded") or [])
        return {**st, "detail": f"{n} weight variant(s) present" if n else
                                "engine ready, weights download on first use"}

    add("seedvr2", "SeedVR2 — video restoration",
        "Upscales a sequence as a sequence, so it does not flicker like per-frame models.",
        _seedvr2, docs_url="https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler")

    # LTX-2.5 SDR -> HDR — Postprocess. Upstream ltx-pipelines, not DiffSynth.
    def _ltx_hdr():
        from core import ltx_hdr_backend
        st = ltx_hdr_backend.availability()
        return {**st, "detail": "EXR (ACEScg) + HLG master" if st["available"] else None}

    add("ltx_hdr", "LTX-2.5 — SDR → HDR",
        "IC-LoRA that rebuilds the range an SDR clip clipped away; writes EXR plus an HLG master.",
        _ltx_hdr, docs_url="https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR")

    # 3D reconstruction.
    def _trellis():
        from core.threed import trellis_backend
        return trellis_backend.availability()

    add("trellis", "TRELLIS — single-image 3D",
        "Structured 3D latents; one image to a mesh in seconds. Runs in its own environment.",
        _trellis,
        docs_url="https://github.com/microsoft/TRELLIS")

    def _trellis2():
        from core.threed import trellis_backend
        return trellis_backend.availability("trellis2")

    add("trellis2", "TRELLIS.2 — single-image 3D, PBR",
        "One image to a mesh with base colour, metallic and roughness maps. Needs 24 GB "
        "and its own environment; its DINOv3 encoder is gated on Hugging Face.",
        _trellis2,
        docs_url="https://github.com/microsoft/TRELLIS.2")

    def _vggt():
        from core.threed import vggt_backend
        ok = vggt_backend.vendor_available()
        return {"available": ok,
                "missing": [] if ok else ["VGGT source (fuk/vendor/VGGT)"],
                "hint": None if ok else _REVENDOR_HINT}

    add("vggt", "VGGT — multi-view 3D",
        "Multi-view reconstruction. Weights download from HuggingFace on first use.",
        _vggt, docs_url="https://github.com/facebookresearch/vggt")

    # Preprocessor vendor trees. These are plain source checkouts, so presence
    # of the directory is the whole check.
    def _vendor_check(dirname, extra: Optional[Callable[[Path], tuple]] = None):
        def check():
            d = _vendor_dir(dirname)
            if not d.exists():
                return {"available": False, "missing": [f"fuk/vendor/{dirname}"],
                        "hint": _REVENDOR_HINT, "detail": None}
            # The tree is there; anything else missing (weights) brings its own
            # hint — the reinstall advice would be wrong for it.
            missing, hint = extra(d) if extra else ([], None)
            return {"available": not missing, "missing": missing, "hint": hint,
                    "detail": str(d)}
        return check

    def _sam2_checkpoint(_d: Path):
        # The preprocessor's own search (vendor checkpoints/, <models_root>/sam,
        # <models_root>/sam2 — where `fuk setup` puts it), so the card can't
        # disagree with what masking will actually find.
        from core.preprocessors.crypto import SAMModel, find_sam_checkpoint
        found, _cfg = find_sam_checkpoint(SAMModel.LARGE)
        if found:
            return [], None
        return ([f"SAM2 checkpoint (sam2.1_hiera_large.pt in {models_root() / 'sam2'})"],
                "Run `fuk setup --tools` (about 900 MB). The models folder must be writable.")

    add("sam2", "SAM2 — segmentation",
        "Segment Anything 2, behind the mask and cryptomatte preprocessors.",
        _vendor_check("segment-anything-2", _sam2_checkpoint),
        docs_url="https://github.com/facebookresearch/segment-anything-2")

    def _sam3():
        hit = _sam3_cached()
        if hit:
            return {"available": True, "detail": "weights cached"}
        token, _src = hf_token.active_token()
        return {"available": False,
                "missing": ["SAM 3 weights"],
                "hint": None if token else "add a Hugging Face token below first"}

    add("sam3", "SAM 3 — named-concept cryptomattes",
        "Text-prompted segmentation (\"person, car\") for Cryptomatte concepts mode. "
        "Gated: accept the SAM License on the model page, then download.",
        _sam3, docs_url=f"https://huggingface.co/{SAM3_REPO}")

    add("depth_anything_3", "Depth Anything 3 — depth",
        "Depth maps for control passes and the depth AOV.",
        _vendor_check("Depth-Anything-3"),
        docs_url="https://github.com/ByteDance-Seed/Depth-Anything-3")

    def _lotus_normals():
        from core.preprocessors import lotus_normals
        return lotus_normals.availability()

    add("lotus_normals", "Lotus-D — normals",
        "The normals AOV, predicted from the image in one pass. Apache-2.0 weights "
        "on Stable Diffusion 2 (Open RAIL++-M). Downloads on first use if not fetched here.",
        _lotus_normals, docs_url="https://huggingface.co/jingheya/lotus-normal-d-v1-1")

    return tools


# ---------------------------------------------------------------------------
# Route registration
# ---------------------------------------------------------------------------

def setup_model_manager_routes(
    app,
    *,
    config_dir: Path,
    generation_backend,
    log,
):
    """Register /api/models/manage/* routes."""

    def _models_path() -> Path:
        return Path(config_dir) / "models.json"

    def _load_models() -> dict:
        with open(_models_path()) as f:
            return json.load(f)

    def _models_root() -> Path:
        with open(Path(config_dir) / "defaults.json") as f:
            return Path(json.load(f).get("models_root", "./models")).expanduser()

    if model_downloads.on_pod():
        # A pod that was stopped mid-download leaves its partial files on the
        # network volume, and nothing else on a pod downloads.
        def sweep():
            try:
                model_downloads.sweep_all_leftovers(_models_root(), log)
            except Exception as e:  # noqa: BLE001 — cleaning up must not stop the server
                log.warning("ModelManager", f"leftover sweep: {e}")

        threading.Thread(target=sweep, name="dl-sweep", daemon=True).start()

    @app.get("/api/models/manage")
    async def list_managed_models():
        """Everything the Models panel renders: tools, models, and where they live."""
        models_config = _load_models()
        root = _models_root()

        loras_config = _load_loras_config(config_dir)

        models = [_model_status(root, k, e, _addon_loras(loras_config, k))
                  for k, e in _iter_models(models_config)]
        # Group ordering is the UI's business, but a stable sort here keeps rows
        # from jumping around between polls.
        models.sort(key=lambda m: (m["category"], m["key"]))

        loras_root = _defined_loras_root(loras_config)
        return {
            "models_root": str(root),
            "loras_root": str(loras_root) if loras_root else None,
            "download_source": os.environ.get("DIFFSYNTH_DOWNLOAD_SOURCE", "huggingface"),
            "tools": _tool_status(generation_backend, log),
            "models": models,
        }

    @app.post("/api/models/manage/{model_key}/enabled")
    async def set_model_enabled(model_key: str, request: SetEnabledRequest):
        """Register or unregister a model.

        Writes `enabled` into models.json and reloads the backend registry, so
        the generation dropdowns reflect the change without a server restart.
        """
        models_config = _load_models()
        entry = models_config.get(model_key)
        if not isinstance(entry, dict) or "pipeline" not in entry:
            raise HTTPException(status_code=404, detail=f"Unknown model '{model_key}'")

        entry["enabled"] = bool(request.enabled)

        path = _models_path()
        # Write via a temp file in the same directory so an interrupted write
        # cannot leave models.json truncated — losing it would take every model
        # with it, including the ones that were working.
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(models_config, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)

        try:
            generation_backend.reload_config()
        except Exception as e:
            log.warning("ModelManager", f"Config reload after toggle failed: {e}")

        log.info("ModelManager",
                 f"{model_key} {'enabled' if request.enabled else 'disabled'}")
        return {"success": True, "key": model_key, "enabled": entry["enabled"]}

    @app.post("/api/models/manage/{model_key}/download")
    async def download_model(model_key: str, request: DownloadRequest):
        """Start a background download for one model. Returns a job id to poll."""
        models_config = _load_models()
        entry = models_config.get(model_key)
        if not isinstance(entry, dict) or "pipeline" not in entry:
            raise HTTPException(status_code=404, detail=f"Unknown model '{model_key}'")

        targets = _entry_targets(entry)
        if request.patterns:
            wanted = set(request.patterns)
            targets = [t for t in targets if t[2] in wanted]
        if not targets:
            raise HTTPException(
                status_code=400,
                detail=f"'{model_key}' has no downloadable components. "
                       f"3D models acquire weights via their install_trellis*_env.sh script or on first use.",
            )

        root = _models_root()
        job_id, joined = _new_job(model_key, targets)
        if joined:
            return {"success": True, "job_id": job_id, "total": len(targets), "joined": True}

        threading.Thread(target=_run_download_job,
                         args=(job_id, model_key, targets, root, log),
                         name=f"dl-{model_key}", daemon=True).start()
        log.info("ModelManager", f"{model_key} download started ({len(targets)} targets)")
        return {"success": True, "job_id": job_id, "total": len(targets)}

    @app.post("/api/models/manage/tools/{tool_key}/download")
    async def download_tool_weights(tool_key: str):
        """Fetch whatever weights a tool reports missing. Returns a job id to poll.

        Only tools listed in _TOOL_DOWNLOADS qualify — the rest install through
        setup.sh or fetch on first use. Filed as "tool:<key>" so it cannot
        collide with a registry model of the same name.
        """
        lister = _TOOL_DOWNLOADS.get(tool_key)
        if lister is None:
            raise HTTPException(status_code=404,
                                detail=f"'{tool_key}' has no downloadable weights")
        targets = lister()
        if not targets:
            raise HTTPException(status_code=400,
                                detail=f"Every {tool_key} weight is already downloaded")

        job_key = f"tool:{tool_key}"
        root = _models_root()
        job_id, joined = _new_job(job_key, targets)
        if joined:
            return {"success": True, "job_id": job_id, "total": len(targets), "joined": True}
        threading.Thread(target=_TOOL_RUNNERS.get(tool_key, _run_download_job),
                         args=(job_id, job_key, targets, root, log),
                         name=f"dl-{job_key}", daemon=True).start()
        log.info("ModelManager", f"{job_key} download started ({len(targets)} targets)")
        return {"success": True, "job_id": job_id, "total": len(targets)}

    @app.post("/api/models/manage/{model_key}/loras/download")
    async def download_model_loras(model_key: str, request: LoraDownloadRequest):
        """Fetch a model's add-on LoRAs. Returns a job id to poll.

        Separate from the model download rather than an extra flag on it: these
        are optional, individually chosen, and land in the LoRA directory rather
        than the model cache. The job is filed under "<key>:loras" so its
        progress cannot overwrite a base-model download running at the same time.
        """
        loras_config = _load_loras_config(config_dir)
        base = _defined_loras_root(loras_config)
        if base is None:
            raise HTTPException(
                status_code=400,
                detail="defined_loras_path is not set in defaults_loras.json — "
                       "there is nowhere to put these.",
            )

        available = {r["path"]: r for r in _addon_loras(loras_config, model_key)}
        if not available:
            raise HTTPException(status_code=404,
                                detail=f"'{model_key}' has no add-on LoRAs")

        if request.paths:
            unknown = [p for p in request.paths if p not in available]
            if unknown:
                raise HTTPException(status_code=400,
                                    detail=f"Unknown LoRA(s): {', '.join(unknown)}")
            wanted = [available[p] for p in request.paths]
        else:
            wanted = [r for r in available.values() if not r["present"]]

        if not wanted:
            raise HTTPException(status_code=400,
                                detail=f"Every {model_key} LoRA is already downloaded")

        # The entries themselves, not the panel rows — fetch_addon_lora reads
        # "path" and "repo" straight off the config entry.
        by_path = {str(e.get("path", "")): e for e in loras_config.get("loras", [])}
        entries = [by_path[r["path"]] for r in wanted]

        root = _models_root()
        job_key = f"{model_key}:loras"
        job_id, joined = _new_job(job_key, [(r["name"], r["repo"], r["path"]) for r in wanted])
        if joined:
            return {"success": True, "job_id": job_id, "total": len(entries), "joined": True}

        # Downloaded into the model cache like any component, then linked into
        # the LoRA folder.
        steps = [{"label": e.get("name") or e["path"], "model_id": e.get("repo"),
                  "pattern": e["path"], "file": Path(e["path"]).name,
                  "request": {"op": "lora", "entry": e, "base": str(base)}}
                 for e in entries]

        threading.Thread(target=_run_fetches, args=(job_id, job_key, steps, root, log),
                         name=f"dl-{model_key}-loras", daemon=True).start()
        log.info("ModelManager",
                 f"{model_key} LoRA download started ({len(entries)} LoRAs)")
        return {"success": True, "job_id": job_id, "total": len(entries)}

    # ------------------------------------------------------------------
    # Hugging Face token (see hf_token.py for the storage/security model)
    # ------------------------------------------------------------------

    def _require_local(request: Request) -> None:
        if not hf_token.is_local_request(request):
            raise HTTPException(
                status_code=403,
                detail="Hugging Face token settings are only available on the machine running FUK.")

    def _gated_candidates() -> Dict[str, str]:
        pairs: Dict[str, List[str]] = {}
        try:
            for key, entry in _iter_models(_load_models()):
                name = (entry.get("name")
                        or (entry.get("description") or "").split(" — ")[0].strip()
                        or key)
                for _label, repo, _pattern in _entry_targets(entry):
                    if "/" in repo:
                        pairs.setdefault(repo, [])
                        if name not in pairs[repo]:
                            pairs[repo].append(name)
        except Exception as e:
            log.warning("ModelManager", f"gated repo scan: {e}")
        return hf_token.candidate_repos((r, ", ".join(n)) for r, n in pairs.items())

    @app.get("/api/models/manage/hf-token")
    async def hf_token_status(request: Request, refresh: bool = False):
        """Whether a token is set, from where, for which account — never the token."""
        import asyncio
        local = hf_token.is_local_request(request)
        return await asyncio.to_thread(hf_token.status, local, refresh)

    @app.post("/api/models/manage/hf-token")
    async def hf_token_save(request: Request, body: HfTokenRequest):
        import asyncio
        _require_local(request)
        try:
            await asyncio.to_thread(hf_token.save, body.token)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        with _repo_cache_lock:
            _repo_cache.clear()   # gated repos may now list
        log.info("ModelManager", "Hugging Face token saved")
        return await asyncio.to_thread(hf_token.status, True, False)

    @app.delete("/api/models/manage/hf-token")
    async def hf_token_clear(request: Request):
        import asyncio
        _require_local(request)
        await asyncio.to_thread(hf_token.clear)
        with _repo_cache_lock:
            _repo_cache.clear()
        log.info("ModelManager", "Hugging Face token removed")
        return await asyncio.to_thread(hf_token.status, True, False)

    @app.get("/api/models/manage/hf-token/access")
    async def hf_token_access(request: Request, refresh: bool = False):
        """Gated repos FUK uses, and whether the active token can download each."""
        import asyncio
        _require_local(request)
        repos = _gated_candidates()
        return {"repos": await asyncio.to_thread(hf_token.access, repos, refresh)}

    @app.get("/api/models/manage/{model_key}/loras/sizes")
    async def model_lora_sizes(model_key: str):
        """Remote size per add-on LoRA, keyed by path.

        Its own endpoint, requested when the panel expands the LoRA list, rather
        than part of the main listing: each one is a separate single-file repo,
        so pricing all twelve of LTX-2's costs twelve hub round trips that most
        visits to this panel never need.
        """
        loras_config = _load_loras_config(config_dir)
        out = {}
        for row in _addon_loras(loras_config, model_key):
            if not row["repo"]:
                continue
            matches = _pattern_matches(row["repo"], row["filename"])
            out[row["path"]] = {
                "total_bytes": sum(matches.values()) if matches else 0,
                "complete": bool(matches),
            }
        return {"sizes": out}

    @app.get("/api/models/manage/prefetch-size")
    async def prefetch_size(items: str = ""):
        """Download size of a pod prefetch list (space- or comma-separated).

        Items as FUK_PREFETCH takes them: <model_key>, <model_key>:loras,
        tool:<key>. Files several items share (a VAE, a text encoder) count once
        in the total. These are full sizes — what an empty pod pulls; a network
        volume that already holds some of it pulls less.
        """
        import asyncio
        wanted = [i for i in items.replace(",", " ").split() if i]
        return await asyncio.to_thread(_measure_prefetch, wanted)

    def _measure_prefetch(wanted: List[str]) -> dict:
        models_config = _load_models()
        root = _models_root()
        loras_config = None
        seen: Dict[tuple, int] = {}
        per_item: Dict[str, dict] = {}
        for item in wanted:
            units: Optional[List[tuple]] = None
            if item.startswith("tool:"):
                units = _tool_size_units(item[5:], root)
            elif item.endswith(":loras"):
                if loras_config is None:
                    loras_config = _load_loras_config(config_dir)
                rows = _addon_loras(loras_config, item[:-6])
                units = [(Path(r["install_path"]).parent if r["install_path"] else None,
                          r["repo"], r["filename"]) for r in rows] or None
            else:
                entry = models_config.get(item)
                if isinstance(entry, dict) and "pipeline" in entry:
                    units = [(root / m, m, p) for _, m, p in _entry_targets(entry)]
            if units is None:
                per_item[item] = {"bytes": 0, "complete": False, "known": False}
                continue
            mine: Dict[tuple, int] = {}
            complete = True
            for local_root, repo, pattern in units:
                files = _unit_files(local_root, repo, pattern)
                if files is None:
                    complete = False
                else:
                    mine.update(files)
            seen.update(mine)
            per_item[item] = {"bytes": sum(mine.values()), "complete": complete, "known": True}
        return {
            "total_bytes": sum(seen.values()),
            "complete": all(v["complete"] for v in per_item.values()),
            "items": per_item,
        }

    @app.get("/api/models/manage/sizes")
    async def model_sizes(keys: str = ""):
        """Remote download sizes for the named models (comma-separated).

        Separate from the main listing because it costs a network round trip per
        repo — the panel loads instantly, then fills sizes in for the models that
        are not downloaded yet.
        """
        models_config = _load_models()
        root = _models_root()
        wanted = [k.strip() for k in keys.split(",") if k.strip()] or \
                 [k for k, _ in _iter_models(models_config)]

        out = {}
        for key in wanted:
            entry = models_config.get(key)
            if not isinstance(entry, dict) or "pipeline" not in entry:
                continue
            est = _estimate_model_size(entry)
            on_disk = _on_disk_bytes(root, entry)
            out[key] = {
                **est,
                "on_disk_bytes": on_disk,
                # What a download would actually pull, given what is already
                # shared with models you have.
                "remaining_bytes": max(est["total_bytes"] - on_disk, 0),
            }
        return {"sizes": out}

    @app.post("/api/models/manage/{model_key}/delete")
    async def delete_model(model_key: str, request: DeleteRequest):
        """Remove a model's weights from disk.

        Two-step: without confirm it returns the plan and deletes nothing.
        Components shared with any other registry entry are never deleted, and
        every path is checked to be inside models_root before it is unlinked.
        """
        models_config = _load_models()
        entry = models_config.get(model_key)
        if not isinstance(entry, dict) or "pipeline" not in entry:
            raise HTTPException(status_code=404, detail=f"Unknown model '{model_key}'")

        root = _models_root().resolve()
        plan = _delete_plan(root, models_config, model_key)

        if not request.confirm:
            return {"success": True, "dry_run": True, **plan}

        # Drop any loaded pipeline first — deleting the weights under a live
        # pipeline leaves it working until the next load, then failing oddly.
        try:
            for cache_key in [k for k in generation_backend.pipelines
                              if k.startswith(f"{model_key}:")]:
                generation_backend._evict_pipeline(cache_key)
                log.info("ModelManager", f"Evicted loaded pipeline {cache_key} before delete")
        except Exception as e:
            log.warning("ModelManager", f"Could not evict pipelines for {model_key}: {e}")

        removed, failed, freed = [], [], 0
        for path_str in plan["files"]:
            p = Path(path_str)
            try:
                # Refuse anything that resolves outside models_root, whatever
                # the registry claimed — a stray "../" in a pattern must not be
                # able to reach the rest of the filesystem.
                rp = p.resolve()
                rp.relative_to(root)
            except (ValueError, OSError):
                failed.append({"path": path_str, "error": "outside models_root"})
                continue
            try:
                if rp.is_dir():
                    size = sum(f.stat().st_size for f in rp.rglob("*") if f.is_file())
                    shutil.rmtree(rp)
                elif rp.exists():
                    size = rp.stat().st_size
                    rp.unlink()
                else:
                    continue
                freed += size
                removed.append(str(rp))
            except Exception as e:
                failed.append({"path": path_str, "error": f"{type(e).__name__}: {e}"})

        # Prune directories the deletion emptied, stopping at models_root.
        # Bottom-up over the whole subtree, not just the repo root: deleting a
        # "tokenizer/" pattern removes the files inside but leaves the directory,
        # and that leftover then keeps its parent looking non-empty forever.
        def _prune(start: Path):
            if not start.is_dir():
                return
            for d in sorted((p for p in start.rglob("*") if p.is_dir()),
                            key=lambda p: len(p.parts), reverse=True):
                try:
                    d.rmdir()          # only succeeds when empty
                except OSError:
                    pass
            d = start.resolve()
            while d != root and d.is_relative_to(root) and d.is_dir():
                try:
                    d.rmdir()
                    d = d.parent
                except OSError:
                    break              # not empty — leave it and everything above

        for mid in {c["model_id"] for c in plan["removable"]}:
            _prune((root / mid).resolve())

        log.info("ModelManager",
                 f"{model_key}: removed {len(removed)} path(s), "
                 f"{freed / 1024**3:.1f}GB freed"
                 + (f", {len(failed)} failed" if failed else "")
                 + (f", {len(plan['kept_shared'])} kept (shared)" if plan["kept_shared"] else ""))

        return {
            "success": not failed,
            "dry_run": False,
            "key": model_key,
            "removed": removed,
            "failed": failed,
            "freed_bytes": freed,
            "kept_shared": plan["kept_shared"],
        }

    # -----------------------------------------------------------------------
    # Storage maintenance — NAND refresh
    #
    # Flash loses charge, and weights that are written once and never touched
    # read slower every month they sit. The perf watchdog already warns when
    # loads degrade; these three routes are what that warning asks you to do.
    # The work itself is in fuk/utils/nand_refresh.py, runnable without the
    # server. Only one sweep at a time, enforced there.
    # -----------------------------------------------------------------------

    @app.get("/api/models/manage/maintenance")
    async def storage_maintenance_status():
        """Whether a sweep applies here, what one is doing, and the last report."""
        nr = _nand_refresh()
        root = _models_root()
        return {
            **nr.describe_root(root),
            "job": nr.get_job(),
            **nr.history(),
            "defaults": {
                "threshold_mbps": nr.DEFAULT_THRESHOLD_MBPS,
                "min_size_mb": nr.DEFAULT_MIN_SIZE_MB,
            },
        }

    @app.post("/api/models/manage/maintenance/start")
    async def storage_maintenance_start(request: MaintenanceRequest):
        """Start a scan or a refresh. Returns the job; poll the status route."""
        nr = _nand_refresh()

        # A download saturating the same drive would make every measurement a
        # reading of the download, and the rewrites would fight it for bandwidth.
        with _jobs_lock:
            busy = [j["model"] for j in _jobs.values() if j["status"] == "running"]
        if busy:
            raise HTTPException(
                status_code=409,
                detail=f"Downloads in progress ({', '.join(busy)}) — they share the disk, "
                       f"so a sweep now would measure them. Wait for them to finish.",
            )

        opts = {"root": _models_root(), "rewrite_all": request.rewrite_all, "log": log}
        if request.threshold_mbps is not None:
            opts["threshold_mbps"] = request.threshold_mbps
        if request.min_size_mb is not None:
            opts["min_size_mb"] = request.min_size_mb

        try:
            job = nr.start(request.mode, **opts)
        except (nr.RefreshError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e))

        log.info("ModelManager", f"storage {request.mode} started on {opts['root']}")
        return {"success": True, "job": job}

    @app.post("/api/models/manage/maintenance/cancel")
    async def storage_maintenance_cancel():
        """Stop after the current file. A rewrite in flight always completes."""
        stopped = _nand_refresh().cancel()
        if stopped:
            log.info("ModelManager", "storage sweep cancellation requested")
        return {"success": True, "cancelling": stopped}

    @app.get("/api/models/manage/jobs/{job_id}")
    async def download_job_status(job_id: str):
        with _jobs_lock:
            job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown job '{job_id}'")
        return job

    @app.get("/api/models/manage/jobs")
    async def download_jobs():
        """All jobs this process knows about, newest first."""
        with _jobs_lock:
            jobs = sorted(_jobs.values(), key=lambda j: j["started_at"], reverse=True)
        return {"jobs": jobs}
