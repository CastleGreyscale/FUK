"""
Safe downloads for the Models panel: room on the disk, and no way to hang.

What went wrong before this existed (a 150 GB pod volume, December 2026):

  - Nothing compared a download's size with the free space, so the volume
    filled to 100%.
  - On a full disk the Hugging Face threads hang inside the write and keep the
    locks on their files. Freeing space doesn't wake them; only restarting the
    server did.
  - A download that is cut off leaves a `.incomplete` file (42 GB, that day).
    Hugging Face gives every attempt a new temporary name, so these are never
    resumed and nothing deletes them.
  - The prefetch and a job could fetch the same file twice at once. Hugging
    Face's own locks don't prevent it: on some network filesystems they
    silently succeed for everyone.

So: check_space() refuses a job that can't fit, Downloader runs the downloads
in a child process and kills it before the disk is full, repo_lock() lets one
job at a time into a repo, and sweep_leftovers() deletes dead partial files.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, List, Optional

# Kept free when deciding whether a download fits.
HEADROOM = 2 * 10**9
# A running download is stopped below this: other things write to the disk
# too, and a file's size isn't always known beforehand.
FLOOR = 1 * 10**9

_STARTED = time.time()
_WORKER = Path(__file__).resolve().parent.parent / "utils" / "download_worker.py"


class DiskFull(RuntimeError):
    pass


def on_pod() -> bool:
    return bool(os.environ.get("RUNPOD_POD_ID"))


def _gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB"


def _existing(path: Path) -> Path:
    """The path, or its nearest parent that exists."""
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(_existing(path)).free


# ---------------------------------------------------------------------------
# Leftovers
# ---------------------------------------------------------------------------

def _partials(repo_root: Path) -> List[Path]:
    """Hugging Face's partial files, which are never resumed."""
    folder = repo_root / ".cache" / "huggingface" / "download"
    return list(folder.rglob("*.incomplete")) if folder.is_dir() else []


def _resumable_partials(repo_root: Path) -> List[Path]:
    """ModelScope's, kept beside the weights. The next attempt carries on with them."""
    if not repo_root.is_dir():
        return []
    return [p for p in repo_root.rglob("*.incomplete") if ".cache" not in p.relative_to(repo_root).parts]


def _allocated(st: os.stat_result) -> int:
    """Bytes a file really takes up: a partial one can be sparse."""
    blocks = getattr(st, "st_blocks", 0)
    return blocks * 512 if blocks else st.st_size


def sweep_leftovers(repo_root: Path, since: Optional[float] = None,
                    resumable: bool = False) -> int:
    """Delete a repo's dead partial downloads. Returns the bytes freed.

    Dead means last written before this server started, and not in the last
    couple of minutes, so a download running in another process (`fuk models`)
    is left alone. On a pod only this server downloads, so 30 seconds will do.

    `since` is for clearing up after a child process that was just killed: it
    takes every partial file written after that time instead. `resumable` adds
    ModelScope's files, for when the room matters more than the head start.
    """
    quiet = 30 if on_pod() else 120
    freed = 0
    for p in _partials(repo_root) + (_resumable_partials(repo_root) if resumable else []):
        try:
            st = p.stat()
            if since is None:
                dead = st.st_mtime < _STARTED and time.time() - st.st_mtime > quiet
            else:
                dead = st.st_mtime >= since
            if dead:
                p.unlink()
                freed += _allocated(st)
        except OSError:
            continue
    return freed


def sweep_all_leftovers(models_root: Path, log) -> None:
    """Every repo under the models folder. Used when a pod starts."""
    freed = sum(sweep_leftovers(d.parents[2])
                for d in models_root.glob("*/*/.cache/huggingface/download"))
    if freed:
        log.info("ModelManager", f"deleted {_gb(freed)} of unfinished downloads")


# ---------------------------------------------------------------------------
# Space
# ---------------------------------------------------------------------------

_space_lock = threading.Lock()
_claims: Dict[str, Dict[Path, int]] = {}      # job id -> {destination: size}


def _remaining(files: Dict[Path, int]) -> Dict[int, dict]:
    """Bytes still to be written, per filesystem.

    {device: {"need": bytes, "path": an existing folder on it}}. Per
    filesystem because a repo folder may be a link to another drive.
    """
    out: Dict[int, dict] = {}
    for dest, size in files.items():
        have = dest.stat().st_size if dest.exists() else 0
        if size <= have:
            continue
        folder = _existing(dest.parent)
        row = out.setdefault(folder.stat().st_dev, {"need": 0, "path": folder})
        row["need"] += size - have
    return out


def check_space(job_id: str, name: str, files: Dict[Path, int], repo_roots: List[Path]) -> None:
    """Claim room for a job's files, or raise DiskFull.

    `files` maps each destination to its full size; files of unknown size are
    left out and caught by FLOOR instead. What other running jobs still have
    to write counts too, with a file two jobs share counted once.
    """
    with _space_lock:
        mine = _remaining(files)
        together: Dict[Path, int] = {}
        for claim in _claims.values():
            together.update(claim)
        others_running = bool(together)
        together.update(files)
        everything = _remaining(together)

        # Written already by downloads that are still running.
        in_flight: Dict[int, int] = {}
        for root in {*repo_roots, *_claimed_roots()}:
            for p in _partials(root) + _resumable_partials(root):
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_mtime >= _STARTED:
                    in_flight[st.st_dev] = in_flight.get(st.st_dev, 0) + _allocated(st)

        for dev, row in mine.items():
            free = free_bytes(row["path"])
            need = max(everything[dev]["need"] - in_flight.get(dev, 0), 0)
            if need + HEADROOM <= free:
                continue
            msg = (f"Not enough disk space: {name} needs {_gb(row['need'])} more and "
                   f"{_gb(free)} is free on {row['path']}")
            if others_running:
                msg += f" ({_gb(need)} is needed with the other downloads that are running)"
            raise DiskFull(f"{msg}. FUK keeps {_gb(HEADROOM)} free. Delete something you don't "
                           f"need or make the disk larger, then try again.")
        _claims[job_id] = files
        _claim_roots[job_id] = repo_roots


_claim_roots: Dict[str, List[Path]] = {}


def _claimed_roots() -> List[Path]:
    return [r for roots in _claim_roots.values() for r in roots]


def release_space(job_id: str) -> None:
    with _space_lock:
        _claims.pop(job_id, None)
        _claim_roots.pop(job_id, None)


# ---------------------------------------------------------------------------
# One job at a time per repo
# ---------------------------------------------------------------------------

_repo_locks: Dict[str, threading.Lock] = {}
_repo_locks_guard = threading.Lock()


@contextmanager
def repo_lock(model_id: str, on_wait: Callable[[], None]):
    """Hold a repo's download lock; on_wait is called once if it's taken.

    Whoever waited finds the files there and moves on, so the VAE that LTX and
    SDR→HDR share is fetched once however the two overlap.
    """
    with _repo_locks_guard:
        lock = _repo_locks.setdefault(model_id, threading.Lock())
    if not lock.acquire(blocking=False):
        on_wait()
        lock.acquire()
    try:
        yield
    finally:
        lock.release()


# ---------------------------------------------------------------------------
# The child process
# ---------------------------------------------------------------------------

class Downloader:
    """Runs one job's downloads in a child process. Use as a context manager."""

    def __init__(self, models_root: Path):
        self.models_root = Path(models_root)
        self._proc: Optional[subprocess.Popen] = None
        self._answers: "queue.Queue" = queue.Queue()

    def __enter__(self) -> "Downloader":
        return self

    def __exit__(self, *_exc) -> None:
        self._kill()

    def _start(self) -> None:
        env = {**os.environ,
               "DIFFSYNTH_MODEL_BASE_PATH": str(self.models_root),
               # It imports torch but has no business on the GPU.
               "CUDA_VISIBLE_DEVICES": "",
               "PYTHONPATH": os.pathsep.join([str(_WORKER.parent), *(p for p in sys.path if p)])}
        self._answers = queue.Queue()
        self._proc = subprocess.Popen(
            [sys.executable, str(_WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", env=env)
        threading.Thread(target=self._read, args=(self._proc, self._answers), daemon=True).start()

    @staticmethod
    def _read(proc: subprocess.Popen, answers: "queue.Queue") -> None:
        for line in proc.stdout:
            answers.put(line)
        answers.put(None)                     # the process ended

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.kill()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass                              # stuck in the kernel; it goes when the write returns
        try:
            proc.stdin.close()
        except OSError:
            pass                              # a request it never read

    def fetch(self, request: dict, repo_root: Path) -> dict:
        """Run one request. Returns {"path", "error"}; raises DiskFull.

        Whenever the child doesn't finish by itself, what it left half-written
        in repo_root and can't resume is deleted; on a full disk, all of it. The caller holds the repo's lock, so nothing
        else is writing there.
        """
        if self._proc is None or self._proc.poll() is not None:
            self._kill()
            self._start()
        # A margin for a network drive whose clock is a little behind.
        began = time.time() - 5
        try:
            self._proc.stdin.write(json.dumps(request) + "\n")
            self._proc.stdin.flush()
        except OSError:
            pass                              # it died; _read says so below
        while True:
            try:
                line = self._answers.get(timeout=0.5)
            except queue.Empty:
                free = free_bytes(repo_root)
                if free >= FLOOR:
                    continue
                self._kill()
                freed = sweep_leftovers(repo_root, since=began, resumable=True)
                raise DiskFull(
                    f"The disk was almost full ({_gb(free)} left), so the download was stopped "
                    f"and its unfinished files ({_gb(freed)}) deleted. Make room, then try again.")
            if line is None:
                code = self._proc.poll()
                self._kill()
                sweep_leftovers(repo_root, since=began)
                return {"path": None, "error": f"the download process ended early ({code})"}
            return json.loads(line)
