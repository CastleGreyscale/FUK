"""
LoRA training jobs: captioning, control annotation, DiffSynth training.

One job at a time — they all want the GPU. Captioning runs in-process (it is
HTTP calls to Ollama); annotation and training run as subprocesses of FUK's own
interpreter against the vendored DiffSynth (see core/lora_training).

Long runs are built to outlive the web server:
  * subprocess output goes to a log file in the project, never a pipe — a pipe
    to a dead server would SIGPIPE the trainer the next time it printed;
  * the child gets its own session, so a server restart or Ctrl+C in the
    server's terminal does not signal it;
  * <project>/.fuk_training/run.json records pid, kind and progress spec, so a
    restarted server finds a live run and reattaches to its log and loss.csv.

While a job runs it holds the GPU lease (gpu_lease.py); the server refuses
generation and other GPU work until it is released.

No FastAPI in here: lora_training_endpoints.py is the HTTP layer.
"""

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

import psutil

import gpu_lease
import job_slots
from core.lora_training import projects as proj_mod
from core.lora_training.captions import analyze_and_write
from core.lora_training.config import ConfigError, load_config
from core.lora_training.diffsynth_train import DiffSynthTrainer, FUK_DIR
from core.lora_training.progress import ProgressSpec, ProgressWatcher

LOG_KEEP = 400
RUN_DIR = ".fuk_training"
LEASE_HOLDER = "lora_training"
# tqdm redraws its bar with \r; those lines are progress, not log.
_TQDM_RE = re.compile(r"^\s*\d+%\|")
_PROGRESS_RE = re.compile(r"^PROGRESS (\d+)/(\d+)$")
# validate() errors about weights this machine lacks. Not an obstacle for a pod
# run: the pod fetches its own (pod_bridge._ensure_components).
_LOCAL_WEIGHT_ERRORS = ("Model weights not found:", "lora_checkpoint not found:")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


WINDOWS = sys.platform == "win32"


def _pid_alive(pid: int, needle: str) -> bool:
    """pid is running and its command line contains `needle` (guards pid reuse)."""
    try:
        cmdline = " ".join(psutil.Process(pid).cmdline())
    except psutil.NoSuchProcess:
        return False
    except (psutil.AccessDenied, psutil.ZombieProcess, OSError):
        return True  # exists but unreadable: trust that it's ours
    return needle in cmdline


# Process groups. On POSIX the trainer starts in its own session, and the group
# id (= the leader's pid) reaches every descendant even after the launcher
# itself has exited — the accelerate launcher can go first while train.py
# still holds ~20GB. Windows has no killpg; there a child keeps its recorded
# parent pid after the parent exits, so the tree is found by walking ppids
# from the leader, filtered by start time against pid reuse.

def _win_tree(root_pid: int, since: float) -> List[psutil.Process]:
    children: dict = {}
    procs: dict = {}
    for p in psutil.process_iter(["pid", "ppid", "create_time"]):
        info = p.info
        if info["create_time"] is None or info["create_time"] < since - 1:
            continue
        procs[info["pid"]] = p
        children.setdefault(info["ppid"], []).append(info["pid"])
    found, stack = [], [root_pid]
    while stack:
        pid = stack.pop()
        if pid in procs:
            found.append(procs[pid])
        stack.extend(children.get(pid, []))
    return found


def _group_alive(job) -> bool:
    if WINDOWS:
        return any(p.is_running() for p in _win_tree(job.pid, job.spawned_at))
    try:
        os.killpg(job.pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _signal_group(job, stage: str) -> None:
    """stage: interrupt (let it save) → terminate → kill."""
    if WINDOWS:
        tree = _win_tree(job.pid, job.spawned_at)
        if stage == "interrupt":
            # The trainer runs in its own process group (CREATE_NEW_PROCESS_GROUP),
            # so CTRL_BREAK reaches it without touching our console.
            try:
                os.kill(job.pid, signal.CTRL_BREAK_EVENT)
            except OSError:
                pass
            return
        for p in tree:
            try:
                p.terminate() if stage == "terminate" else p.kill()
            except psutil.Error:
                pass
        return
    sig = {"interrupt": signal.SIGINT, "terminate": signal.SIGTERM, "kill": signal.SIGKILL}[stage]
    try:
        os.killpg(job.pid, sig)
    except ProcessLookupError:
        pass


class Job:
    def __init__(self, kind: str, project: Path):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind                    # caption | annotate | train
        self.project = Path(project)
        self.status = "running"             # running | done | error | stopped | interrupted
        self.detail = "Starting..."
        self.progress = {"done": 0, "total": 0}
        self.log: List[str] = []
        self.log_base = 0                   # lines dropped off the front of self.log
        self.loss: List[dict] = []
        self.bar = ""
        self.started_at = _now()
        self.finished_at = None
        self.summary = {}
        self.reattached = False
        self.stop_requested = False
        self.proc: Optional[subprocess.Popen] = None
        self.pid: Optional[int] = None
        self.spawned_at = 0.0               # epoch secs; scopes the Windows tree walk
        self.reaped_code: Optional[int] = None
        self.remote = False                 # running on the RunPod pod (pod_bridge)
        self.lock = threading.Lock()

    def add_log(self, line: str):
        with self.lock:
            self.log.append(line)
            if len(self.log) > LOG_KEEP:
                drop = len(self.log) - LOG_KEEP
                self.log = self.log[drop:]
                self.log_base += drop

    def to_dict(self, log_from: int = 0) -> dict:
        with self.lock:
            start = max(0, log_from - self.log_base)
            return {
                "id": self.id, "kind": self.kind, "project": str(self.project),
                "project_name": self.project.name, "status": self.status,
                "detail": self.detail, "progress": dict(self.progress), "bar": self.bar,
                "started_at": self.started_at, "finished_at": self.finished_at,
                "summary": self.summary, "reattached": self.reattached, "remote": self.remote,
                "log": self.log[start:], "log_next": self.log_base + len(self.log),
                "loss": list(self.loss),
            }


class TrainingManager:
    def __init__(self, *, projects_root: Path, models_root: Path, loras_root: Path,
                 captions_data_dir: Path, evict_gpu: Callable[[], None],
                 gpu_busy: Callable[[], Optional[str]], rescan_loras: Callable[[], None],
                 llm, log=print, remote_train: Optional[Callable] = None):
        self.projects_root = Path(projects_root)
        self.models_root = Path(models_root)
        self.loras_root = Path(loras_root)
        self.captions_data_dir = Path(captions_data_dir)
        self.evict_gpu = evict_gpu
        self.gpu_busy = gpu_busy
        self.rescan_loras = rescan_loras
        self.llm = llm                      # llm_endpoints module (ollama_chat, ...)
        self.remote_train = remote_train    # pod_bridge.train_remote, or None
        self._log = log
        self.trainer = DiffSynthTrainer()
        self.job: Optional[Job] = None      # running, or the most recent
        self._start_lock = threading.Lock()
        self.projects_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def config(self, project: Path):
        return load_config(Path(project) / "project.toml",
                           models_root=self.models_root, loras_root=self.loras_root)

    def running(self) -> bool:
        return self.job is not None and self.job.status == "running"

    def _begin(self, kind: str, project: Path, needs_gpu: bool = True) -> Job:
        """Claim the single job slot and the GPU, or raise ConfigError."""
        with self._start_lock:
            if self.running():
                raise ConfigError(f"A {self.job.kind} job is already running for {self.job.project.name}")
            if needs_gpu:
                busy = self.gpu_busy()
                if busy:
                    raise ConfigError(f"GPU busy: {busy}")
            job = Job(kind, project)
            try:
                self._claim_slot(job, "local" if needs_gpu else "pod")
            except job_slots.SlotBusy as e:
                raise ConfigError(str(e)) from e
            if needs_gpu and not gpu_lease.acquire(LEASE_HOLDER):
                job_slots.release(self._slot_id(job), forget=True)
                raise ConfigError(f"GPU is held by {gpu_lease.holder()}")
            self.job = job
            return job

    @staticmethod
    def _slot_id(job: Job) -> str:
        return f"training:{job.id}"

    def _claim_slot(self, job: Job, slot: str) -> None:
        def view() -> dict:
            done, total = job.progress.get("done", 0), job.progress.get("total", 0)
            status = {"done": "complete", "stopped": "cancelled", "running": "running"}.get(job.status, "failed")
            return {"status": status, "phase": f"{job.kind} {job.project.name}: {job.detail}",
                    "progress": done / total if total else 0.0,
                    "current_step": done, "total_steps": total,
                    "error": job.detail if status == "failed" else None}

        job_slots.try_claim(slot, self._slot_id(job), "training", view=view)

    def _finish(self, job: Job, status: str, detail: str):
        job.status = status
        job.detail = detail
        job.finished_at = _now()
        job.add_log(f"[{status}] {detail}")
        gpu_lease.release(LEASE_HOLDER)
        job_slots.release(self._slot_id(job))
        self._log(f"[TRAINING] {job.kind} {job.project.name}: {status} — {detail}")

    def _run_file(self, project: Path) -> Path:
        return Path(project) / RUN_DIR / "run.json"

    def _write_run(self, job: Job, extra: dict):
        path = self._run_file(job.project)
        path.parent.mkdir(exist_ok=True)
        data = {"kind": job.kind, "pid": job.pid, "status": job.status,
                "started_at": job.started_at, "finished_at": job.finished_at, **extra}
        path.write_text(json.dumps(data, indent=2))
        # Pointer for reattach(): the project may live outside projects_root.
        (self.projects_root / ".active_run").write_text(str(job.project))

    def _update_run(self, job: Job, **fields):
        path = self._run_file(job.project)
        try:
            data = json.loads(path.read_text())
        except Exception:
            return
        data.update(fields)
        path.write_text(json.dumps(data, indent=2))

    # ------------------------------------------------------------------
    # Captioning (in-process, Ollama)
    # ------------------------------------------------------------------

    def start_caption(self, project: Path, overwrite: Optional[bool] = None) -> dict:
        project = Path(project)
        settings = proj_mod.read_settings(project)
        prompt = settings["caption_prompt"].strip()
        if not prompt:
            raise ConfigError("Set a caption prompt first (pick a preset or write one)")
        images = self.trainer.dataset_images(self.config(project))
        if not images:
            raise ConfigError("No images in the dataset")
        overwrite = settings["overwrite_captions"] if overwrite is None else overwrite
        model = settings["caption_model"] or self.llm.LLM_MODEL
        health = self.llm._ollama_health()
        if not health.get("available"):
            raise ConfigError(f"Ollama is not reachable at {self.llm.OLLAMA_HOST}")
        if model not in health.get("models", []):
            raise ConfigError(f"Ollama model {model} is not pulled (ollama pull {model})")

        job = self._begin("caption", project)
        job.progress = {"done": 0, "total": len(images)}
        job.summary = {"model": model, "images": len(images), "overwrite": overwrite}
        threading.Thread(target=self._caption_worker,
                         args=(job, images, prompt, model, settings, overwrite), daemon=True).start()
        return job.to_dict()

    def _caption_worker(self, job, images, prompt, model, settings, overwrite):
        trigger = settings["trigger_word"].strip()
        max_size = int(settings.get("caption_max_size") or 1024)
        tagged = skipped = failed = 0
        job.add_log(f"Captioning {len(images)} images with {model}")
        try:
            for i, image in enumerate(images, 1):
                if job.stop_requested:
                    self._finish(job, "stopped", f"Stopped at {i - 1}/{len(images)} ({tagged} captioned)")
                    return
                caption_path = image.with_suffix(".txt")
                if caption_path.exists() and not overwrite:
                    skipped += 1
                else:
                    try:
                        b64 = self.llm._encode_image_for_describe(image, max_size)
                        # Keep the model resident across the batch; one unload at the end.
                        text = self.llm.ollama_chat(
                            [{"role": "user", "content": prompt, "images": [b64]}],
                            model=model, options={"temperature": 0.3},
                            keep_alive="5m", timeout=180,
                        )
                        if not text:
                            raise RuntimeError("empty response")
                        if trigger and not text.lower().startswith(trigger.lower()):
                            text = f"{trigger} {text}"
                        caption_path.write_text(text, encoding="utf-8")
                        tagged += 1
                    except self.llm.OllamaError as e:
                        if e.status_code in (503, 404):
                            self._finish(job, "error", e.detail)
                            return
                        failed += 1
                        job.add_log(f"  {image.name}: {e.detail}")
                    except Exception as e:
                        failed += 1
                        job.add_log(f"  {image.name}: {e}")
                job.progress = {"done": i, "total": len(images)}
                job.detail = f"{tagged} captioned, {skipped} skipped, {failed} failed ({i}/{len(images)})"
            self._finish(job, "done", f"{tagged} captioned, {skipped} skipped, {failed} failed")
        except Exception as e:
            self._finish(job, "error", str(e))
        finally:
            self.llm.ollama_unload(model)

    # ------------------------------------------------------------------
    # Subprocess jobs (annotate, train)
    # ------------------------------------------------------------------

    def _spawn(self, job: Job, argv: List[str], cwd: str, env: dict, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", encoding="utf-8")
        job.add_log("$ " + " ".join(argv[:6]) + (" ..." if len(argv) > 6 else ""))
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS
                 else {"start_new_session": True})
        job.spawned_at = time.time()
        job.proc = subprocess.Popen(
            argv, cwd=cwd, env={**os.environ, **env},
            stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            **group,
        )
        log_file.close()  # the child holds its own descriptor
        job.pid = job.proc.pid

    def _tail(self, job: Job, log_path: Path, from_start: bool = True):
        """Feed the job log from the subprocess's log file until it exits."""
        offset = 0 if from_start else max(0, log_path.stat().st_size - 20000) if log_path.exists() else 0
        partial = ""

        def _read():
            nonlocal offset, partial
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(offset)
                    chunk = f.read()
                    offset = f.tell()
            except FileNotFoundError:
                return
            data = partial + chunk
            parts = re.split(r"[\r\n]", data)
            partial = parts.pop()
            for line in parts:
                line = line.rstrip()
                if not line:
                    continue
                if _TQDM_RE.match(line):
                    job.bar = line.strip()
                    continue
                m = _PROGRESS_RE.match(line)
                if m:
                    job.progress = {"done": int(m.group(1)), "total": int(m.group(2))}
                    if job.kind == "annotate":
                        job.detail = f"Annotating {m.group(1)}/{m.group(2)}"
                    continue
                job.add_log(line)

        while self._alive(job):
            _read()
            time.sleep(1.0)
        _read()

    def _alive(self, job: Job) -> bool:
        if job.proc is not None:
            return job.proc.poll() is None
        if job.pid is None or job.reaped_code is not None:
            return False
        # /api/system/restart re-execs the server in place, keeping its pid, so
        # a reattached trainer is often still our child: reap it, or it lingers
        # as a zombie that kill(pid, 0) reports as alive forever. Reaping also
        # recovers the real exit code.
        try:
            pid, st = os.waitpid(job.pid, os.WNOHANG)
            if pid:
                job.reaped_code = os.waitstatus_to_exitcode(st)
                return False
            return True
        except ChildProcessError:
            return _pid_alive(job.pid, "")   # started by a server that has since exited

    def _wait_exit(self, job: Job) -> Optional[int]:
        """Exit code if known (own or reaped child), None for a foreign one."""
        if job.proc is not None:
            return job.proc.wait()
        while self._alive(job):
            time.sleep(2)
        return job.reaped_code

    def _wait_group(self, job: Job, timeout: float = 60):
        """Wait for the rest of the process group (train.py under the accelerate
        launcher, dataloader workers) to exit. The launcher can go first while
        its child still holds ~20GB, and releasing the GPU lease then would let
        a generation start into a card that is still full."""
        if not job.pid:
            return
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not _group_alive(job):
                return
            time.sleep(0.5)
        job.add_log("⚠️  Trainer processes still running after the launcher exited; killing them")
        _signal_group(job, "kill")

    def stop(self) -> bool:
        job = self.job
        if not job or job.status != "running":
            return False
        job.stop_requested = True
        job.detail = "Stopping..."
        if job.pid:
            threading.Thread(target=self._kill_tree, args=(job,), daemon=True).start()
        return True

    def _kill_tree(self, job: Job):
        """SIGINT the process group, escalating if it does not exit.

        The group id is the leader's pid (start_new_session), which stays valid
        for signalling the children even after the leader itself has exited.
        """
        for stage, wait in (("interrupt", 10), ("terminate", 5), ("kill", 5)):
            if not _group_alive(job):
                return
            _signal_group(job, stage)
            deadline = time.time() + wait
            while time.time() < deadline:
                if not _group_alive(job):
                    return
                time.sleep(0.5)

    def _prepare_gpu(self, job: Job, caption_model: Optional[str]):
        job.add_log("Evicting cached pipelines and unloading Ollama...")
        try:
            self.evict_gpu()
        except Exception as e:
            job.add_log(f"GPU eviction failed: {e}")
        self.llm.ollama_unload(caption_model or self.llm.LLM_MODEL)

    # -- annotate --------------------------------------------------------

    def start_annotate(self, project: Path, overwrite: bool = False) -> dict:
        project = Path(project)
        cfg = self.config(project)
        if self.trainer.control_dir(cfg) is None:
            raise ConfigError("Turn on control training (and save) first")
        settings = proj_mod.read_settings(project)
        job = self._begin("annotate", project)
        self._prepare_gpu(job, settings["caption_model"])
        argv = [sys.executable, "-m", "core.lora_training.annotate",
                "--config", str(project / "project.toml"),
                "--models-root", str(self.models_root)]
        if overwrite:
            argv.append("--overwrite")
        env = {"PYTHONPATH": os.pathsep.join([str(FUK_DIR), str(FUK_DIR / "vendor" / "DiffSynth-Studio")]),
               "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        log_path = project / RUN_DIR / "annotate.log"
        try:
            self._spawn(job, argv, str(FUK_DIR), env, log_path)
        except Exception as e:
            self._finish(job, "error", f"Could not start: {e}")
            raise ConfigError(str(e))
        self._write_run(job, {"log": str(log_path)})
        threading.Thread(target=self._subprocess_worker, args=(job, log_path, None), daemon=True).start()
        return job.to_dict()

    # -- train -----------------------------------------------------------

    def preflight(self, project: Path, remote: bool = False) -> dict:
        """validate() + warnings() + the summary, without starting anything.

        remote: for a run on the pod, weights missing here are no obstacle; the
        pod fetches what it lacks and runs its own preflight before training.
        """
        cfg = self.config(project)
        errors = self.trainer.validate(cfg)
        if remote:
            errors = [e for e in errors if not e.startswith(_LOCAL_WEIGHT_ERRORS)]
        warnings = self.trainer.warnings(cfg)
        images = self.trainer.dataset_images(cfg)
        uncaptioned = [i for i in images if not i.with_suffix(".txt").exists()]
        if images and len(uncaptioned) == len(images):
            errors.append("No image has a caption yet — run Caption first.")
        elif uncaptioned:
            warnings.append(f"{len(uncaptioned)} of {len(images)} images have no caption and will be skipped.")
        return {"errors": errors, "warnings": warnings,
                "output": str(self.trainer.output_location(cfg))}

    def start_train(self, project: Path) -> dict:
        project = Path(project)
        cfg = self.config(project)
        errors = self.trainer.validate(cfg)
        if errors:
            raise ConfigError("\n".join(errors))
        settings = proj_mod.read_settings(project)
        job = self._begin("train", project)
        try:
            notes = self.trainer.prepare(cfg)
            for line in notes + [f"⚠️  {w}" for w in self.trainer.warnings(cfg)]:
                job.add_log(line)
            step = self.trainer.train_step(cfg)
            spec = self.trainer.progress_spec(cfg)
            if spec is None:
                raise ConfigError("No usable image/caption pairs — caption the dataset first")
            job.summary = step.summary
            job.progress = {"done": 0, "total": spec.epochs * spec.steps_per_epoch}
            self._prepare_gpu(job, settings["caption_model"])
            log_path = project / RUN_DIR / "train.log"
            watcher = self._watch(job, spec, rotate=True)
            self._spawn(job, step.argv, step.cwd, step.env, log_path)
        except Exception as e:
            self._finish(job, "error", str(e))
            raise ConfigError(str(e))
        self._write_run(job, {"log": str(log_path), "spec": {
            "loss_csv": str(spec.loss_csv), "epochs": spec.epochs,
            "steps_per_epoch": spec.steps_per_epoch, "epoch_file": spec.epoch_file}})
        job.detail = "Loading models..."
        threading.Thread(target=self._subprocess_worker, args=(job, log_path, watcher), daemon=True).start()
        return job.to_dict()

    # -- train on the pod -------------------------------------------------

    def start_train_remote(self, project: Path) -> dict:
        """Train on the connected RunPod pod. The job slot is held here, the GPU lease isn't."""
        if self.remote_train is None:
            raise ConfigError("Running on a pod isn't available in this FUK")
        project = Path(project)
        preflight = self.preflight(project, remote=True)
        if preflight["errors"]:
            raise ConfigError("\n".join(preflight["errors"]))
        job = self._begin("train", project, needs_gpu=False)
        job.remote = True
        job.detail = "Sending to the pod..."
        for w in preflight["warnings"]:
            job.add_log(f"⚠️  {w}")
        self._write_run(job, {"remote": True, "log": str(project / RUN_DIR / "train.log")})
        threading.Thread(target=self._remote_worker, args=(job, False), daemon=True).start()
        return job.to_dict()

    def _remote_worker(self, job: Job, resume: bool):
        try:
            cfg = self.config(job.project)
            status, detail = self.remote_train(
                job, local_output=self.trainer.output_location(cfg),
                weights=self.trainer.weight_parts(cfg), resume=resume)
        except Exception as e:              # noqa: BLE001 — PodError and anything unexpected
            status, detail = "error", str(e)
        if job.stop_requested and status not in ("done", "error"):
            status, detail = "stopped", "Stopped by user"
        try:
            self.rescan_loras()             # checkpoints that came back
        except Exception as e:
            job.add_log(f"LoRA rescan failed: {e}")
        self._finish(job, status, detail)
        self._update_run(job, status=status, finished_at=job.finished_at)

    def _watch(self, job: Job, spec: ProgressSpec, rotate: bool) -> ProgressWatcher:
        def on_event(event):
            job.add_log(f"⚠️  {event.text}" if event.kind == "warning" else f"── {event.text}")

        def on_update(progress, points):
            with job.lock:
                job.loss.extend({"step": s, "loss": l} for s, l in points)
            job.progress = {"done": progress.step, "total": progress.total_steps}
            job.detail = progress.detail()

        watcher = ProgressWatcher(spec, on_event=on_event, on_update=on_update)
        watcher.start(rotate=rotate)
        if watcher.rotated:
            job.add_log(f"Previous loss log kept as {watcher.rotated.name}")
        return watcher

    def _subprocess_worker(self, job: Job, log_path: Path, watcher: Optional[ProgressWatcher]):
        try:
            self._tail(job, log_path, from_start=not job.reattached)
            code = self._wait_exit(job)
            self._wait_group(job)
        except Exception as e:
            code = None
            job.add_log(f"Worker error: {e}")
        if watcher is not None:
            watcher.stop()
            for line in watcher.progress.summary_lines():
                job.add_log(line)

        if job.stop_requested:
            status, detail = "stopped", "Stopped by user"
        elif code == 0:
            status, detail = "done", "Complete"
        elif code is None:
            # Reattached: no exit code. A training run that wrote its last
            # epoch finished; anything else ended early.
            status, detail = self._judge_orphan(job, watcher)
        else:
            status, detail = "error", f"Exit code {code} — see the log"

        if job.kind == "annotate":
            try:
                summary = proj_mod.list_control_images(self.config(job.project))
                n = len(summary["images"]) - summary["missing_count"]
                detail += f" · {n} control images, {summary['blank_count']} blank"
            except Exception:
                pass
        if job.kind == "train":
            try:
                self.rescan_loras()
            except Exception as e:
                job.add_log(f"LoRA rescan failed: {e}")

        self._finish(job, status, detail)
        self._update_run(job, status=status, finished_at=job.finished_at, returncode=code)

    def _judge_orphan(self, job: Job, watcher) -> tuple:
        if job.kind != "train" or watcher is None:
            return "interrupted", "Process ended while FUK was restarting"
        p = watcher.progress
        name = p.checkpoint_name(p.epochs)
        out = Path(watcher.spec.loss_csv).parent
        if name and (out / f"{name}.safetensors").exists():
            return "done", "Complete"
        return "interrupted", f"Ended at step {p.step}/{p.total_steps}"

    # ------------------------------------------------------------------
    # Reattach after a server restart
    # ------------------------------------------------------------------

    def reattach(self, extra_projects: Optional[List[Path]] = None):
        """Find a run still going from before a restart and resume tracking it."""
        candidates = [Path(p["path"]) for p in proj_mod.list_projects(self.projects_root)]
        candidates += [Path(p) for p in (extra_projects or [])]
        pointer = self.projects_root / ".active_run"
        if pointer.exists():
            candidates.insert(0, Path(pointer.read_text().strip()))
        for project in candidates:
            run_file = self._run_file(project)
            if not run_file.exists():
                continue
            try:
                run = json.loads(run_file.read_text())
            except Exception:
                continue
            if run.get("status") != "running":
                continue
            if run.get("remote"):
                # On the pod: nothing local to check. Following it again finds
                # it still running there, or how it ended.
                if self.remote_train is None:
                    continue
                job = Job(run["kind"], project)
                job.remote = job.reattached = True
                job.started_at = run.get("started_at", job.started_at)
                job.detail = "Reattached to the pod run after a FUK restart"
                job.add_log("Reattached to the training run on the pod after a FUK restart")
                self._claim_slot(job, "pod")
                self.job = job
                threading.Thread(target=self._remote_worker, args=(job, True), daemon=True).start()
                self._log(f"[TRAINING] Reattached to pod training for {project.name}")
                return
            pid = run.get("pid")
            needle = "train.py" if run.get("kind") == "train" else "lora_training.annotate"
            if pid and not WINDOWS:  # no WNOHANG/zombies on Windows
                try:
                    os.waitpid(pid, os.WNOHANG)   # reap if it died as our child mid-restart
                except ChildProcessError:
                    pass
            if not pid or not _pid_alive(pid, needle):
                run["status"] = "interrupted"
                run_file.write_text(json.dumps(run, indent=2))
                continue

            job = Job(run["kind"], project)
            job.pid = pid
            try:
                job.spawned_at = psutil.Process(pid).create_time()
            except psutil.Error:
                pass
            job.reattached = True
            job.started_at = run.get("started_at", job.started_at)
            job.detail = "Reattached after server restart"
            job.add_log(f"Reattached to running {run['kind']} (pid {pid}) after a FUK restart")
            self._claim_slot(job, "local")
            gpu_lease.acquire(LEASE_HOLDER)
            self.job = job
            watcher = None
            spec = run.get("spec")
            if spec:
                watcher = self._watch(job, ProgressSpec(
                    loss_csv=Path(spec["loss_csv"]), epochs=spec["epochs"],
                    steps_per_epoch=spec["steps_per_epoch"], epoch_file=spec.get("epoch_file")),
                    rotate=False)
            threading.Thread(target=self._subprocess_worker,
                             args=(job, Path(run["log"]), watcher), daemon=True).start()
            self._log(f"[TRAINING] Reattached to {run['kind']} for {project.name} (pid {pid})")
            return

    def last_run(self, project: Path) -> Optional[dict]:
        try:
            return json.loads(self._run_file(project).read_text())
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Caption analysis + LoRA registration
    # ------------------------------------------------------------------

    def analyze_captions(self, project: Path, top_n: int = 200) -> dict:
        project = Path(project)
        result = analyze_and_write(project, top_n=top_n)
        # A copy where FUK's prompt autocomplete looks (llm_endpoints._caption_tokens).
        self.captions_data_dir.mkdir(parents=True, exist_ok=True)
        dest = self.captions_data_dir / f"{project.name}.json"
        dest.write_text(json.dumps(result["stats"], indent=2), encoding="utf-8")
        result["paths"]["autocomplete"] = str(dest)
        return result

    def outputs(self, project: Path) -> List[dict]:
        """Checkpoints this project has produced, newest epoch last."""
        cfg = self.config(project)
        out = self.trainer.output_location(cfg)
        if not out.exists():
            return []

        def _epoch(p):
            m = re.search(r"(\d+)$", p.stem)
            return int(m.group(1)) if m else -1

        files = sorted(out.glob("*.safetensors"), key=_epoch)
        return [{"name": f.stem, "key": f"{out.name}/{f.stem}", "path": str(f),
                 "size_mb": round(f.stat().st_size / 1048576, 1),
                 "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")}
                for f in files]
