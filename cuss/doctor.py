"""`<app> doctor`: check every layer of an install, say which one broke.

A check returns one or more `Result`s: PASS / WARN / FAIL / SKIP, one line of
explanation, and — for anything not passing — a fix the user can act on.
Apps compose generic checks from here with their own (models present, config
written, vendor trees) and render through `report()`. The same results back
`GET /api/health/doctor` and `--json`, which is the contract the Tauri shell's
first-run wizard will read.

Checks must be cheap and side-effect free. Anything slow (importing torch,
asking Ollama) is fine once; anything that downloads or writes is not.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from cuss import cli

PASS, WARN, FAIL, SKIP = "pass", "warn", "fail", "skip"
_ORDER = {FAIL: 0, WARN: 1, PASS: 2, SKIP: 3}


@dataclass
class Result:
    id: str          # stable machine key, e.g. "gpu.driver"
    layer: str       # human grouping, e.g. "GPU"
    status: str
    summary: str
    fix: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


Check = Callable[[], "Result | Iterable[Result]"]


def run(checks: Iterable[Check]) -> list[Result]:
    results: list[Result] = []
    for check in checks:
        try:
            out = check()
        except Exception as e:  # a broken check must not hide the others
            name = getattr(check, "__name__", "check")
            out = Result(f"internal.{name}", "Doctor", FAIL,
                         f"{name} crashed: {type(e).__name__}: {e}",
                         fix="This is a bug in the check itself — please report it.")
        if isinstance(out, Result):
            results.append(out)
        elif out:
            results.extend(out)
    return results


def worst(results: Iterable[Result]) -> str:
    statuses = [r.status for r in results]
    for s in (FAIL, WARN, PASS):
        if s in statuses:
            return s
    return SKIP


def report(results: list[Result], *, as_json: bool = False, app: str = "") -> int:
    """Print results; exit code 1 on any FAIL (CI and the launcher key off it)."""
    overall = worst(results)
    if as_json:
        cli.emit_json({
            "app": app,
            "status": overall,
            "results": [r.to_dict() for r in results],
        })
        return 1 if overall == FAIL else 0

    marks = {PASS: cli.style("PASS", "green"), WARN: cli.style("WARN", "yellow"),
             FAIL: cli.style("FAIL", "red", "bold"), SKIP: cli.style("SKIP", "dim")}
    width = max((len(r.layer) for r in results), default=0)
    for r in results:
        cli.say(f"  {marks[r.status]}  {r.layer:<{width}}  {r.summary}")
        if r.fix and r.status in (FAIL, WARN):
            cli.say(cli.style(f"        {' ' * width}  fix: {r.fix}", "dim"))
    counts = {s: sum(r.status == s for r in results) for s in (FAIL, WARN, PASS)}
    cli.say()
    cli.say(f"  {counts[FAIL]} failed, {counts[WARN]} warnings, {counts[PASS]} passed")
    return 1 if overall == FAIL else 0


# ── Generic checks ───────────────────────────────────────────────────────────

def check_platform() -> Result:
    import platform

    supported = sys.platform.startswith("linux") or sys.platform == "win32"
    desc = f"{platform.system()} {platform.release()} ({platform.machine()})"
    if not supported:
        return Result("os.platform", "OS", FAIL, f"{desc} is not supported",
                      fix="CUSS apps run on Linux and Windows with an NVIDIA GPU.")
    return Result("os.platform", "OS", PASS, desc)


def check_windows_long_paths() -> Result:
    if sys.platform != "win32":
        return Result("os.long_paths", "OS", SKIP, "Long paths: Windows only")
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            value, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
    except OSError:
        value = 0
    if value == 1:
        return Result("os.long_paths", "OS", PASS, "Windows long paths enabled")
    return Result("os.long_paths", "OS", WARN,
                  "Windows long paths are disabled (260-character limit)",
                  fix="Model repos nest deeply. Enable 'Win32 long paths' in Group Policy, "
                      "or set HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem\\"
                      "LongPathsEnabled = 1 (needs admin once), then reboot.")


def check_python(required: tuple[int, int] = (3, 12)) -> Result:
    v = sys.version_info
    got = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) != required:
        want = ".".join(map(str, required))
        return Result("python.version", "Python", FAIL, f"Python {got}, need {want}",
                      fix="Reinstall with the installer (uv provides the right Python).")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    where = "virtual env" if in_venv else "system interpreter"
    status = PASS if in_venv else WARN
    return Result("python.version", "Python", status, f"Python {got} ({where})",
                  fix=None if in_venv else "Run through the app's environment, not system Python.")


# CUDA runtime → minimum driver (major). cu13x wheels need a CUDA 13 driver;
# cu12x wheels run on any 12.x driver via minor-version compatibility.
_MIN_DRIVER = {"13": 580, "12": 525}


def gpu_info() -> dict | None:
    """First NVIDIA GPU via nvidia-smi: {name, driver, vram_mb}; None if absent."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    name, driver, vram = (part.strip() for part in out[0].split(","))
    return {"name": name, "driver": driver, "vram_mb": int(float(vram)), "count": len(out)}


def check_gpu(min_vram_gb: int = 12) -> list[Result]:
    info = gpu_info()
    if info is None:
        return [Result("gpu.present", "GPU", FAIL, "No NVIDIA GPU detected (nvidia-smi not found)",
                       fix="Install the NVIDIA driver. CUSS apps need an NVIDIA GPU; "
                           "AMD and Apple are not supported yet.")]
    vram_gb = info["vram_mb"] / 1024
    gpu = Result("gpu.present", "GPU", PASS, f"{info['name']}, {vram_gb:.0f} GB VRAM")
    if vram_gb < min_vram_gb:
        gpu.status = WARN
        gpu.fix = (f"Under {min_vram_gb} GB VRAM: use the low-VRAM presets, and expect large "
                   "video models to be slow or not fit.")
    driver = Result("gpu.driver", "Driver", PASS, f"NVIDIA driver {info['driver']}")
    return [gpu, driver]


def check_torch(cuda_extra_hint: str = "") -> list[Result]:
    """Import torch and confirm it is a CUDA build that can see the GPU.

    Slow (seconds) — the price of catching the classic silent failure: a CPU
    wheel from PyPI that imports fine and renders at a thousandth of the speed.
    """
    try:
        import torch
    except Exception as e:
        return [Result("torch.import", "PyTorch", FAIL, f"torch failed to import: {e}",
                       fix="Reinstall the environment (re-run the installer).")]
    cuda = torch.version.cuda
    if not cuda:
        return [Result("torch.cuda", "PyTorch", FAIL,
                       f"torch {torch.__version__} is the CPU-only build",
                       fix="Reinstall with a CUDA extra, e.g. `uv sync --extra cu132`."
                           + (f" {cuda_extra_hint}" if cuda_extra_hint else ""))]
    results = [Result("torch.build", "PyTorch", PASS, f"torch {torch.__version__} (CUDA {cuda})")]

    info = gpu_info()
    if info:
        need = _MIN_DRIVER.get(cuda.split(".")[0])
        major = _driver_major(info["driver"])
        if need and major is not None and major < need:
            results.append(Result(
                "gpu.driver_cuda", "Driver", FAIL,
                f"Driver {info['driver']} is too old for CUDA {cuda} (needs {need}+)",
                fix=f"Update the NVIDIA driver to {need} or newer"
                    + (f", or {cuda_extra_hint}" if cuda_extra_hint else ".")))

    if not torch.cuda.is_available():
        results.append(Result("torch.cuda", "PyTorch", FAIL,
                              "torch cannot see a CUDA device",
                              fix="Check the driver (nvidia-smi) and that no other process "
                                  "has the GPU in exclusive mode."))
    else:
        results.append(Result("torch.cuda", "PyTorch", PASS,
                              f"CUDA device: {torch.cuda.get_device_name(0)}"))
    return results


def _driver_major(driver: str) -> int | None:
    m = re.match(r"(\d+)", driver)
    return int(m.group(1)) if m else None


def check_tool(name: str, *, required: bool = True, fix: str | None = None) -> Result:
    from cuss import paths

    exe = paths.find_tool(name)
    layer = name
    if not exe:
        return Result(f"tool.{name}", layer, FAIL if required else WARN, f"{name} not found",
                      fix=fix or f"Install {name} or run setup to download it.")
    version = ""
    try:
        first = subprocess.run([exe, "-version"], capture_output=True, text=True,
                               timeout=10, check=False).stdout.splitlines()
        version = first[0] if first else ""
    except (OSError, subprocess.SubprocessError):
        pass
    m = re.search(r"version (\S+)", version)
    return Result(f"tool.{name}", layer, PASS,
                  f"{name} {m.group(1) if m else ''} ({exe})".replace("  ", " "))


def check_dir_writable(path: Path, rid: str, label: str, *, create: bool = False) -> Result:
    try:
        if create:
            path.mkdir(parents=True, exist_ok=True)
        if not path.is_dir():
            return Result(rid, "Paths", FAIL, f"{label} does not exist: {path}",
                          fix="Run setup, or point the setting at an existing folder.")
        probe = path / f".cuss-write-test-{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as e:
        return Result(rid, "Paths", FAIL, f"{label} is not writable: {path} ({e.strerror})",
                      fix="Fix the folder's permissions or choose another location.")
    return Result(rid, "Paths", PASS, f"{label}: {path}")


def check_disk_free(path: Path, rid: str, label: str, warn_gb: int = 50) -> Result:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError as e:
        return Result(rid, "Disk", WARN, f"Couldn't read free space for {label}: {e}")
    gb = free / 1024**3
    status = PASS if gb >= warn_gb else WARN
    return Result(rid, "Disk", status, f"{label}: {gb:.0f} GB free",
                  fix=None if status == PASS else
                  f"Models are 15–40 GB each; free up space or move {label} to a bigger drive.")


def check_port(port: int, label: str = "Backend port") -> Result:
    from cuss.serve import next_free_port, port_free

    if port_free(port):
        return Result("net.port", "Network", PASS, f"{label} {port} is free")
    alt = next_free_port(port + 1)
    return Result("net.port", "Network", WARN,
                  f"{label} {port} is in use (another copy running, or another app)",
                  fix=f"Stop the other process, or use --port {alt}" if alt else None)


def check_ollama(host: str, model: str | None = None) -> Result:
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=3) as resp:
            tags = json.load(resp)
    except Exception:
        return Result("svc.ollama", "Ollama", WARN, f"Ollama not reachable at {host}",
                      fix="Optional (prompt help, shot descriptions). Install from ollama.com "
                          "and start it, or set services.ollama_host in cuss.toml.")
    names = [m.get("name", "") for m in tags.get("models", [])]
    if model and not any(n.split(":")[0] == model.split(":")[0] for n in names):
        return Result("svc.ollama", "Ollama", WARN, f"Ollama is up but {model} isn't pulled",
                      fix=f"ollama pull {model}")
    return Result("svc.ollama", "Ollama", PASS, f"Ollama at {host} ({len(names)} models)")
