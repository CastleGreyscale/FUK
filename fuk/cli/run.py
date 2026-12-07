"""`fuk run` (users) and `fuk dev` (contributors).

run  The backend serves the built UI (fuk/ui/dist) on one port. No Node.
     With --json it prints one line per lifecycle event — {"event":"ready",
     "url":...} once /health answers — which is how the Tauri shell will know
     when to show its window.
dev  What start.sh did: backend + Vite dev server with hot reload.

The server still runs as a script (python fuk/ui/fuk_web_server.py) because it
uses bare `core.*` imports via sys.path; converting it to package imports is a
v0.2 job. A subprocess also gives the shell a clean process to supervise.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser

from cuss import cli
from cuss.serve import next_free_port, port_free

from fuk import paths
from fuk.cli.doctor import port as configured_port

SERVER = paths.UI_DIR / "fuk_web_server.py"
# The server exits with this when the UI's Restart button asks for a fresh
# process (fuk_web_server.restart_server); we start a new one on the same port.
RESTART_EXIT_CODE = 75


def register(sub) -> None:
    for name, helptext, func in (("run", "start FUK", cmd_run),
                                 ("dev", "backend + Vite dev server (hot reload)", cmd_dev)):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--port", type=int, help="backend port (default: cuss.toml or 8000)")
        p.add_argument("--lan", action="store_true",
                       help="listen on all interfaces. FUK has no login and can start pods "
                            "on your RunPod account: only on a network you trust")
        p.add_argument("--no-sage", action="store_true", help="disable SageAttention")
        p.add_argument("--attention", metavar="IMPL",
                       help="force DiffSynth's attention backend (e.g. torch)")
        if name == "run":
            p.add_argument("--no-browser", action="store_true", help="don't open a browser")
            p.add_argument("--json", action="store_true", help="lifecycle events as JSON lines")
        p.set_defaults(func=func)


def _event(args, event: str, **fields) -> None:
    if getattr(args, "json", False):
        print(json.dumps({"event": event, **fields}), flush=True)


def _preflight(args) -> int | None:
    """Exit code if FUK can't start, else None."""
    cfg = paths.CONFIG_DIR
    if not (cfg / "models.json").is_file() or not (cfg / "defaults.json").is_file():
        msg = f"No FUK config in {cfg}. Run `fuk setup` first."
        _event(args, "error", message=msg) if getattr(args, "json", False) else cli.fail(msg)
        return 1
    return None


def _server_env(args, port: int) -> dict:
    env = os.environ.copy()
    env["FUK_PORT"] = str(port)
    env["PYTHONUNBUFFERED"] = "1"
    # UTF-8 mode: the server reads models.json, tags etc. with plain open().
    # On Windows that defaults to cp1252, which turned "—" into "â€”" in the UI.
    env["PYTHONUTF8"] = "1"
    if args.lan:
        env["FUK_HOST"] = "0.0.0.0"
    if args.no_sage:
        env["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "torch"
    if args.attention:
        env["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = args.attention
    return env


def _pick_port(args) -> int | None:
    port = args.port or configured_port()
    if port_free(port):
        return port
    alt = next_free_port(port + 1)
    msg = (f"Port {port} is in use — is FUK already running? "
           + (f"Try `fuk {args.command} --port {alt}`." if alt else ""))
    _event(args, "error", message=msg) if getattr(args, "json", False) else cli.fail(msg)
    return None


def _wait_healthy(port: int, proc: subprocess.Popen, timeout: float = 600) -> bool:
    """Startup imports torch and DiffSynth: tens of seconds is normal."""
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _start_backend(args, port: int, *, serve_ui: bool) -> subprocess.Popen:
    env = _server_env(args, port)
    env["FUK_SERVE_UI"] = "1" if serve_ui else "0"
    # The server exits by itself if this process disappears without cleaning
    # up (SIGKILL, a crashed parent shell) — see _watch_parent in the server.
    env["FUK_PARENT_PID"] = str(os.getpid())
    kwargs = {}
    if sys.platform == "win32":
        # Own process group, so Ctrl+C in this console reaches us first and we
        # shut the server down in order rather than both dying at once.
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen([sys.executable, str(SERVER)], cwd=str(paths.REPO_DIR), env=env,
                            **kwargs)


def _wait_interruptibly(proc: subprocess.Popen) -> int:
    """proc.wait(), but Ctrl+C still gets through.

    On Windows a timeout-less wait blocks in WaitForSingleObject and Python
    can't deliver KeyboardInterrupt until it returns — so Ctrl+C in the
    `fuk run` window did nothing. Short timed waits give it a chance.
    """
    while True:
        try:
            return proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            continue


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def _install_stop_signals() -> None:
    """SIGTERM (how a supervisor such as the Tauri shell stops us) and, on
    Windows, Ctrl+Break (how a parent stops a console process group) take the
    same orderly path as Ctrl+C. Python's default for SIGBREAK is to exit on the
    spot, leaving the server running until its watchdog noticed. Main thread
    only, so it's called once per command rather than per server start."""
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _raise_interrupt)


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()


def cmd_run(args) -> int:
    if (rc := _preflight(args)) is not None:
        return rc
    if not (paths.DIST_DIR / "index.html").is_file():
        msg = ("The built UI is missing (fuk/ui/dist). Release installs include it; in a git "
               "checkout run `cd fuk/ui && bun run build`, or use `fuk dev`.")
        _event(args, "error", message=msg) if args.json else cli.fail(msg)
        return 1
    port = _pick_port(args)
    if port is None:
        return 1

    url = f"http://127.0.0.1:{port}"
    if not args.json:
        cli.step(f"Starting FUK on {url} (first start loads PyTorch; give it a moment)")
    _event(args, "starting", port=port)
    _install_stop_signals()
    proc = _start_backend(args, port, serve_ui=True)
    first = True
    try:
        while True:
            if not _wait_healthy(port, proc):
                _event(args, "error", message="backend exited during startup", code=proc.poll())
                if not args.json:
                    cli.fail("FUK stopped during startup — see the log above. `fuk doctor` "
                             "checks the usual causes.")
                _stop(proc)
                return 1
            _event(args, "ready", url=url, port=port, pid=proc.pid)
            if not args.json:
                cli.ok(f"FUK is running at {cli.style(url, 'bold')}  (Ctrl+C to stop)")
            if first and not args.no_browser:
                webbrowser.open(url)
            first = False
            code = _wait_interruptibly(proc)
            if code != RESTART_EXIT_CODE:
                return code
            # The UI's Restart button: a fresh server on the same port. The
            # page polls until it answers, then reloads.
            _event(args, "restarting", port=port)
            if not args.json:
                cli.step("Restarting FUK")
            proc = _start_backend(args, port, serve_ui=True)
    except KeyboardInterrupt:
        return 0
    finally:
        _stop(proc)
        _event(args, "stopped")


def cmd_dev(args) -> int:
    if (rc := _preflight(args)) is not None:
        return rc
    port = _pick_port(args)
    if port is None:
        return 1
    runner = shutil.which("bun") or shutil.which("npm")
    if not runner:
        cli.fail("`fuk dev` needs bun (or npm) for the Vite dev server. `fuk run` doesn't.")
        return 1
    if not (paths.UI_DIR / "node_modules").is_dir():
        cli.step("Installing frontend packages")
        subprocess.run([runner, "install"], cwd=paths.UI_DIR, check=True)

    _install_stop_signals()
    state = {"backend": _start_backend(args, port, serve_ui=False), "stopping": False}

    def keep_backend() -> None:
        """Vite holds the main thread, so a watcher starts a fresh backend when
        the UI's Restart button asks for one."""
        while not state["stopping"]:
            if state["backend"].wait() != RESTART_EXIT_CODE or state["stopping"]:
                return
            cli.step("Restarting the backend")
            state["backend"] = _start_backend(args, port, serve_ui=False)

    try:
        cli.step(f"Waiting for the backend on :{port}")
        if not _wait_healthy(port, state["backend"]):
            cli.fail("Backend stopped during startup — see the log above.")
            return 1
        import threading

        threading.Thread(target=keep_backend, name="backend-restarts", daemon=True).start()
        cli.ok("Backend up; starting Vite on http://127.0.0.1:3000")
        vite_cmd = [runner, "run", "dev"] + (["--", "--host"] if args.lan else [])
        env = os.environ.copy()
        env["FUK_PORT"] = str(port)  # vite.config.js proxies /api here
        return subprocess.call(vite_cmd, cwd=paths.UI_DIR, env=env)
    except KeyboardInterrupt:
        return 0
    finally:
        state["stopping"] = True
        _stop(state["backend"])
