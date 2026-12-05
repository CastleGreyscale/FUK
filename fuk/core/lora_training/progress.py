"""
Whole-run progress for DiffSynth training.

DiffSynth draws a fresh tqdm bar per epoch with no loss and no overall
estimate. It can, however, append every step's loss to loss.csv
(--enable_csv_log), which is enough to rebuild both: the overall ETA from how
fast rows arrive, and a running average loss from the rows themselves.

Copied unchanged in substance from ~/ai/training/lora_backends/progress.py.
Stdlib only.
"""

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

# A later epoch whose mean loss sits this far above the best epoch so far is
# worth a look. Flow-matching loss is noisy step to step -- every step trains at
# a randomly drawn noise level -- but a mean over a whole epoch is steady to a
# few percent, so 15% is clear of that noise.
RISE_WARN_RATIO = 1.15

# ...or this many epochs in a row, each worse than the one before.
RISE_WARN_STREAK = 3

# Steps to time before giving the first whole-run estimate. The first few steps
# run slow while CUDA warms up, so an estimate from step 1 would overshoot.
EARLY_ESTIMATE_STEPS = 10


@dataclass
class ProgressSpec:
    """What a backend tells the watcher about the run it is about to start."""

    loss_csv: Path                      # where the trainer appends step,key,value rows
    epochs: int
    steps_per_epoch: int
    #: checkpoint written at the end of epoch k, formatted with index=k-1
    #: (DiffSynth numbers epochs from 0). None when checkpoints are by step.
    epoch_file: Optional[str] = "epoch-{index}"


def format_duration(seconds) -> str:
    seconds = int(max(0, seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def rotate_loss_log(path) -> Optional[Path]:
    """Move a previous run's loss.csv aside before a new run starts.

    DiffSynth's CSV logger appends, and its step counter restarts at 1, so a
    second run into the same folder would interleave two runs in one file.
    """
    path = Path(path)
    if not path.exists():
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(path.stat().st_mtime))
    target = path.with_name(f"{path.stem}-{stamp}{path.suffix}")
    path.rename(target)
    return target


class LossLog:
    """Reads loss.csv incrementally while the trainer appends to it."""

    def __init__(self, path):
        self.path = Path(path)
        self._offset = 0
        self._partial = b""

    def read_new(self) -> List[Tuple[int, float]]:
        try:
            with open(self.path, "rb") as f:
                f.seek(self._offset)
                chunk = f.read()
        except FileNotFoundError:
            return []  # the logger creates it on the first step
        self._offset += len(chunk)

        data = self._partial + chunk
        lines = data.split(b"\n")
        # A row the trainer is still writing has no newline yet; keep it back.
        self._partial = lines.pop()

        rows = []
        for raw in lines:
            parts = raw.decode("utf-8", "replace").strip().split(",")
            if len(parts) != 3 or parts[1] != "loss":
                continue  # header, or a key other than loss
            try:
                rows.append((int(parts[0]), float(parts[2])))
            except ValueError:
                continue
        return rows


@dataclass
class Event:
    kind: str       # "estimate" | "epoch" | "warning"
    text: str


class TrainingProgress:
    """Turns (step, loss) rows into the numbers musubi used to print."""

    def __init__(self, spec: ProgressSpec):
        self.spec = spec
        self.epochs = max(1, int(spec.epochs))
        self.steps_per_epoch = max(1, int(spec.steps_per_epoch))
        self.total_steps = self.epochs * self.steps_per_epoch

        self.step = 0
        self.last_loss = None
        # musubi's avr_loss is the mean over the last epoch's worth of steps.
        self._window = deque(maxlen=self.steps_per_epoch)
        self._epoch_losses = []
        self.epoch_means: List[float] = []

        self._t0 = None             # arrival time of the first row we timed from
        self._step0 = None
        self._t_last = None
        self._estimated = False
        self._nonfinite_warned = False

    # -- derived numbers ----------------------------------------------------

    @property
    def avg_loss(self) -> Optional[float]:
        return sum(self._window) / len(self._window) if self._window else None

    @property
    def epoch(self) -> int:
        """1-based epoch the trainer is currently in."""
        return min(self.epochs, self.step // self.steps_per_epoch + 1)

    @property
    def seconds_per_step(self) -> Optional[float]:
        if self._t0 is None or self._step0 is None or self.step <= self._step0:
            return None
        if self._t_last <= self._t0:
            return None   # rows that arrived together (a replay) carry no timing
        # Measured over every step since the first, so the checkpoint save at
        # each epoch end is folded into the rate rather than ignored.
        return (self._t_last - self._t0) / (self.step - self._step0)

    @property
    def eta_seconds(self) -> Optional[float]:
        rate = self.seconds_per_step
        if rate is None:
            return None
        return max(0, self.total_steps - self.step) * rate

    def _finish_clock(self, eta) -> str:
        return time.strftime("%H:%M", time.localtime(time.time() + eta))

    def checkpoint_name(self, epoch: int) -> Optional[str]:
        if not self.spec.epoch_file:
            return None
        return self.spec.epoch_file.format(index=epoch - 1)

    def detail(self) -> str:
        """One-line status for the training panel."""
        parts = [f"Epoch {self.epoch}/{self.epochs}",
                 f"step {self.step}/{self.total_steps}"]
        rate = self.seconds_per_step
        if rate is not None:
            parts.append(f"{rate:.2f} s/it")
            parts.append(f"~{format_duration(self.eta_seconds)} left")
        if self.avg_loss is not None:
            parts.append(f"loss {self.avg_loss:.4f}")
        return " · ".join(parts)

    def rebaseline(self):
        """Forget the timing origin; the next row starts a fresh rate estimate."""
        self._t0 = None
        self._step0 = None

    # -- feeding rows -------------------------------------------------------

    def add(self, rows: List[Tuple[int, float]], now: float) -> Tuple[List[Event], List[Tuple[int, float]]]:
        """Take newly read rows. Returns (events, [(step, smoothed loss)])."""
        events, points = [], []
        for step, loss in rows:
            if self._t0 is None:
                self._t0, self._step0 = now, step
            self.step = step
            self._t_last = now
            self.last_loss = loss

            if math.isfinite(loss):
                self._window.append(loss)
                points.append((step, round(self.avg_loss, 6)))
            elif not self._nonfinite_warned:
                self._nonfinite_warned = True
                events.append(Event("warning",
                    f"loss is {loss} at step {step}. Training has diverged and every "
                    f"checkpoint from here on is likely broken -- stop the run and "
                    f"lower learning_rate."))
            self._epoch_losses.append(loss)

            if not self._estimated and self._step0 is not None and step - self._step0 >= EARLY_ESTIMATE_STEPS:
                self._estimated = True
                events.append(self._estimate_event())

            if step % self.steps_per_epoch == 0:
                events.extend(self._close_epoch(step // self.steps_per_epoch))
        return events, points

    def _estimate_event(self) -> Event:
        rate, eta = self.seconds_per_step, self.eta_seconds
        return Event("estimate",
            f"{rate:.2f} s/it over the first {self.step - self._step0} steps -> "
            f"{self.total_steps} steps ({self.epochs} epochs x {self.steps_per_epoch}) "
            f"needs about {format_duration(eta)} more, done ~{self._finish_clock(eta)}")

    def _close_epoch(self, epoch: int) -> List[Event]:
        losses, self._epoch_losses = self._epoch_losses, []
        finite = [l for l in losses if math.isfinite(l)]
        mean = sum(finite) / len(finite) if len(finite) == len(losses) and finite else float("nan")
        previous = list(self.epoch_means)
        self.epoch_means.append(mean)

        text = f"epoch {epoch}/{self.epochs} · mean loss {mean:.4f}"
        if previous and math.isfinite(previous[-1]) and math.isfinite(mean) and previous[-1]:
            change = (mean - previous[-1]) / previous[-1]
            text += f" ({'▲' if change > 0 else '▼'}{abs(change) * 100:.1f}%)"
        rate = self.seconds_per_step
        if rate is not None:
            text += f" · {rate:.2f} s/it"
            if epoch < self.epochs:
                eta = self.eta_seconds
                text += f" · ~{format_duration(eta)} left, done ~{self._finish_clock(eta)}"
        events = [Event("epoch", text)]

        finite_prev = [(m, i + 1) for i, m in enumerate(previous) if math.isfinite(m)]
        if finite_prev and math.isfinite(mean):
            best, best_epoch = min(finite_prev)
            if mean > best * RISE_WARN_RATIO:
                events.append(Event("warning",
                    f"epoch {epoch} mean loss {mean:.4f} is "
                    f"{(mean / best - 1) * 100:.0f}% above the best so far "
                    f"(epoch {best_epoch}, {best:.4f}). If it keeps climbing, the run "
                    f"is going wrong; compare against the earlier checkpoints."))

        recent = self.epoch_means[-(RISE_WARN_STREAK + 1):]
        if (len(recent) == RISE_WARN_STREAK + 1 and all(map(math.isfinite, recent))
                and all(b > a for a, b in zip(recent, recent[1:]))):
            events.append(Event("warning",
                f"mean loss has risen {RISE_WARN_STREAK} epochs running "
                f"({' -> '.join(f'{m:.4f}' for m in recent)})."))
        return events

    # -- end of run ---------------------------------------------------------

    def summary_lines(self) -> List[str]:
        if not self.epoch_means:
            return []
        finite = [(m, i + 1) for i, m in enumerate(self.epoch_means) if math.isfinite(m)]
        lowest = min(finite)[1] if finite else None
        lines = ["Per-epoch mean loss:"]
        for i, mean in enumerate(self.epoch_means):
            epoch = i + 1
            name = self.checkpoint_name(epoch)
            line = f"  epoch {epoch:>3}  {mean:.4f}"
            if i and math.isfinite(mean) and math.isfinite(self.epoch_means[i - 1]) and self.epoch_means[i - 1]:
                change = (mean - self.epoch_means[i - 1]) / self.epoch_means[i - 1]
                line += f"  {'▲' if change > 0 else '▼'}{abs(change) * 100:4.1f}%"
            else:
                line += " " * 8
            if name:
                line += f"  {name}.safetensors"
            if epoch == lowest:
                line += "  <- lowest"
            lines.append(line)
        lines.append("Lowest loss is not the same as best looking -- compare epochs in the Image tab.")
        return lines


class ProgressWatcher:
    """Polls loss.csv on a background thread and reports what it finds.

    on_event(Event) gets the estimate, per-epoch and warning lines.
    on_update(progress, points) gets every batch of new rows, for live displays.
    """

    def __init__(self, spec: ProgressSpec,
                 on_event: Callable[[Event], None],
                 on_update: Optional[Callable[["TrainingProgress", list], None]] = None,
                 interval: float = 2.0):
        self.spec = spec
        self.progress = TrainingProgress(spec)
        self.on_event = on_event
        self.on_update = on_update
        self.interval = interval
        self.rotated: Optional[Path] = None
        self._log = LossLog(spec.loss_csv)
        self._stop = threading.Event()
        self._thread = None

    def start(self, rotate: bool = True):
        """Move any previous loss.csv aside, then begin polling.

        rotate=False reattaches to a run already in progress (after a server
        restart): the existing rows are replayed into the curve, then the
        timing baseline is reset so the ETA is measured only from rows that
        arrive live -- replayed rows all "arrive" at once and would otherwise
        read as an impossibly fast rate.
        """
        if rotate:
            self.rotated = rotate_loss_log(self.spec.loss_csv)
        else:
            self.poll()
            self.progress.rebaseline()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.poll()  # whatever landed between the last poll and exit

    def _run(self):
        while not self._stop.wait(self.interval):
            self.poll()

    def poll(self):
        rows = self._log.read_new()
        if not rows:
            return
        events, points = self.progress.add(rows, time.monotonic())
        for event in events:
            self.on_event(event)
        if self.on_update is not None:
            self.on_update(self.progress, points)


_CLI_PREFIX = {"estimate": "⏱ ", "epoch": "──", "warning": "⚠️ "}


def print_event(event: Event):
    """Terminal output. Leads with a newline so it clears tqdm's bar line."""
    print(f"\n{_CLI_PREFIX.get(event.kind, '')} {event.text}", flush=True)
