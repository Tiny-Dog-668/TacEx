"""Small cached reads of TensorBoard and bounded console tails; never use GPU."""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import re
import statistics
import time

STEP = re.compile(r"\[PAPER\] step=(\d+)/(\d+)\s+(.*)")
PAIR = re.compile(r"([a-z_]+)=([\d.eE+%-]+)")
RUN = re.compile(r"\[PAPER\] task=(\S+) start=\d+ target=\d+ run=(.+?) headless=")
GPU_FATAL = re.compile(
    r"(?:PhysX error:.*(?:fail to launch|failed!\s*700)|"
    r"Cuda context manager error|CUDA error[^\r\n]*(?:illegal memory access|cudaErrorIllegalAddress)|"
    r"torch\.OutOfMemoryError:|CUDA out of memory)", re.IGNORECASE)


def fatal_gpu_error(text):
    """Only explicit fatal GPU diagnostics; ordinary Kit warnings are harmless here."""
    for line in text.replace("\r", "\n").splitlines():
        match = GPU_FATAL.search(line)
        if match:
            return "GPU仿真故障：" + match[0][:500]
    return None


def tail(path, limit=24000):
    if not path:
        return ""
    try:
        with Path(path).open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - limit))
            return stream.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return ""


def rate_eta(samples, target):
    # Samples are (actual event wall-time, actual policy step). Initialization
    # time and repeated HTTP polls must not become fake progress observations.
    rates = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(samples, samples[1:])
             if b[0] > a[0] and b[1] > a[1]]
    if not rates:
        return None, None
    rate = statistics.median(rates[-12:])
    return rate, max(0, target - samples[-1][1]) / rate


class Metrics:
    def __init__(self):
        self.cache = {}
        self.readers = {}
        self.console_samples = {}

    def read(self, job):
        key = job["id"]
        now = time.time()
        if key in self.cache and now - self.cache[key][0] < 8:
            return dict(self.cache[key][1])
        result, samples = {}, []
        run = Path(job["run_dir"]) if job.get("run_dir") else None
        if run and run.is_dir():
            events = sorted(run.rglob("events.out.tfevents.*"))
            if events:
                try:
                    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
                    signature = tuple(str(p) for p in events)
                    previous = self.readers.get(key)
                    if previous is None or previous[0] != signature:
                        previous = (signature, [EventAccumulator(str(p), size_guidance={"scalars": 120}) for p in events])
                        self.readers[key] = previous
                    values = {}
                    for reader in previous[1]:
                        reader.Reload()
                        for tag in reader.Tags().get("scalars", []):
                            points = reader.Scalars(tag)
                            if points:
                                if tag not in values or points[-1].wall_time > values[tag][-1].wall_time:
                                    values[tag] = points
                    points = max(values.values(), key=lambda p: (p[-1].step, p[-1].wall_time), default=[])
                    if points:
                        result.update(step=points[-1].step, updated_at=points[-1].wall_time)
                        samples = [(p.wall_time, p.step) for p in points]
                    for tag, field in (("Info / success_rate_cumulative", "success_cumulative"),
                                       ("Info / reward/reach", "reach"), ("Info / reward/lift", "lift")):
                        if tag in values:
                            result[field] = values[tag][-1].value
                except (ImportError, OSError, ValueError, RuntimeError) as exc:
                    result["metrics_note"] = f"TensorBoard 暂不可读：{exc}"
        text = tail(job.get("log_path"))
        matches = list(STEP.finditer(text))
        if matches:
            match = matches[-1]
            step = int(match[1])
            if step >= result.get("step", 0):
                result["step"] = step
                pairs = dict(PAIR.findall(match[3]))
                for name in ("reward_mean", "reach", "lift", "success_rate"):
                    if name in pairs:
                        field = "success_window" if name == "success_rate" else name
                        result[field] = float(pairs[name].rstrip("%")) / (100 if name == "success_rate" else 1)
                # Timestamp new steps only; file mtime may change on shutdown.
                history = self.console_samples.setdefault(key, deque(maxlen=16))
                if not history or step > history[-1][1]:
                    history.append((now, step))
                result["updated_at"] = history[-1][0]
                if len(history) > 1:
                    samples = list(history)
        rate, eta = rate_eta(samples, job["config"]["timesteps"])
        result.update(rate=rate, eta_seconds=eta)
        # NaN rewards must not break the JSON API while diagnosing a bad run.
        for field, value in list(result.items()):
            if isinstance(value, float) and not math.isfinite(value):
                result[field] = None
                result["metrics_note"] = "日志出现非有限数值，请查看训练日志。"
        self.cache[key] = (now, result)
        return dict(result)
