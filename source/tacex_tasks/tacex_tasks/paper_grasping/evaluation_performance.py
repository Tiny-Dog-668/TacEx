"""Evaluation-only reuse of invariants and batched terminal snapshots.

No changes to lane scheduling, physics/render steps, sensor updates or inference.
"""

from contextlib import contextmanager
from functools import wraps
from time import perf_counter

import torch

from .protocol import SENSORS


def configure_evaluation_performance(base, enabled=True):
    if not base.cfg.evaluation:
        raise ValueError("Evaluation optimizations require an evaluation environment")
    base._batch_evaluation_results = bool(enabled)
    base._evaluation_optimizations = bool(enabled)
    cached_sensors = []
    for name in SENSORS:
        sensor = getattr(base, f"gsmini_{name}", None)
        simulator = getattr(sensor, "optical_simulator", None)
        if simulator is not None and hasattr(simulator, "enable_evaluation_cache"):
            simulator.enable_evaluation_cache(enabled)
            if enabled:
                cached_sensors.append(name)
    return dict(enabled=bool(enabled), batched_terminal_snapshots=bool(enabled),
                skip_identity_rgb_resize=bool(enabled),
                taxim_cached_sensors=cached_sensors,
                unchanged="schedule, lane assignment, physics, rendering, sensor frequency, policy RNG and inputs")


def collect_evaluation_completions(base):
    """One [D,9] GPU->CPU copy, where D is this transition's done count.

    Float64 packing preserves float32/float64 measurements and the small integer
    IDs, flags and episode counters exactly. Coordinates remain environment-local
    as in the original terminal snapshot; no state is read after automatic reset.
    """
    ids = base.reset_buf.nonzero().flatten()
    count = ids.numel()
    if not count:
        return 0, 0, []
    collision = base._last_collision if base.terminal_success else base.reset_terminated
    fields = (ids, base.episode.success[ids], base.reset_terminated[ids],
              base.reset_time_outs[ids], base.episode_length_buf[ids],
              base.episode.max_height[ids], base._first_contact_step[ids],
              base._path_length[ids], collision[ids])
    packed = torch.stack([field.to(torch.float64) for field in fields], dim=-1).cpu().tolist()
    rows, successes = [], 0
    for values in packed:
        env_id, success, terminated, truncated, steps = map(int, values[:5])
        successes += success
        trial = base._trials[env_id]
        if trial is not None:
            reason = ("collision" if values[8] else "success" if success else "timeout"
                      ) if base.terminal_success else ("collision" if terminated else "timeout")
            rows.append({**trial, "env_id": env_id, "success": success,
                         "terminated": terminated, "truncated": truncated,
                         "episode_steps": steps, "max_height": values[5],
                         "first_contact_step": int(values[6]),
                         "tcp_path_length_m": values[7], "termination_reason": reason})
    return count, successes, rows


class EvaluationTimer:
    """Optional synchronized stage timing; ordinary evaluation has no extra syncs."""

    def __init__(self, device, detailed=False):
        self.device = torch.device(device)
        self.detailed = detailed
        self.stages = {}
        self._original_methods = []
        self._sync()
        self.started = perf_counter()

    def _sync(self):
        if self.detailed and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def stage(self, name):
        if not self.detailed:
            yield
            return
        self._sync()
        started = perf_counter()
        try:
            yield
        finally:
            self._sync()
            entry = self.stages.setdefault(name, {"seconds": 0., "calls": 0})
            entry["seconds"] += perf_counter() - started
            entry["calls"] += 1

    def instrument(self, base):
        """Install inclusive, diagnostic-only timers; ordinary runs are untouched."""
        if not self.detailed:
            return

        def attach(owner, method, stage):
            if not hasattr(owner, method):
                return
            original = getattr(owner, method)
            had_own = method in owner.__dict__

            @wraps(original)
            def measured(*args, **kwargs):
                with self.stage(stage):
                    return original(*args, **kwargs)

            self._original_methods.append((owner, method, original, had_own))
            setattr(owner, method, measured)

        for method in ("step", "render", "forward"):
            attach(base.sim, method, "simulation/" + method)
        for method in ("_apply_action", "_get_rewards", "_reset_idx", "_get_observations"):
            attach(base, method, "environment/" + method.removeprefix("_"))
        attach(base.encoders, "forward", "perception/encoders")
        for name in SENSORS:
            sensor = getattr(base, f"gsmini_{name}", None)
            simulator = getattr(sensor, "optical_simulator", None)
            if simulator is not None:
                attach(simulator, "optical_simulation", "perception/taxim_update")
                attach(simulator, "reset_optical_simulation", "perception/taxim_reset")

    def close(self):
        for owner, method, original, had_own in reversed(self._original_methods):
            if had_own:
                setattr(owner, method, original)
            else:
                delattr(owner, method)
        self._original_methods.clear()

    def finish(self, vector_steps, rows, num_envs):
        self._sync()
        elapsed = perf_counter() - self.started
        trial_steps = sum(row["episode_steps"] for row in rows)
        return dict(loop_wall_seconds=elapsed, vector_steps=vector_steps,
                    vector_steps_per_second=vector_steps / elapsed if elapsed else None,
                    completed_trial_steps=trial_steps,
                    useful_lane_fraction=trial_steps / (vector_steps * num_envs) if vector_steps else None,
                    synchronized_stage_timing=self.detailed, stages=self.stages,
                    stage_accounting="inclusive; nested stages overlap and must not be summed",
                    scope="post-warmup evaluation loop; excludes startup and final aggregation")
