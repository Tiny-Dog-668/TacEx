"""Read-only, protocol-separated ranking of complete paper evaluations."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import threading
import time
import csv

from .catalog import bootstrap


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def integer(value):
    if isinstance(value, bool) or int(value) != float(value):
        raise ValueError("整数指标不合法")
    return int(value)


class Leaderboard:
    def __init__(self, repo, *, grid_provider=None):
        self.repo = Path(repo).resolve()
        self.root = self.repo / "logs/paper_grasping"
        self.grid_provider = grid_provider or (
            lambda version: bootstrap(self.repo).offline_module("protocol").evaluation_grid(version))
        self.lock = threading.Lock()
        self.cached = None
        self.timing_cache = {}

    def _local(self, value):
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (self.repo / path).resolve()

    def _evaluation(self, path):
        summary = read_json(path)
        if summary.get("complete") is not True:
            return None, "未完成或汇总文件"
        if summary.get("action_source", "policy") != "policy" or summary.get("replay"):
            return None, "动作回放"
        task, spec = summary["task_id"], summary["spec"]
        if not isinstance(task, str) or not isinstance(spec, dict):
            raise ValueError("任务信息缺失")
        expected_grid = {i: (x, y) for i, x, y in self.grid_provider(integer(spec["reward_version"]))}
        rounds = integer(summary["rounds"])
        if rounds < 1:
            raise ValueError("评测轮数不合法")
        trials, successes = integer(summary["trials"]), integer(summary["successes"])
        if trials != len(expected_grid) * rounds or not 0 <= successes <= trials:
            raise ValueError("评测点数或成功数不完整")
        if not math.isclose(float(summary["success_rate"]), successes / trials, abs_tol=1e-10):
            raise ValueError("汇总成功率与计数不一致")
        schedule = read_json(path.parent / "schedule.json")
        if len(schedule) != trials:
            raise ValueError("评测调度不完整")
        if summary.get("schedule_sha256") and digest(schedule) != summary["schedule_sha256"]:
            raise ValueError("评测调度哈希不一致")
        expected = {integer(row["trial_index"]): row for row in schedule}
        if len(expected) != trials:
            raise ValueError("调度序号重复")
        with (path.parent / "trials.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        seen, positions, observed_successes = set(), set(), 0
        for row in rows:
            index = integer(row["trial_index"])
            if index in seen or index not in expected:
                raise ValueError("评测序号重复或缺失")
            seen.add(index)
            trial = expected[index]
            for key in ("round_index", "grid_index", "reset_seed"):
                if integer(row[key]) != integer(trial[key]):
                    raise ValueError("评测记录与调度不一致")
            grid_index, round_index = integer(row["grid_index"]), integer(row["round_index"])
            if grid_index not in expected_grid or not 0 <= round_index < rounds:
                raise ValueError("评测位置或轮次不合法")
            pair = (round_index, grid_index)
            if pair in positions:
                raise ValueError("评测位置重复")
            positions.add(pair)
            for key, coordinate in zip(("x", "y"), expected_grid[grid_index]):
                value = float(row[key])
                if not math.isfinite(value) or abs(value - coordinate) > 1e-6 or abs(value - float(trial[key])) > 1e-6:
                    raise ValueError("评测位置与网格不一致")
            success = integer(row["success"])
            if success not in (0, 1):
                raise ValueError("成功标志不合法")
            observed_successes += success
        if len(seen) != trials or observed_successes != successes:
            raise ValueError("逐回合记录与汇总不一致")
        checkpoint_hash = summary["checkpoint_sha256"]
        if not isinstance(checkpoint_hash, str) or len(checkpoint_hash) != 64:
            raise ValueError("缺少权重身份哈希")
        int(checkpoint_hash, 16)
        checkpoint = self._local(summary["checkpoint"])
        train_run = checkpoint.parent.parent
        manifest_path = train_run / "params/manifest.json"
        manifest = read_json(manifest_path) if manifest_path.is_file() else None
        training_seed = integer(summary["training_seed"])
        if manifest and (manifest.get("task_id") != task or manifest.get("seed") != training_seed
                         or manifest.get("spec") != spec):
            raise ValueError("训练清单与评测身份不一致")
        # Each comparison scope has identical evaluation conditions. Vision
        # profile is explicit even when Full/Downsample32 share scene hashes.
        protocol = dict(object=spec["object_name"], vision=spec.get("vision", "Full"),
                        reward_version=spec["reward_version"], grid_points=len(expected_grid),
                        eval_seed=integer(summary["seed"]), num_envs=integer(summary["num_envs"]),
                        scene_hash=summary["scene_hash"], reward_protocol=summary.get("reward_protocol"),
                        success_definition=summary.get("success_definition"),
                        action_scales=summary.get("action_scales"), control_dt_s=summary.get("control_dt_s"),
                        deterministic=summary.get("deterministic"),
                        schedule=[{k: trial[k] for k in ("grid_index", "reset_seed", "x", "y")}
                                  for trial in schedule[:len(expected_grid)]])
        # Round count is a separate grouping dimension: a five-round process
        # must not be presented as five independent evaluation launches.
        protocol["rounds"] = rounds
        scope = digest(protocol)
        protocol.pop("schedule")
        protocol["id"] = scope
        protocol["label"] = (f"{protocol['object']} · {protocol['vision']} · v{protocol['reward_version'] - 1}"
                             f" · {protocol['grid_points']}点 · {protocol['num_envs']}环境"
                             f" · 评测seed {protocol['eval_seed']} · {rounds}轮/进程")
        return dict(task_id=task, training_seed=training_seed, spec=spec, checkpoint=str(checkpoint),
                    checkpoint_sha256=checkpoint_hash, train_run=str(train_run),
                    training_budget=manifest.get("timesteps") if manifest else None,
                    training_num_envs=manifest.get("num_envs") if manifest else None,
                    encoder_sha256=summary.get("encoder_sha256"),
                    predictor_sha256=summary.get("predictor_sha256"),
                    evaluation_dir=str(path.parent), summary_path=str(path),
                    evaluated_at=path.stat().st_mtime, trials=trials, successes=successes,
                    success_rate=successes / trials, protocol=protocol), None

    def _timing(self, train_run, jobs):
        matching = [j for j in jobs if j.get("run_dir") and self._local(j["run_dir"]) == Path(train_run)]
        if matching:
            job = matching[-1]
            if job.get("started_at") and job.get("finished_at"):
                return dict(started_at=job["started_at"], duration_seconds=max(0, job["finished_at"] - job["started_at"]),
                            source="queue", approximate=False, note="队列进程启动至结束（含初始化和收尾校验）")
        files = sorted(Path(train_run).rglob("events.out.tfevents.*")) if Path(train_run).is_dir() else []
        signature = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
        if train_run in self.timing_cache and self.timing_cache[train_run][0] == signature:
            return dict(self.timing_cache[train_run][1])
        start = finish = None
        try:
            if files:
                from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
            for path in files:
                # Includes the file header created before training, and the
                # last event. This is a log window, not exact process runtime.
                for event in EventFileLoader(str(path)).Load():
                    value = event.wall_time
                    if math.isfinite(value) and value > 0:
                        start = value if start is None else min(start, value)
                        finish = value if finish is None else max(finish, value)
        except (ImportError, OSError, ValueError, RuntimeError):
            start = finish = None
        result = dict(started_at=start, duration_seconds=finish - start if start is not None else None,
                      source="tensorboard" if start is not None else "unknown", approximate=True,
                      note="TensorBoard首末事件时间窗口，近似训练耗时" if start is not None else "没有可用的训练时间记录")
        self.timing_cache[train_run] = (signature, result)
        return dict(result)

    def snapshot(self, jobs=(), *, force=False):
        with self.lock:
            if self.cached and not force and time.time() - self.cached["scanned_at"] < 25:
                return self.cached
            groups, protocols = defaultdict(list), {}
            skipped, errors = Counter(), []
            for path in sorted((self.root / "evaluation").glob("*/*/summary.json")):
                try:
                    evaluation, reason = self._evaluation(path)
                    if evaluation is None:
                        skipped[reason] += 1
                        continue
                    scope = evaluation["protocol"]["id"]
                    protocols[scope] = evaluation["protocol"]
                    groups[(evaluation["task_id"], evaluation["checkpoint_sha256"], scope)].append(evaluation)
                except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
                    skipped["记录不完整或校验不通过"] += 1
                    errors.append(dict(path=str(path), reason=str(exc)))
            records = []
            for (task, checkpoint_hash, scope), evaluations in groups.items():
                first = evaluations[0]
                if len({e["training_seed"] for e in evaluations}) != 1:
                    skipped["权重训练种子冲突"] += len(evaluations)
                    continue
                rates = [e["success_rate"] for e in evaluations]
                records.append(dict(id=digest([task, checkpoint_hash, scope]), task_id=task,
                    method=first["spec"].get("policy_variant", "default"),
                    training_seed=first["training_seed"], training_budget=first["training_budget"],
                    training_num_envs=first["training_num_envs"], train_run=first["train_run"],
                    checkpoint=first["checkpoint"], checkpoint_sha256=checkpoint_hash,
                    encoder_sha256=first["encoder_sha256"], predictor_sha256=first["predictor_sha256"],
                    timing=self._timing(first["train_run"], jobs), protocol_id=scope,
                    evaluation_count=len(evaluations), mean_success_rate=statistics.mean(rates),
                    std_success_rate=statistics.stdev(rates) if len(rates) > 1 else None,
                    min_success_rate=min(rates), max_success_rate=max(rates),
                    total_successes=sum(e["successes"] for e in evaluations),
                    total_trials=sum(e["trials"] for e in evaluations),
                    latest_evaluation_at=max(e["evaluated_at"] for e in evaluations),
                    evaluations=[{k: e[k] for k in ("evaluation_dir", "summary_path", "evaluated_at", "trials", "successes", "success_rate")}
                                 for e in sorted(evaluations, key=lambda e: e["evaluated_at"]) ]))
            records.sort(key=lambda r: (-r["mean_success_rate"], -r["evaluation_count"], r["task_id"]))
            options = sorted(protocols.values(), key=lambda p: (
                not (p["object"] == "Cuboid" and p["vision"] == "Downsample32" and p["reward_version"] == 4 and p["num_envs"] == 128 and p["eval_seed"] == 42 and p["rounds"] == 1), p["label"]))
            self.cached = dict(records=records, protocols=options, scanned_at=time.time(),
                               valid_evaluations=sum(r["evaluation_count"] for r in records),
                               skipped=dict(skipped), errors=errors)
            return self.cached
