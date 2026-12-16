"""Read-only inventory of final Paper checkpoints without a complete grid result."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shlex
import threading
import time

from .leaderboard import digest, integer, read_json
from .catalog import bootstrap


def checkpoint_identity(path):
    # Map large policy/optimizer tensors on CPU; inspect only embedded metadata.
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    identity = payload["paper_manifest"]
    return int(identity["completed_steps"].item()), bytes(identity["digest"].tolist()).hex()


class PendingEvaluations:
    def __init__(self, catalog, leaderboard, *, inspector=checkpoint_identity, source_verifier=None):
        self.catalog, self.board = catalog, leaderboard
        self.repo = catalog.repo
        self.inspector = inspector
        self.source_verifier = (source_verifier if source_verifier is not None else
                                bootstrap(self.repo).offline_module("artifacts").verify_code)
        self.lock = threading.Lock()
        self.cached = None
        self.cached_all = None
        self.weights = {}

    def _weight(self, path):
        stat = path.stat()
        signature = (str(path), stat.st_size, stat.st_mtime_ns)
        if signature not in self.weights:
            steps, identity = self.inspector(path)
            sha = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(chunk)
            if path.stat().st_mtime_ns != stat.st_mtime_ns or path.stat().st_size != stat.st_size:
                raise ValueError("权重仍在写入，请稍后刷新")
            self.weights[signature] = (steps, identity, sha.hexdigest())
        return self.weights[signature]

    def _grid(self, manifest):
        spec = manifest["spec"]
        expected = len(self.catalog.protocol.evaluation_grid(spec["reward_version"]))
        for metadata in sorted((self.repo / "logs/paper_grasping/occlusion").rglob(f"grid{expected}.json")):
            try:
                info = read_json(metadata)
                csv = metadata.with_suffix(".csv")
                if (info.get("scene_hash") == manifest["scene_hash"]
                        and info.get("object_name") == spec["object_name"]
                        and info.get("kind") == f"grid{expected}"
                        and csv.is_file()
                        and self.catalog._sha256(csv) == info.get("csv_sha256")):
                    return csv
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return None

    def snapshot(self, jobs=(), *, force=False, include_evaluated=False):
        with self.lock:
            cached = self.cached_all if include_evaluated else self.cached
            if cached and not force and time.time() - cached["scanned_at"] < 25:
                return cached
            ranking = self.board.snapshot(jobs, force=force)
            evaluated = {(r["task_id"], r["checkpoint_sha256"]) for r in ranking["records"]}
            active_runs = {str(Path(j["run_dir"]).resolve()) for j in jobs
                           if j.get("run_dir") and j["status"] in
                           {"starting", "running", "verifying", "stop_requested"}}
            items, errors = [], []
            for path in sorted((self.repo / "logs/paper_grasping/training").glob("*/*/params/manifest.json")):
                try:
                    manifest = read_json(path)
                    task = manifest["task_id"]
                    if task not in self.catalog.tasks:
                        continue
                    run = path.parent.parent.resolve()
                    if str(run) in active_runs:
                        continue
                    target = integer(manifest["timesteps"])
                    if target < 1:
                        continue
                    checkpoint = run / "checkpoints" / f"agent_{target}.pt"
                    if not checkpoint.is_file():
                        continue
                    try:
                        self.source_verifier(manifest["code"])
                    except (ValueError, KeyError) as exc:
                        raise ValueError(f"训练源码来源校验失败：{exc}") from exc
                    steps, identity, sha = self._weight(checkpoint)
                    if steps != target or identity != digest(manifest):
                        raise ValueError("最终权重步数或训练身份与 manifest 不一致")
                    if not include_evaluated and (task, sha) in evaluated:
                        continue
                    grid = self._grid(manifest)
                    args = [self.catalog.python, "scripts/paper_grasping/evaluate_grid.py",
                            "--task", task, "--checkpoint", str(checkpoint.relative_to(self.repo)),
                            "--num_envs", "128", "--seed", "42", "--rounds", "1", "--headless"]
                    if manifest["spec"]["modality"] != "P":
                        args.append("--enable_cameras")
                    if grid:
                        args.extend(["--occlusion_grid", str(grid.relative_to(self.repo))])
                    finished = next((j.get("finished_at") for j in reversed(jobs)
                                     if j.get("run_dir") and Path(j["run_dir"]).resolve() == run
                                     and j["status"] == "succeeded"), None)
                    items.append(dict(id=digest([task, sha]), task_id=task,
                        training_seed=manifest["seed"], timesteps=target,
                        checkpoint=str(checkpoint), run_dir=str(run),
                        argv=args, checkpoint_sha256=sha,
                        completed_at=finished or checkpoint.stat().st_mtime,
                        time_source="queue" if finished else "checkpoint_mtime",
                        command=(f"cd {shlex.quote(str(self.repo))} && "
                                 f"for paper_eval_repeat in 1 2 3 4 5; do {shlex.join(args)} ; done"),
                        grid_points=len(self.catalog.protocol.evaluation_grid(manifest["spec"]["reward_version"])),
                        note="5次独立启动 · 每次1轮网格 · seed 42 · 128 环境" +
                             (" · 含初始遮挡分组" if grid else " · 未找到匹配遮挡标签，仍可评测总体成功率")))
                except (OSError, ValueError, TypeError, KeyError, RuntimeError, EOFError) as exc:
                    errors.append(dict(path=str(path), reason=str(exc)))
            items.sort(key=lambda row: row["completed_at"], reverse=True)
            result = dict(items=items, scanned_at=time.time(), errors=errors,
                               invalid_evaluations=sum(ranking["skipped"].values()))
            if include_evaluated:
                self.cached_all = result
            else:
                self.cached = result
            return result
