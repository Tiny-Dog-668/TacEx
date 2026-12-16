"""CPU-only final checkpoint validation, in a separate process from the UI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_dashboard.catalog import bootstrap


def verify(repo, run, task, seed, num_envs, timesteps):
    import torch
    torch.set_num_threads(1)
    checkpoint = Path(run) / "checkpoints" / f"agent_{timesteps}.pt"
    artifacts = bootstrap(repo).offline_module("artifacts")
    _, manifest = artifacts.load_run(checkpoint, task)
    for key, expected in (("seed", seed), ("num_envs", num_envs), ("timesteps", timesteps)):
        if manifest.get(key) != expected:
            raise ValueError(f"{key} 与排队任务不一致")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    steps = int(payload["paper_manifest"]["completed_steps"].item())
    if steps != timesteps:
        raise ValueError(f"最终权重仅完成 {steps}/{timesteps} 步")
    return str(checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--task", required=True)
    for name in ("seed", "num_envs", "timesteps"):
        parser.add_argument("--" + name, type=int, required=True)
    args = vars(parser.parse_args())
    try:
        print(json.dumps({"ok": True, "checkpoint": verify(**args)}))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        sys.exit(1)
