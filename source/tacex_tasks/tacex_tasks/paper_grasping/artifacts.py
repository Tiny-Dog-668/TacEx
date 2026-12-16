"""Strict provenance for paper runs; legacy checkpoints are intentionally unsupported."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import warnings

import torch

from .protocol import VERSION, ALL_TASKS, REWARD_PROTOCOLS


def file_hash(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_hash(state) -> str:
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(f"{key}:{tensor.dtype}:{list(tensor.shape)}".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def serializable(value):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if callable(value):
        return f"{value.__module__}:{value.__qualname__}"
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def json_hash(value) -> str:
    return hashlib.sha256(json.dumps(serializable(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serializable(value), indent=2, allow_nan=False) + "\n")


def code_identity() -> dict:
    package = Path(__file__).resolve().parent
    repo = package.parents[3]
    # Each comparison method owns nested runtime code and agent YAML. Tests and
    # caches are not runtime dependencies and must not invalidate checkpoints.
    files = sorted(p for p in package.rglob("*.py")
                   if not {"tests", "__pycache__"}.intersection(p.relative_to(package).parts))
    files += sorted(p for p in package.rglob("*.yaml")
                    if not {"tests", "__pycache__"}.intersection(p.relative_to(package).parts))
    files += sorted((repo / "scripts/paper_grasping").glob("*.py"))
    # These backends now contain opt-in evaluation caches; bind future artifacts
    # to their actual implementation as well as the paper task implementation.
    files += [repo / path for path in (
        "source/tacex/tacex/gelsight_sensor.py",
        "source/tacex/tacex/simulation_approaches/gpu_taxim/taxim_sim.py",
        "source/tacex/tacex/simulation_approaches/gpu_taxim/sim/taxim_torch.py",
    )]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {"git_commit": commit, "files": {str(p.relative_to(repo)): file_hash(p) for p in files}}


def verify_code(identity):
    # Source hashes also cover uncommitted experiment code; unrelated commits are allowed.
    current = code_identity()["files"]
    if identity["files"] == current:
        return
    from .compatibility import equivalent_p_optimization
    if equivalent_p_optimization(identity["files"], current):
        warnings.warn("Using a registered legacy-source transition; checkpoint reward/task version is checked separately",
                      stacklevel=2)
        return
    raise ValueError("Paper experiment source changed since the artifact was created")


def load_run(checkpoint, task_id):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file() or checkpoint.parent.name != "checkpoints":
        raise ValueError("Expected an explicit <run>/checkpoints/<file>.pt")
    run = checkpoint.parent.parent
    manifest_path = run / "params/manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Missing paper manifest; historical checkpoints cannot be loaded")
    manifest = json.loads(manifest_path.read_text())
    expected_version = ALL_TASKS[task_id].reward_version if task_id in ALL_TASKS else VERSION
    if manifest.get("version") != expected_version or manifest.get("task_id") != task_id:
        raise ValueError("Paper task/version mismatch")
    if task_id in ALL_TASKS and manifest.get("spec", {}).get("policy_variant", "default") != ALL_TASKS[task_id].policy_variant:
        raise ValueError("Paper policy method mismatch")
    if expected_version >= 2 and manifest.get("reward_protocol") != REWARD_PROTOCOLS[expected_version]:
        raise ValueError(f"Expected the no-contact-reward protocol {REWARD_PROTOCOLS[expected_version]}; "
                         "old policies must be retrained")
    verify_code(manifest["code"])
    for name, digest in manifest["files"].items():
        if file_hash(run / name) != digest:
            raise ValueError(f"Run artifact hash mismatch: {name}")
    # Agent.save embeds the run identity in every periodic/best/final checkpoint.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Invalid paper checkpoint payload")
    expected = json_hash(manifest)
    identity = payload.get("paper_manifest", {}).get("digest")
    if identity is None or bytes(identity.tolist()).hex() != expected:
        raise ValueError("Checkpoint does not belong to this paper run")
    return run, manifest
