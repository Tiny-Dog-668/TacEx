"""Strict provenance for paper runs; legacy checkpoints are intentionally unsupported."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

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


def code_identity():
    from ..paper_grasping.artifacts import code_identity as shared_identity
    identity = shared_identity()
    package = Path(__file__).resolve().parent
    repo = package.parents[3]
    paths = list(package.rglob('*.py'))+list(package.rglob('*.yaml'))
    paths += list((repo/'scripts/paper_cabinet_grasping').glob('*.py'))
    paths += [repo/'source/tacex_assets/tacex_assets/robots/franka/franka_gsmini_gripper_rigid.py']
    for path in paths:
        if '__pycache__' not in path.parts:
            identity['files'][str(path.relative_to(repo))] = file_hash(path)
    return identity

def verify_code(identity):
    if identity['files'] != code_identity()['files']:
        raise ValueError('Cabinet experiment dependency source changed')

def scene_contract(cfg):
    from ..paper_grasping.artifacts import serializable
    # Sensor/device and GUI mode are execution settings, not scene semantics.
    all_data = serializable(cfg.to_dict())
    keys = ('sim','ground','light','robot','can','third_person_camera','cabinet_panels',
            'target_contacts','scene','decimation','translation_step','yaw_step','gripper_step_size',
            'reach_weight','outward_weight','success_reward_weight','reach_sigma','train_xy_bounds',
            'max_episode_steps','observation_space','action_space','ik_controller_cfg',
            'vision_profile','encoder_seed',
            'gsmini_left','gsmini_right','gsmini_left_down','gsmini_right_down')
    data = {key:all_data[key] for key in keys}
    for key in ('encoder_artifact','occlusion_predictor','evaluation','evaluation_rounds',
                'evaluation_seed','seed','viewer','task_id'):
        data.pop(key,None)
    def strip(value):
        if isinstance(value,dict):
            for key in ('device','enable_scene_query_support','num_envs'):
                value.pop(key,None)
            for child in value.values(): strip(child)
        elif isinstance(value,list):
            for child in value: strip(child)
    strip(data)
    # Bind the composed asset's local USD/URDF/mesh dependencies, including binary layers.
    asset = Path(cfg.robot.spawn.usd_path).resolve()
    assets = {str(p.relative_to(asset.parent)):file_hash(p) for p in sorted(asset.parent.rglob('*'))
              if p.is_file() and p.suffix.lower() in ('.usd','.usda','.usdc','.urdf','.stl','.obj','.dae')}
    data['robot_dependencies'] = assets
    return data

def load_run(checkpoint, task_id):
    if task_id not in ALL_TASKS:
        raise ValueError("Unknown cabinet task")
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
    if manifest.get("reward_protocol") != REWARD_PROTOCOLS[expected_version]:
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
