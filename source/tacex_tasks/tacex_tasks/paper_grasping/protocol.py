"""Versioned, simulator-independent definitions for the paper experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from .methods import get_method, task_parameters

VERSION = 4
REWARD_PROTOCOLS = {1: "optical_contact_v1", 2: "no_contact_v2", 3: "terminal_lift35_v3",
                    4: "terminal_lift35_wide150_v4"}
# Encoder and geometric-supervision artifacts have their own unchanged schema.
ASSET_VERSION = 1
LEGACY_TRAIN_BOUNDS = (0.5395, 0.6212, -0.1192, 0.1326)
TRAIN_BOUNDS = (0.515, 0.640, -0.1192, 0.1326)


def training_bounds(reward_version=VERSION):
    if reward_version not in REWARD_PROTOCOLS:
        raise ValueError(f"Unknown paper protocol: {reward_version}")
    return TRAIN_BOUNDS if reward_version >= 4 else LEGACY_TRAIN_BOUNDS


def episode_steps(reward_version=VERSION):
    if reward_version not in REWARD_PROTOCOLS:
        raise ValueError(f"Unknown paper protocol: {reward_version}")
    return 150 if reward_version >= 4 else 200
SENSORS = ("left", "right", "left_down", "right_down")
TACTILE_KEYS = tuple(f"tactile_{name}_depth_resnet" for name in SENSORS)
CRITIC_DIMS = {
    "critic_can_pos": 3, "critic_can_quat": 4,
    "critic_can_lin_vel": 3, "critic_can_ang_vel": 3,
    "critic_gripper_pos": 3, "critic_gripper_quat": 4,
    "critic_gripper_lin_vel": 3, "critic_gripper_ang_vel": 3,
    "critic_target_pos": 3, "critic_target_distance": 1,
}
OBS_DIMS = {
    "proprio_obs": 18, "third_resnet": 256,
    **{key: 10 * 256 for key in TACTILE_KEYS},
    "tactile_contact_ratio": 4, "aux_occlusion_gt": 1, **CRITIC_DIMS,
}
# These values are physical experiment parameters, shared by all modalities.
OBJECTS = {
    "Cube": {"size": (0.05, 0.05, 0.05), "reset_z": 0.0548,
             "lift_start": 0.0548, "success_z": 0.1048, "color": (0.18, 0.55, 0.88)},
    "Cuboid": {"size": (0.05, 0.05, 0.06), "reset_z": 0.0598,
               "lift_start": 0.0598, "success_z": 0.1198, "color": (0.22, 0.62, 0.38)},
    "Cylinder": {"radius": 0.03, "height": 0.07, "reset_z": 0.0688,
                 "lift_start": 0.065, "success_z": 0.135, "color": (0.84, 0.84, 0.86)},
}


@dataclass(frozen=True)
class TaskSpec:
    object_name: str
    modality: str
    vision: str = "Full"
    reward_version: int = VERSION
    policy_variant: str = "default"

    @property
    def task_id(self) -> str:
        method = get_method(self.policy_variant)
        if method is not None:
            return method.task_id(self)
        vision = f"-{self.vision}" if "V" in self.modality else ""
        return f"TacEx-Paper-{self.modality}{vision}-Drawer-Occlusion-{self.object_name}-v{self.reward_version - 1}"

    @property
    def actor_keys(self) -> tuple[str, ...]:
        method = get_method(self.policy_variant)
        if method is not None:
            return method.actor_keys(TACTILE_KEYS)
        keys = ("proprio_obs",)
        if "V" in self.modality:
            keys += ("third_resnet",)
        if "T" in self.modality:
            keys += TACTILE_KEYS
        if self.modality == "VTP":
            keys += ("tactile_contact_ratio",)
        return keys

    def to_dict(self) -> dict:
        return asdict(self)


TASKS = {
    spec.task_id: spec
    for obj in OBJECTS
    for modality in ("P", "VP", "TP", "VTP")
    for vision in (("Full", "Downsample32") if "V" in modality else ("Full",))
    for spec in (TaskSpec(obj, modality, vision),)
}
LEGACY_TASKS = {spec.task_id: spec for obj in OBJECTS for modality in ("P", "VP", "TP", "VTP")
                for vision in (("Full", "Downsample32") if "V" in modality else ("Full",))
                for spec in (TaskSpec(obj, modality, vision, reward_version=1),)}
NONTERMINAL_TASKS = {spec.task_id: spec for obj in OBJECTS for modality in ("P", "VP", "TP", "VTP")
                     for vision in (("Full", "Downsample32") if "V" in modality else ("Full",))
                     for spec in (TaskSpec(obj, modality, vision, reward_version=2),)}
TERMINAL_TASKS = {spec.task_id: spec for obj in OBJECTS for modality in ("P", "VP", "TP", "VTP")
                 for vision in (("Full", "Downsample32") if "V" in modality else ("Full",))
                 for spec in (TaskSpec(obj, modality, vision, reward_version=3),)}
METHOD_TASKS = {spec.task_id: spec for parameters in task_parameters(OBJECTS)
                for spec in (TaskSpec(**parameters),)}
CURRENT_TASKS = {**TASKS, **METHOD_TASKS}
ALL_TASKS = {**LEGACY_TASKS, **NONTERMINAL_TASKS, **TERMINAL_TASKS, **CURRENT_TASKS}


def settled_center_height(support_top, half_height, object_rest_offset, support_rest_offset):
    """Analytic rest height for the fixed horizontal support and upright reset pose."""
    return float(support_top + half_height + object_rest_offset + support_rest_offset)


def observation_dims(modality, reward_version=VERSION, policy_variant="default"):
    method = get_method(policy_variant)
    if method is not None:
        method.validate(modality, reward_version)
        return method.observation_dims(CRITIC_DIMS, TACTILE_KEYS)
    if reward_version == 1 or modality in ("TP", "VTP"):
        return dict(OBS_DIMS)
    return {"proprio_obs": 18, **({"third_resnet": 256} if modality == "VP" else {}), **CRITIC_DIMS}


def sensor_execution(modality, reward_version=VERSION, capture=False):
    legacy = reward_version == 1
    return {"vision": (modality != "P" if legacy else "V" in modality) or capture,
            "touch": legacy or "T" in modality}


def grid800() -> list[tuple[int, float, float]]:
    """X-major order; both upper endpoints excluded, exactly 16 * 50 points."""
    return [(i * 50 + j, round(0.54 + i * 0.005, 10), round(-0.12 + j * 0.005, 10))
            for i in range(16) for j in range(50)]


def schedule800(rounds: int = 1, seed: int = 42) -> list[dict]:
    """Retained immutable v0/v1/v2 schedule."""
    return schedule_for_version(rounds, seed, reward_version=3)


def grid1300() -> list[tuple[int, float, float]]:
    """Expanded X includes both endpoints; original 50 Y coordinates unchanged."""
    return [(i * 50 + j, round(0.515 + i * 0.005, 10), round(-0.12 + j * 0.005, 10))
            for i in range(26) for j in range(50)]


def evaluation_grid(reward_version=VERSION):
    training_bounds(reward_version)  # Reject unsupported protocols.
    return grid1300() if reward_version >= 4 else grid800()


def schedule_for_version(rounds: int = 1, seed: int = 42, reward_version=VERSION) -> list[dict]:
    if rounds < 1:
        raise ValueError("rounds must be positive")
    grid = evaluation_grid(reward_version)
    count = len(grid)
    return [dict(trial_index=r * count + i, round_index=r, grid_index=i, x=x, y=y,
                 reset_seed=seed + r * count + i)
            for r in range(rounds) for i, x, y in grid]


class TrialLanes:
    """Fixed per-env queues: early termination cannot reassign another env's trials."""

    def __init__(self, trials: list[dict], num_envs: int):
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.queues = [trials[i::num_envs] for i in range(num_envs)]
        self.indices = [0] * num_envs

    def next(self, env_id: int) -> dict | None:
        index = self.indices[env_id]
        if index == len(self.queues[env_id]):
            return None
        self.indices[env_id] += 1
        return self.queues[env_id][index].copy()


def wilson(successes: int, trials: int) -> tuple[float | None, float | None]:
    if not 0 <= successes <= trials:
        raise ValueError("invalid success count")
    if not trials:
        return None, None
    z = 1.959963984540054
    p = successes / trials
    den = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / den
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / den
    return max(0.0, center - half), min(1.0, center + half)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    successes = sum(int(row["success"]) for row in rows)
    low, high = wilson(successes, n)
    return dict(trials=n, successes=successes, success_rate=successes / n if n else None,
                wilson95_low=low, wilson95_high=high)
