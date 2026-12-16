"""Shared paper-only model construction and artifact I/O for the CLI entrypoints."""

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import pickle
import shutil

import gymnasium as gym
import torch
import yaml
from skrl.agents.torch.ppo import PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.utils import set_seed

from .artifacts import code_identity, file_hash, json_hash, load_run, write_json
from .models import PaperActor, PaperCritic, PaperStateScaler, StateBaselineActor, make_actor
from .ppo import PaperPPO, RewardConsole
from .protocol import ALL_TASKS, VERSION, TACTILE_KEYS, REWARD_PROTOCOLS
from .methods import get_method, requires_occlusion_predictor

REPO = Path(__file__).resolve().parents[4]
LOG_ROOT = REPO / "logs/paper_grasping"


def new_output(kind, name):
    path = LOG_ROOT / kind / name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    path.mkdir(parents=True, exist_ok=False)
    return path


def agent_configuration(modality, policy_variant="default"):
    method = get_method(policy_variant)
    path = method.AGENT_CONFIG if method else Path(__file__).parent / "agents" / f"ppo_{modality.lower()}.yaml"
    return yaml.safe_load(path.read_text())


def make_trainer(wrapped, agent, *, timesteps, start=0, headless=True):
    from skrl.trainers.torch import SequentialTrainer

    trainer = SequentialTrainer(env=wrapped, agents=agent, cfg={
        "timesteps": timesteps, "headless": headless,
        "close_environment_at_exit": False, "environment_info": "log",
    })
    # Installed skrl initializes this attribute to zero and ignores a cfg key.
    trainer.initial_timestep = start
    return trainer


def build_agent(wrapped, configuration, *, training, run_dir=None, manifest=None):
    cfg = deepcopy(PPO_DEFAULT_CONFIG)
    settings = deepcopy(configuration["agent"])
    for key in ("class", "state_preprocessor", "value_preprocessor", "rewards_shaper_scale"):
        settings.pop(key, None)
    cfg.update(settings)
    cfg["state_preprocessor"] = PaperStateScaler
    cfg["state_preprocessor_kwargs"] = {"size": wrapped.observation_space, "device": wrapped.device}
    cfg["value_preprocessor"] = RunningStandardScaler
    cfg["value_preprocessor_kwargs"] = {"size": 1, "device": wrapped.device}
    cfg["experiment"] = deepcopy(settings["experiment"])
    cfg["experiment"].update(directory=str(run_dir.parent) if run_dir else "",
                              experiment_name=run_dir.name if run_dir else "paper_eval",
                              write_interval=cfg["experiment"]["write_interval"] if training else 0,
                              checkpoint_interval=cfg["experiment"]["checkpoint_interval"] if training else 0)
    policy_configuration = configuration["models"]["policy"]
    method = get_method(policy_configuration.get("policy_variant", "default"))
    if method is not None and hasattr(method, "state_preprocessor_class"):
        cfg["state_preprocessor"] = method.state_preprocessor_class()
    if manifest and "spec" in manifest:
        expected = manifest["spec"]
        if (policy_configuration["modality"] != expected["modality"]
                or policy_configuration.get("policy_variant", "default") != expected.get("policy_variant", "default")):
            raise ValueError("Saved actor modality/method mismatch")
    models = {
        "policy": make_actor(wrapped.observation_space, wrapped.action_space, wrapped.device, policy_configuration),
        "value": PaperCritic(wrapped.observation_space, wrapped.action_space, wrapped.device),
    }
    if method is not None and hasattr(method, "initialize_actor"):
        method.initialize_actor(models["policy"], wrapped.unwrapped.encoders)
    memory = RandomMemory(memory_size=cfg["rollouts"], num_envs=wrapped.num_envs,
                          device=wrapped.device) if training else None
    agent_type = method.agent_class() if method is not None and hasattr(method, "agent_class") else PaperPPO
    agent = agent_type(models=models, memory=memory, cfg=cfg,
                     observation_space=wrapped.observation_space, action_space=wrapped.action_space,
                     device=wrapped.device)
    agent.bind_manifest(json_hash(manifest))
    if training:
        agent.reward_console = RewardConsole(configuration.get("console", {}).get("reward_log_interval", 0))
    return agent


def fresh_cfg(task_id, *, seed=42, num_envs=128, device=None, predictor="", encoder=""):
    if task_id not in ALL_TASKS:
        raise ValueError(f"Unknown paper task: {task_id}")
    cfg = gym.spec(task_id).kwargs["env_cfg_entry_point"]()
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    if device is not None:
        cfg.sim.device = device
    cfg.occlusion_predictor = str(Path(predictor).resolve()) if predictor else ""
    cfg.encoder_artifact = str(Path(encoder).resolve()) if encoder else ""
    return cfg


def restored_cfg(task_id, checkpoint, *, evaluation=False, num_envs=None, device=None,
                 rounds=1, eval_seed=42):
    run, manifest = load_run(checkpoint, task_id)
    with (run / "params/env.pkl").open("rb") as stream:
        cfg = pickle.load(stream)
    if cfg.task_id != task_id:
        raise ValueError("Saved environment task mismatch")
    if getattr(cfg, "policy_variant", "default") != ALL_TASKS[task_id].policy_variant:
        raise ValueError("Saved environment method mismatch")
    cfg.encoder_artifact = str(run / "params/encoders.pt")
    cfg.occlusion_predictor = str(run / "params/occlusion_predictor.pt") if requires_occlusion_predictor(cfg) else ""
    cfg.evaluation = evaluation
    cfg.evaluation_rounds = rounds
    cfg.evaluation_seed = eval_seed
    if num_envs is not None:
        if not evaluation and num_envs != cfg.scene.num_envs:
            raise ValueError("Resume must keep the saved training num_envs")
        cfg.scene.num_envs = num_envs
    if device is not None:
        cfg.sim.device = device
    if evaluation:
        cfg.robot_joint_pos_noise = cfg.robot_joint_vel_noise = cfg.action_noise_scale = 0.0
    configuration = yaml.safe_load((run / "params/agent.yaml").read_text())
    if configuration["models"]["policy"]["modality"] != ALL_TASKS[task_id].modality:
        raise ValueError("Saved actor modality mismatch")
    if configuration["models"]["policy"].get("policy_variant", "default") != ALL_TASKS[task_id].policy_variant:
        raise ValueError("Saved actor method mismatch")
    return cfg, configuration, manifest


def save_run(env, configuration, run, command, timesteps, resume=None):
    params = run / "params"
    params.mkdir(parents=True)
    env.encoders.save(params / "encoders.pt")
    cfg = env.cfg
    if requires_occlusion_predictor(cfg):
        source = Path(cfg.occlusion_predictor)
        shutil.copyfile(source, params / "occlusion_predictor.pt")
        cfg.occlusion_predictor = str(params / "occlusion_predictor.pt")
    cfg.encoder_artifact = str(params / "encoders.pt")
    with (params / "env.pkl").open("wb") as stream:
        pickle.dump(cfg, stream)
    write_json(params / "env.json", cfg.to_dict())
    (params / "agent.yaml").write_text(yaml.safe_dump(configuration, sort_keys=False))
    manifest = {"version": cfg.reward_version, "task_id": cfg.task_id, "spec": ALL_TASKS[cfg.task_id].to_dict(),
                "reward_protocol": REWARD_PROTOCOLS[cfg.reward_version],
                "scene_hash": env.scene_hash, "scene": env.scene_identity,
                "perception_execution": env.perception_execution,
                "seed": cfg.seed, "num_envs": cfg.scene.num_envs, "timesteps": timesteps,
                "raw_command": command, "code": code_identity(),
                "resumed_from": str(Path(resume).resolve()) if resume else None,
                "resumed_checkpoint_sha256": file_hash(resume) if resume else None,
                "files": {str(path.relative_to(run)): file_hash(path) for path in sorted(params.iterdir())}}
    method = get_method(getattr(cfg, "policy_variant", "default"))
    if method is not None and getattr(method, "PRETRAINED_VISUAL", False):
        from .artifacts import state_hash
        manifest["visual_pretraining"] = {
            "storage": "params/encoders.pt", "frozen_during_ppo": True,
            "vision_state_hash": state_hash(env.encoders.vision.state_dict()),
            "source": deepcopy(env.encoders.visual_pretraining),
            "heads_transferred": False,
        }
    if getattr(method, "SPATIAL_TACTILE", None):
        manifest["spatial_tactile"] = deepcopy(env.encoders.spatial_tactile)
    if method is not None and getattr(method, "TRAINABLE_VISUAL", False):
        # encoders.pt remains an immutable initialization/frozen-tactile asset.
        # Every trained visual parameter and its optimizer state live in agent.pt.
        manifest["visual_encoder"] = {
            "trained_storage": "checkpoint.policy.vision_encoder",
            "initialization_artifact": "params/encoders.pt", "input_chw": [3, 32, 32],
            "resnet_input_hw": [224, 224], "frozen_batchnorm_statistics": True,
            "feature_normalization": "original fusion LayerNorm; no frozen-feature running scaler",
            "frozen_tactile_cnn": True, "position_target": "current env-local XY in meters",
            "position_label_is_action_input": False,
            "training_execution": {
                "profile": configuration["agent"].get("visual_memory_profile","checkpointed"),
                "update_microbatch_size": configuration["agent"].get("update_microbatch_size",0),
                "visual_chunk_size": configuration["models"]["policy"]["visual_chunk_size"],
                "visual_gradient_checkpointing": configuration["models"]["policy"]["visual_gradient_checkpointing"],
            },
        }
        if getattr(method, "VISUAL_SUPERVISION_ONLY", False):
            manifest["visual_encoder"]["learning"] = {
                "objective": "normalized current env-local XY MSE only; no PPO or occlusion gradient",
                "update_order": "fixed-encoder collection; cached-feature PPO; supervised encoder update",
                "feature_cache": "private rollout visual_features [T,N,256]; exact action-time forward",
                "feature_normalization": "original fusion LayerNorm; cached features are not running-standardized",
                "visual_learning_epochs": configuration["agent"]["visual_learning_epochs"],
                "visual_supervised_microbatch_size": configuration["agent"]["visual_supervised_microbatch_size"],
                "effective_visual_minibatches": configuration["agent"]["mini_batches"],
                "supervised_optimizer_storage": "checkpoint.supervised_optimizer",
                "ema": False,
            }
    write_json(params / "manifest.json", manifest)
    return manifest


def warmup(env, frames=3):
    """Render only; no actions, physics, episode counters or history advancement."""
    base = env.unwrapped
    if not base.sim.has_rtx_sensors():
        return base._get_observations()
    for _ in range(frames):
        base.sim.render()
        base.scene.update(dt=base.physics_dt)
    if int(base.common_step_counter) == 0:
        if base.history is not None:
            base.history.reset(torch.arange(base.num_envs, device=base.device))
        base._baseline_pending.fill_(True)
    elif get_method(getattr(getattr(base, "cfg", None), "policy_variant", "default")) is not None:
        # A render-only warmup may refresh just-reset lanes at any global step.
        # Reseed their two frames without shifting in-progress lanes' history.
        ids = (base.episode_length_buf == 0).nonzero(as_tuple=False).squeeze(-1)
        base.history.reset(ids)
    # Invalidate frame features after render-only warmup; history remains at this control step.
    base._feature_step = -1
    return base._get_observations()


def seed_everything(seed):
    set_seed(seed)


def assert_scene(env, manifest):
    if "spatial_tactile" in manifest and manifest["spatial_tactile"] != env.encoders.spatial_tactile:
        raise ValueError("Spatial tactile weights differ from the training run")
    if env.scene_hash != manifest["scene_hash"]:
        raise ValueError("Live scene/robot asset differs from the saved paper experiment")


def checkpoint_steps(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return int(payload["paper_manifest"]["completed_steps"])
