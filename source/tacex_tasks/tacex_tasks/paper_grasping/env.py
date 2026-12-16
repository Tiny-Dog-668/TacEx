"""Shared rigid-world environment for every paper modality.

Success is sampled once after physics, before automatic reset. Physical dynamics
are shared; each modality renders only its required images under no-contact rewards.
"""

from pathlib import Path

import torch
from torch.nn import functional as F
from isaaclab.assets import Articulation, RigidObject
from isaaclab.controllers import DifferentialIKController
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import TiledCamera
import isaaclab.utils.math as math_utils
from isaaclab.utils.math import sample_uniform
from tacex import GelSightSensor

from .artifacts import file_hash, json_hash, serializable
from .control import PaperControl
from .encoders import FrozenEncoders, UnusedEncoders, SelectiveEncoders
from .occlusion import XYOcclusion
from .protocol import (SENSORS, TACTILE_KEYS, OBJECTS, TrialLanes, schedule_for_version,
                       sensor_execution, REWARD_PROTOCOLS, episode_steps)
from .scene import PaperGraspCfg
from .state import EpisodeState, TerminalEpisodeState, TactileHistory
from .methods import get_method, requires_occlusion_predictor

PANELS = ("box_floor", "box_wall_front", "box_wall_back", "box_wall_left", "box_wall_right",
          "drawer_handle", "drawer_cabinet_left_side", "drawer_cabinet_right_side",
          "drawer_cabinet_back", "drawer_cabinet_top")


def scene_contract(cfg):
    data = cfg.to_dict()
    keys = ("sim", "ground", "light", "robot", "can", "third_person_camera", *PANELS,
            *(f"gsmini_{name}" for name in SENSORS))
    scene = {key: serializable(data[key]) for key in keys}
    def remove_device(value):
        if isinstance(value, dict):
            value.pop("device", None)
            for item in value.values():
                remove_device(item)
        elif isinstance(value, list):
            for item in value:
                remove_device(item)
    remove_device(scene)
    # Isaac Lab enables scene queries automatically for GUI picking. This is
    # not a dynamics parameter. Keep the legacy headless value in the copied
    # contract so existing checkpoints/labels also validate with a GUI.
    # The live cfg and actual scene-query support are left unchanged.
    if "enable_scene_query_support" in scene["sim"]:
        scene["sim"]["enable_scene_query_support"] = False
    scene["decimation"] = cfg.decimation
    scene["env_spacing"] = cfg.scene.env_spacing
    scene["replicate_physics"] = cfg.scene.replicate_physics
    if getattr(cfg, "reward_version", 1) >= 4:
        # New reset distribution/horizon must not reuse old geometric artifacts.
        scene["train_xy_bounds"] = list(cfg.train_xy_bounds)
        scene["max_episode_steps"] = episode_steps(cfg.reward_version)
    asset = Path(cfg.robot.spawn.usd_path)
    scene["robot_asset_sha256"] = file_hash(asset)
    return scene


class PaperGraspEnv(PaperControl, DirectRLEnv):
    cfg: PaperGraspCfg

    def _selective_encoders(self, cfg):
        return SelectiveEncoders(cfg.modality, cfg.encoder_seed, cfg.encoder_artifact)

    def __init__(self, cfg, render_mode=None, **kwargs):
        for name in SENSORS:
            sensor = getattr(cfg, f"gsmini_{name}")
            sensor.device = cfg.sim.device
            sensor.optical_sim_cfg.device = cfg.sim.device
        super().__init__(cfg, render_mode, **kwargs)
        self.scene_identity = scene_contract(cfg)
        self.scene_hash = json_hash(self.scene_identity)
        if cfg.modality == "P":
            self.encoders = UnusedEncoders()
        elif self.legacy_contact_reward:
            self.encoders = FrozenEncoders(cfg.encoder_seed, cfg.encoder_artifact).to(self.device)
        else:
            self.encoders = self._selective_encoders(cfg).to(self.device)
        self.predictor = None
        if requires_occlusion_predictor(cfg) and not cfg.evaluation:
            self.predictor = XYOcclusion.load(cfg.occlusion_predictor, self.scene_hash, cfg.object_name, self.device)
        self._ik_controller = DifferentialIKController(cfg.ik_controller_cfg, self.num_envs, self.device)
        self._body_idx = self._robot.find_bodies("panda_hand")[0][0]
        self._jacobi_body_idx = self._body_idx - 1
        self._finger_joint_ids = self._robot.find_joints(["panda_finger.*"])[0]
        self._offset_pos = torch.tensor([0., 0., 0.11841], device=self.device).repeat(self.num_envs, 1)
        self._offset_rot = torch.tensor([1., 0., 0., 0.], device=self.device).repeat(self.num_envs, 1)
        self.processed_actions = torch.zeros((self.num_envs, 5), device=self.device)
        episode_type = TerminalEpisodeState if self.terminal_success else EpisodeState
        self.episode = episode_type(self.num_envs, self.device)
        needs_touch = sensor_execution(cfg.modality, cfg.reward_version)["touch"]
        method = get_method(getattr(cfg, "policy_variant", "default"))
        self.history = (method.observation_state(self.num_envs, self.device) if method else
                        TactileHistory(self.num_envs, self.device)) if needs_touch else None
        self._baseline = torch.zeros((self.num_envs, 4, 3, 96, 128), device=self.device) if needs_touch else None
        self._baseline_pending = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._feature_step = -1
        self._features = None
        self._trials = [None] * self.num_envs
        self._completed = []
        self._lanes = TrialLanes(schedule_for_version(cfg.evaluation_rounds, cfg.evaluation_seed,
                                cfg.reward_version), self.num_envs) if cfg.evaluation else None
        self._episode_count = 0
        self._success_count = 0
        self._first_contact_step = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self._path_length = torch.zeros(self.num_envs, device=self.device)
        self._previous_tcp = None
        self._previous_tcp_valid = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._trajectory_recorder = None  # Evaluation-only; no sensor or dynamics changes.

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._can = RigidObject(self.cfg.can)
        self.scene.rigid_objects["can"] = self._can
        self._spawn_drawer_scene_geometry()
        self.scene.clone_environments(copy_from_source=False)
        self.third_person_camera = None
        execution = sensor_execution(self.cfg.modality, getattr(self.cfg, "reward_version", 1),
                                     getattr(self.cfg, "capture_third_person", False))
        if execution["vision"]:
            self.third_person_camera = TiledCamera(self.cfg.third_person_camera)
            self.scene.sensors["third_person_camera"] = self.third_person_camera
        # USD hardware/collisions remain in the robot for every modality.
        # Only TP/VTP need optical touch under the no-contact-reward protocol.
        if execution["touch"]:
            for name in SENSORS:
                sensor = GelSightSensor(getattr(self.cfg, f"gsmini_{name}"))
                setattr(self, f"gsmini_{name}", sensor)
                self.scene.sensors[f"gsmini_{name}"] = sensor
        ground = self.cfg.ground
        ground.spawn.func(ground.prim_path, ground.spawn, translation=ground.init_state.pos,
                         orientation=ground.init_state.rot)
        light = self.cfg.light
        light.spawn.func(light.prim_path, light.spawn)

    def _rgb(self, raw, height, width):
        if raw is None:
            raise RuntimeError("Required camera/tactile RGB is missing; enable cameras and warm up rendering")
        value = raw[..., :3].to(device=self.device, dtype=torch.float32)
        if raw.dtype == torch.uint8:
            value = value / 255.
        if value.ndim != 4 or value.shape[-1] != 3 or not torch.isfinite(value).all():
            raise ValueError("Invalid RGB tensor")
        value = value.clamp(0, 1).permute(0, 3, 1, 2).contiguous()
        if (getattr(self, "_evaluation_optimizations", False)
                and value.shape[-2:] == (height, width)):
            return value  # Same-size bilinear resize is an exact copy.
        return F.interpolate(value, (height, width), mode="bilinear", align_corners=False)

    def _touch(self):
        images = torch.stack([self._rgb(getattr(self, f"gsmini_{name}").data.output.get("tactile_rgb"),
                                       96, 128) for name in SENSORS], dim=1)
        pending = self._baseline_pending
        self._baseline[pending] = images[pending]
        self._baseline_pending.zero_()
        # [N,4,3,H,W] -> [N,4]: measured contact area, no object/force ground truth.
        difference = (images - self._baseline).abs().mean(dim=2)
        ratios = (difference >= self.cfg.tactile_contact_diff_threshold).float().mean(dim=(-1, -2))
        return images, ratios

    def _tcp_world(self):
        return math_utils.combine_frame_transforms(
            self._robot.data.body_link_pos_w[:, self._body_idx],
            self._robot.data.body_link_quat_w[:, self._body_idx], self._offset_pos, self._offset_rot)[0]

    def _trajectory_state(self, phase):
        robot, obj = self._robot.data, self._can.data
        tcp_pos, tcp_quat = math_utils.combine_frame_transforms(
            robot.body_link_pos_w[:, self._body_idx], robot.body_link_quat_w[:, self._body_idx],
            self._offset_pos, self._offset_rot)
        values = dict(joint_pos=robot.joint_pos, joint_vel=robot.joint_vel,
            tcp_pos=tcp_pos-self.scene.env_origins, tcp_quat=tcp_quat,
            object_pos=obj.root_pos_w-self.scene.env_origins, object_quat=obj.root_quat_w,
            object_lin_vel=obj.root_lin_vel_w, object_ang_vel=obj.root_ang_vel_w)
        return {f"{key}_{phase}": value for key, value in values.items()}

    def begin_trajectory_step(self, actions, policy_mean_actions, proprio_raw, proprio_normalized):
        if self._trajectory_recorder is None:
            return
        if not self.cfg.evaluation:
            raise ValueError("Trajectory hooks are restricted to evaluation")
        from .trajectory import tensor_batch_to_numpy
        fields = self._trajectory_state("before")
        fields.update(actions=actions, policy_mean_actions=policy_mean_actions,
            actor_proprio_raw=proprio_raw, actor_proprio_normalized=proprio_normalized,
            episode_step=self.episode_length_buf[:, None] + 1)
        self._trajectory_recorder.before_step(self._trials, tensor_batch_to_numpy(fields))

    def _get_observations(self):
        step = int(self.common_step_counter)
        tcp = self._tcp_world()
        if self._previous_tcp is None:
            self._previous_tcp = tcp.clone()
        self._previous_tcp = torch.where(self._previous_tcp_valid[:, None], self._previous_tcp, tcp)
        self._previous_tcp_valid.fill_(True)
        pending = self.history is not None and self.history.pending.any()
        if self._feature_step != step or self._features is None or pending:
            method = get_method(getattr(self.cfg, "policy_variant", "default"))
            if (method is not None and getattr(method, "USES_IMAGE_FEATURES", True)
                    and not getattr(method, "USES_BASELINE_OBSERVATIONS", False)):
                rgb = self._rgb(self.third_person_camera.data.output.get("rgb"), 224, 224)
                touch, _ = self._touch()
                vision, features = (method.encode_features(self.encoders, rgb, touch, self.cfg.vision_profile)
                                    if hasattr(method, "encode_features") else
                                    self.encoders(rgb, touch, self.cfg.vision_profile))
                # Method-owned extra sensor measurements, without changing the
                # original GelFusion/baseline observation call or sensor setup.
                extra_inputs = method.observation_extras(self) if hasattr(method, "observation_extras") else {}
                self._features = self.history.update(vision, features, touch, step, **extra_inputs)
            elif not self.legacy_contact_reward and self.cfg.modality == "P":
                self._features = {}
            elif not self.legacy_contact_reward:
                execution = sensor_execution(self.cfg.modality, self.cfg.reward_version)
                rgb = self._rgb(self.third_person_camera.data.output.get("rgb"), 224, 224) if execution["vision"] else None
                touch, ratios = self._touch() if execution["touch"] else (None, None)
                vision, features = self.encoders(rgb, touch, self.cfg.vision_profile)
                self._features = {"third_resnet": vision} if vision is not None else {
                    "third_resnet": torch.zeros((self.num_envs, 256), device=self.device)}
                if features is not None:
                    history = self.history.update(features, step)
                    self._features.update({key: history[:, i].reshape(self.num_envs, -1).clone()
                                           for i, key in enumerate(TACTILE_KEYS)})
                    self._features["tactile_contact_ratio"] = ratios
            elif self.cfg.modality == "P":
                _, ratios = self._touch()
                # Keep [N,256] and four [N,2560] schema slots for checkpoint/scaler
                # compatibility. Neither actor nor critic reads these zero-valued slots.
                vision = torch.zeros((self.num_envs, 256), device=self.device)
                history = self.history.values
                self.history.pending.zero_()
                self.history.last_step.fill_(step)
            else:
                rgb = self._rgb(self.third_person_camera.data.output.get("rgb"), 224, 224)
                touch, ratios = self._touch()
                vision, features = self.encoders(rgb, touch, self.cfg.vision_profile)
                history = self.history.update(features, step)
            if self.legacy_contact_reward:
                self._features = {"third_resnet": vision, "tactile_contact_ratio": ratios,
                                  **{key: (history[:, i].reshape(self.num_envs, -1) if self.cfg.modality == "P"
                                           else history[:, i].reshape(self.num_envs, -1).clone())
                                     for i, key in enumerate(TACTILE_KEYS)}}
            self._feature_step = step
        robot, obj = self._robot.data, self._can.data
        tcp = self._tcp_world()
        relative = obj.root_pos_w - tcp
        label = torch.zeros((self.num_envs, 1), device=self.device)
        if self.predictor is not None:
            with torch.no_grad():
                label = self.predictor(obj.root_pos_w[:, :2] - self.scene.env_origins[:, :2])
        obs = dict(self._features)
        obs.update({
            "proprio_obs": torch.cat((robot.joint_pos, robot.joint_vel), dim=-1),
            "aux_occlusion_gt": label,
            "critic_can_pos": obj.root_pos_w, "critic_can_quat": obj.root_quat_w,
            "critic_can_lin_vel": obj.root_lin_vel_w, "critic_can_ang_vel": obj.root_ang_vel_w,
            "critic_gripper_pos": robot.body_link_pos_w[:, self._body_idx],
            "critic_gripper_quat": robot.body_link_quat_w[:, self._body_idx],
            "critic_gripper_lin_vel": robot.body_link_lin_vel_w[:, self._body_idx],
            "critic_gripper_ang_vel": robot.body_link_ang_vel_w[:, self._body_idx],
            "critic_target_pos": relative, "critic_target_distance": relative.norm(dim=-1, keepdim=True),
        })
        # Only opt-in methods expose loss-only supervision. Existing Actor
        # whitelists and observation dictionaries keep their original contract.
        method = get_method(getattr(self.cfg, "policy_variant", "default"))
        if method is not None and hasattr(method, "supervision"):
            obs.update(method.supervision(self))
        if not self.legacy_contact_reward:
            obs = {key: obs[key] for key in self.cfg.observation_space}
        return {"policy": obs}

    @property
    def legacy_contact_reward(self):
        return getattr(self.cfg, "reward_version", 1) == 1

    @property
    def terminal_success(self):
        return getattr(self.cfg, "reward_version", 1) >= 3

    @property
    def perception_execution(self):
        return {"third_person_rendering": self.third_person_camera is not None,
                "image_encoders": self.cfg.modality != "P",
                "tactile_rendering": sensor_execution(self.cfg.modality, getattr(self.cfg, "reward_version", 1))["touch"],
                "tactile_reward_images": self.legacy_contact_reward,
                "reward_protocol": REWARD_PROTOCOLS[getattr(self.cfg, "reward_version", 1)]}

    def _advance_terminal_episode(self):
        step = int(self.common_step_counter)
        if getattr(self, "_episode_state_step", -1) == step:
            return
        height = self._can.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        self.episode.advance(height, self.cfg.success_height, self.cfg.success_hold_steps,
                             step)
        self._episode_state_step = step

    def _get_dones(self):
        collision = (self._robot.data.body_link_pos_w[:, :, 2] < self.cfg.ground_height).any(dim=1)
        timeout = self.episode_length_buf >= episode_steps(getattr(self.cfg, "reward_version", 1))
        if self.terminal_success:
            self._advance_terminal_episode()
            self._last_collision = collision
            terminated = collision | self.episode.success
            # A confirmed success on the final allowed step is a true terminal.
            return terminated, timeout & ~terminated
        return collision, timeout

    def _get_rewards(self):
        # DirectRLEnv calls this after _get_dones and before _reset_idx.
        height = self._can.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        if self.terminal_success:
            self._advance_terminal_episode()
            success_reward = self.episode.take_success_bonus().float()
        else:
            above, drop = self.episode.update(height, self.cfg.success_height, self.cfg.success_hold_steps)
            success_reward = above.float()
        tcp = self._tcp_world()
        reach = 1 - torch.tanh((self._can.data.root_pos_w - tcp).norm(dim=-1) / self.cfg.reach_sigma)
        lift = ((height - self.cfg.lift_reward_start_height) / (
            self.cfg.success_height - self.cfg.lift_reward_start_height)).clamp(0, 1)
        terms = dict(reach=self.cfg.reach_weight * reach, lift=self.cfg.lift_weight * lift,
                     success=self.cfg.success_reward_weight * success_reward)
        if not self.terminal_success:
            terms["drop"] = -self.cfg.drop_after_success_penalty_weight * drop.float()
        if self.legacy_contact_reward:
            _, ratio = self._touch()
            bits = ratio > self.cfg.tactile_contact_area_threshold
            drop_term = terms.pop("drop")
            terms.update(inner_contact=self.cfg.tactile_inner_contact_reward_weight * bits[:, :2].any(-1).float(),
                         down_contact=self.cfg.tactile_down_contact_reward_weight * bits[:, 2:].any(-1).float(),
                         drop=drop_term)
        if self._previous_tcp is not None:
            self._path_length += (tcp - self._previous_tcp).norm(dim=-1) * self._previous_tcp_valid
        self._previous_tcp = tcp.clone()
        self._previous_tcp_valid.fill_(True)
        if self.legacy_contact_reward:
            contact = bits.any(-1) & (self._first_contact_step < 0)
            self._first_contact_step[contact] = self.episode_length_buf[contact]
        if getattr(self, "_batch_evaluation_results", False):
            from .evaluation_performance import collect_evaluation_completions
            completed_count, step_successes, completed = collect_evaluation_completions(self)
            self._episode_count += completed_count
            self._success_count += step_successes
            self._completed.extend(completed)
        else:
            done_ids = self.reset_buf.nonzero().flatten().tolist()
            step_successes = 0
            for env_id in done_ids:
                self._episode_count += 1
                succeeded = int(self.episode.success[env_id])
                self._success_count += succeeded
                step_successes += succeeded
                trial = self._trials[env_id]
                if trial is not None:
                    self._completed.append({**trial, "env_id": env_id,
                        "success": int(self.episode.success[env_id]),
                        "terminated": int(self.reset_terminated[env_id]),
                        "truncated": int(self.reset_time_outs[env_id]),
                        "episode_steps": int(self.episode_length_buf[env_id]),
                        "max_height": float(self.episode.max_height[env_id]),
                        "first_contact_step": int(self._first_contact_step[env_id]),
                        "tcp_path_length_m": float(self._path_length[env_id]),
                        "termination_reason": (
                            "collision" if self._last_collision[env_id] else
                            "success" if self.episode.success[env_id] else "timeout"
                        ) if self.terminal_success else (
                            "collision" if self.reset_terminated[env_id] else "timeout")})
            completed_count = len(done_ids)
        log = self.extras.setdefault("log", {})
        log.update({f"reward/{key}": value.mean() for key, value in terms.items()})
        log["success_rate_cumulative"] = torch.tensor(
            self._success_count / max(self._episode_count, 1), device=self.device)
        # One transition's counts, captured before auto-reset; never actor inputs.
        # Replace even on empty steps so previous completions cannot be counted twice.
        self.extras["paper_episode_counts"] = {"completed": completed_count, "successes": step_successes}
        if getattr(self, "_trajectory_recorder", None) is not None:
            # DirectRLEnv will auto-reset immediately after this method. Capture
            # final object/robot states HERE, never from returned reset observations.
            from .trajectory import tensor_batch_to_numpy
            fields = self._trajectory_state("after")
            collision = self._last_collision if self.terminal_success else (
                (self._robot.data.body_link_pos_w[:, :, 2] < self.cfg.ground_height).any(dim=1))
            fields.update(processed_actions=self.processed_actions, reward=sum(terms.values()),
                success_hold=self.episode.hold, success=self.episode.success,
                terminated=self.reset_terminated, truncated=self.reset_time_outs, collision=collision)
            fields.update({f"reward_{key}": value for key, value in terms.items()})
            self._trajectory_recorder.after_step(tensor_batch_to_numpy(fields))
        return sum(terms.values())

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        count = len(env_ids)
        positions = self._robot.data.default_joint_pos[env_ids].clone()
        positions[:, :7] += sample_uniform(-self.cfg.robot_joint_pos_noise, self.cfg.robot_joint_pos_noise,
                                          (count, 7), self.device)
        limits = self._robot.data.soft_joint_pos_limits[env_ids]
        positions = torch.maximum(torch.minimum(positions, limits[:, :, 1]), limits[:, :, 0])
        velocities = sample_uniform(-self.cfg.robot_joint_vel_noise, self.cfg.robot_joint_vel_noise,
                                    positions.shape, self.device)
        self._robot.write_joint_state_to_sim(positions, velocities, env_ids=env_ids)
        self._robot.set_joint_position_target(positions, env_ids=env_ids)
        state = self._can.data.default_root_state[env_ids].clone()
        low_x, high_x, low_y, high_y = self.cfg.train_xy_bounds
        state[:, 0] = sample_uniform(low_x, high_x, (count,), self.device)
        state[:, 1] = sample_uniform(low_y, high_y, (count,), self.device)
        if self._lanes is not None:
            for row, env_id in enumerate(env_ids.tolist()):
                trial = self._lanes.next(env_id)
                self._trials[env_id] = trial
                if trial is not None:
                    state[row, 0], state[row, 1] = trial["x"], trial["y"]
        state[:, 2] = OBJECTS[self.cfg.object_name]["reset_z"]
        state[:, 3:7] = torch.tensor([1., 0., 0., 0.], device=self.device)
        state[:, 7:] = 0
        state[:, :3] += self.scene.env_origins[env_ids]
        self._can.write_root_state_to_sim(state, env_ids=env_ids)
        self.episode.reset(env_ids)
        self._episode_state_step = -1
        if self.history is not None:
            self.history.reset(env_ids)
        self._baseline_pending[env_ids] = True
        self._feature_step = -1
        self._first_contact_step[env_ids] = -1
        self._path_length[env_ids] = 0
        self._previous_tcp_valid[env_ids] = False
        self.processed_actions[env_ids] = 0
        self._ik_controller.reset(env_ids)

    def pop_completed(self):
        completed, self._completed = self._completed, []
        return completed
