"""User-run camera/reset/timeout smoke. This command starts Isaac Sim."""

import argparse
import _bootstrap  # noqa: F401
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="TacEx-Paper-P-Drawer-Occlusion-Cuboid-v3")
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=205)
parser.add_argument("--occlusion_predictor", default="")
parser.add_argument("--encoder_artifact", default="", help="Required supervised encoder for VisualPretrained tasks")
parser.add_argument("--gui", action="store_true", help="Explicitly enable the viewport")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs < 1 or args.steps < 1:
    parser.error("num_envs and steps must be positive")
_bootstrap.configure_launcher(args)
app = AppLauncher(args).app


def main():
    import gymnasium as gym
    import torch
    import tacex_tasks  # noqa: F401
    from tacex_tasks.paper_grasping.protocol import CURRENT_TASKS, sensor_execution, episode_steps
    from tacex_tasks.paper_grasping.runtime import fresh_cfg, seed_everything, warmup
    from tacex_tasks.paper_grasping.env import scene_contract
    from tacex_tasks.paper_grasping.artifacts import json_hash
    from tacex_tasks.paper_grasping.models import make_actor
    from tacex_tasks.paper_grasping.runtime import agent_configuration
    from tacex_tasks.paper_grasping.methods import get_method

    # Actual config construction for all baselines and comparison methods.
    signatures = {}
    for task_id, task_spec in CURRENT_TASKS.items():
        template = gym.spec(task_id).kwargs["env_cfg_entry_point"]()
        signature = json_hash(scene_contract(template))
        previous = signatures.setdefault(task_spec.object_name, signature)
        assert signature == previous, f"Physical configuration mismatch: {task_id}"

    cfg = fresh_cfg(args.task, num_envs=args.num_envs, device=args.device, predictor=args.occlusion_predictor,
                    encoder=args.encoder_artifact)
    cfg.evaluation = True
    cfg.robot_joint_pos_noise = cfg.robot_joint_vel_noise = cfg.action_noise_scale = 0.0
    seed_everything(42)
    raw = gym.make(args.task, cfg=cfg)
    try:
        raw.reset()
        obs = warmup(raw)["policy"]
        base = raw.unwrapped
        execution = sensor_execution(cfg.modality, cfg.reward_version)
        assert (base.third_person_camera is not None) == execution["vision"]
        assert base.perception_execution["image_encoders"] == (cfg.modality != "P")
        assert len(base.scene.sensors) == int(execution["vision"]) + 4 * int(execution["touch"])
        if cfg.modality == "P" and cfg.reward_version >= 2:
            assert not base.sim.has_rtx_sensors()
        assert set(obs) == set(cfg.observation_space)
        for key, dim in cfg.observation_space.items():
            assert obs[key].shape == (args.num_envs, dim), key
            assert torch.isfinite(obs[key]).all(), key
        method = get_method(getattr(cfg, "policy_variant", "default"))
        if method is not None and hasattr(method, "validate_observations"):
            method.validate_observations(base, obs)
        for name in ("left", "right", "left_down", "right_down"):
            if execution["touch"]:
                assert getattr(base, f"gsmini_{name}").data.output["tactile_rgb"] is not None
            else:
                assert not hasattr(base, f"gsmini_{name}")
        configuration = agent_configuration(cfg.modality, getattr(cfg, "policy_variant", "default"))
        actor = make_actor(base.single_observation_space["policy"], base.single_action_space,
                           base.device, configuration["models"]["policy"]).to(base.device)
        if method is not None and hasattr(method, "initialize_actor"):
            method.initialize_actor(actor, base.encoders)
        actor.eval()
        if method is not None:
            assert type(actor).__name__ == method.ACTOR_CLASS_NAME
        with torch.inference_mode():
            means, _, _ = actor.compute({"states": obs})
            assert means.shape == (args.num_envs, 5)
            assert torch.isfinite(means).all()
        before = base.history.values.clone() if base.history is not None else None
        repeated = base._get_observations()["policy"]
        for key in obs:
            torch.testing.assert_close(obs[key], repeated[key], rtol=0, atol=0)
        if before is not None:
            torch.testing.assert_close(before, base.history.values)
        completed = []
        for _ in range(args.steps):
            obs, rewards, _, _, _ = raw.step(torch.zeros((args.num_envs, 5), device=base.device))
            assert torch.isfinite(rewards).all()
            completed.extend(base.pop_completed())
        limit = episode_steps(cfg.reward_version)
        if args.steps >= limit:
            assert len(completed) >= args.num_envs, completed
            assert all(row["episode_steps"] <= limit for row in completed)
            assert all(row["terminated"] or row["truncated"] for row in completed)
            assert all(row["episode_steps"] == limit for row in completed if not row["terminated"])
        if cfg.reward_version >= 3:
            # Controlled state injection checks only terminal-frame bookkeeping,
            # not policy grasping ability. No reward is expected before hold=5.
            raw.reset()
            warmup(raw)
            for hold_step in range(5):
                state = base._can.data.root_state_w.clone()
                state[:, 2] = base.scene.env_origins[:, 2] + cfg.success_height + .01
                state[:, 7:] = 0
                base._can.write_root_state_to_sim(state)
                _, rewards, terminated, truncated, _ = raw.step(
                    torch.zeros((args.num_envs, 5), device=base.device))
                if hold_step < 4:
                    assert not terminated.any() and not truncated.any()
                    assert (rewards < 1000).all()
                else:
                    assert terminated.all() and not truncated.any()
                    assert (rewards >= 1000).all()
            terminal_rows = base.pop_completed()
            assert len(terminal_rows) == args.num_envs
            assert all(row["success"] == 1 and row["termination_reason"] == "success"
                       for row in terminal_rows)
            _, rewards, _, _, _ = raw.step(torch.zeros((args.num_envs, 5), device=base.device))
            assert (rewards < 1000).all(), "Success bonus leaked across reset"
        print(f"[PAPER] smoke passed: task={args.task} steps={args.steps} completed={len(completed)} "
              f"perception={base.perception_execution}")
    finally:
        raw.close()


try:
    main()
finally:
    app.close()
