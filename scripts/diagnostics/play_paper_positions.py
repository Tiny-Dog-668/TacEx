"""Inspect selected paper failure positions with the saved policy, outside grid evaluation.

Use --list without Isaac, --check for CPU artifact validation, or --gui to play.
The cases JSON records the source evaluations and checkpoint identity. Default
playback cycles through positions. --source_schedule keeps the original lanes
and predecessors, watches one target, and exits when that target completes.
--interactive adds GUI pause/single-step controls for LIVE closed-loop inference.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/paper_grasping"))
import _bootstrap  # noqa: E402


def read_cases(path, grid_indices=None):
    data = json.loads(Path(path).read_text())
    spec = _bootstrap.offline_module("protocol").ALL_TASKS[data["task_id"]]
    grid = {i: (x, y) for i, x, y in
            _bootstrap.offline_module("protocol").evaluation_grid(spec.reward_version)}
    cases = data["cases"]
    if not cases or len({r["grid_index"] for r in cases}) != len(cases):
        raise ValueError("Cases must be nonempty and have unique grid indices")
    for row in cases:
        if (grid.get(row["grid_index"]) != (row["x"], row["y"])
                or not 0 < row["failures"] == row["repeats"]):
            raise ValueError("Invalid grid position or all-failure count")
    if grid_indices is not None:
        if len(set(grid_indices)) != len(grid_indices):
            raise ValueError("Duplicate requested grid indices")
        by_id = {r["grid_index"]: r for r in cases}
        missing = set(grid_indices) - by_id.keys()
        if missing:
            raise ValueError(f"Grid indices absent from cases: {sorted(missing)}")
        cases = [by_id[i] for i in grid_indices]
    return data, cases


class CyclingCases:
    """Per-lane cyclic positions; an early reset never consumes another lane's slot."""

    def __init__(self, cases, num_envs, repeat_each=1):
        if not cases or num_envs < 1 or repeat_each < 1:
            raise ValueError("Cases, num_envs and repeat_each must be positive")
        self.cases = [dict(row) for row in cases for _ in range(repeat_each)]
        self.counts = [0] * num_envs

    def next(self, env_id):
        sequence = env_id + self.counts[env_id] * len(self.counts)
        self.counts[env_id] += 1
        row = self.cases[sequence % len(self.cases)]
        return dict(trial_index=sequence, round_index=sequence // len(self.cases),
                    **{key: row[key] for key in ("grid_index", "x", "y", "reset_seed")})


class LiveStepGate:
    """Wall-clock controls only; a permit authorizes exactly one policy/env step."""

    def __init__(self, paused=False):
        self.paused = paused
        self.pending = 0
        self.next_at = 0.

    def toggle(self):
        self.paused = not self.paused
        self.pending = 0
        self.next_at = 0.

    def single_step(self):
        self.paused = True
        self.pending += 1

    def take_step(self, now):
        if self.pending:
            self.pending -= 1
            return True
        return not self.paused and now >= self.next_at

    def after_step(self, now, delay):
        self.next_at = now + delay


class LiveControls:
    def __init__(self, base, lane, *, paused, delay):
        import omni.ui as ui
        self.gate = LiveStepGate(paused)
        self.window = ui.Window("Live paper policy controls", width=630, height=250)
        self.lane = lane

        def camera(kind):
            origin = base.scene.env_origins[lane].detach().cpu().tolist()
            target = list(base.cfg.viewer.lookat)
            offsets = {"oblique": (.75, .75, .5), "side": (0., -.8, .15), "top": (0., .01, 1.)}
            eye = [target[i] + offsets[kind][i] + origin[i] for i in range(3)]
            base.sim.set_camera_view(eye, [target[i] + origin[i] for i in range(3)])

        with self.window.frame:
            with ui.VStack(spacing=5):
                ui.Label(f"LIVE policy + cameras + physics | watch env {lane}", word_wrap=True)
                ui.Label("Use these controls, rather than the simulator timeline buttons.", word_wrap=True)
                self.status = ui.Label("Paused" if paused else "Running")
                self.decision = ui.Label("No action has been executed yet.", word_wrap=True)
                self.action = ui.Label("", word_wrap=True)
                with ui.HStack():
                    ui.Button("Run / Pause", clicked_fn=self.gate.toggle)
                    ui.Button("One control step", clicked_fn=self.gate.single_step)
                with ui.HStack():
                    ui.Label("Extra seconds / step", width=160)
                    self.delay = ui.FloatSlider(min=0., max=1.)
                    self.delay.model.set_value(delay)
                with ui.HStack():
                    for kind in ("oblique", "side", "top"):
                        ui.Button(kind.title(), clicked_fn=lambda kind=kind: camera(kind))

    def show_decision(self, base, means):
        trial = base._trials[self.lane]
        grid = trial["grid_index"] if trial is not None else "idle"
        episode_step = int(base.episode_length_buf[self.lane]) + 1
        local_pos = (base._can.data.root_pos_w[self.lane] - base.scene.env_origins[self.lane]).tolist()
        raw = means[self.lane].detach().cpu().tolist()
        clipped = [max(-1., min(1., value)) for value in raw]
        self.decision.text = (f"Decision before physics: grid {grid}, episode step {episode_step}, "
                              f"object XYZ ({local_pos[0]:.3f}, {local_pos[1]:.3f}, {local_pos[2]:.3f}) m")
        self.action.text = "Clipped command [dx,dy,dz,dyaw,gripper]: " + ", ".join(f"{v:.3f}" for v in clipped)

    def refresh_status(self):
        self.status.text = "Paused" if self.gate.paused else "Running"


def checked_checkpoint(data, override=None):
    checkpoint = Path(override or data["checkpoint"]).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = REPO / checkpoint
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != data["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the one used by the source evaluations")
    return checkpoint.resolve()


def load_source_schedule(data, cases, num_envs, repo=REPO):
    """Validate the original complete queue; never filter/reindex it to the target."""
    if len(cases) != 1:
        raise ValueError("--source_schedule requires exactly one --grid_indices target")
    if num_envs != data["source_num_envs"]:
        raise ValueError(f"--source_schedule requires --num_envs {data['source_num_envs']}")
    source = data["sources"][0]
    run = Path(source["run"])
    if not run.is_absolute():
        run = Path(repo) / run
    documents = {}
    for name in ("summary.json", "schedule.json"):
        content = (run / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != source[f"{name}_sha256"]:
            raise ValueError(f"Source evaluation {name} hash mismatch")
        documents[name] = json.loads(content)
    summary, schedule = documents["summary.json"], documents["schedule.json"]
    if not summary["complete"]:
        raise ValueError("Source evaluation is incomplete")
    for key in ("task_id", "checkpoint_sha256", "scene_hash", "seed", "num_envs", "rounds"):
        if summary[key] != data[key]:
            raise ValueError(f"Source evaluation identity mismatch: {key}")
    protocol = _bootstrap.offline_module("protocol")
    version = protocol.ALL_TASKS[data["task_id"]].reward_version
    expected = protocol.schedule_for_version(data["rounds"], data["seed"], version)
    if schedule != expected:
        raise ValueError("Source queue differs from the original task schedule")
    target_indices = [i for i, row in enumerate(schedule) if row["grid_index"] == cases[0]["grid_index"]]
    if len(target_indices) != 1:
        raise ValueError("Source playback requires one unambiguous target trial")
    target = target_indices[0]
    lane = target % num_envs
    if lane != cases[0]["source_env_id"]:
        raise ValueError("Recorded source lane differs from schedule assignment")
    return schedule, lane


def play(args, data, cases, checkpoint, app, source_context=None):
    import gymnasium as gym
    import torch
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space
    import tacex_tasks  # noqa: F401
    from tacex_tasks.paper_grasping.runtime import (
        restored_cfg, seed_everything, build_agent, assert_scene, warmup,
    )
    from tacex_tasks.paper_grasping.protocol import TrialLanes, episode_steps

    cfg, configuration, manifest = restored_cfg(
        data["task_id"], checkpoint, evaluation=True, num_envs=args.num_envs,
        device=args.device, eval_seed=data["seed"], rounds=data.get("rounds", 1),
    )
    if manifest["scene_hash"] != data["scene_hash"]:
        raise ValueError("Source cases and saved scene differ")
    # Keep the checkpoint's environment seed, as evaluate_grid.py does. The
    # schedule seed is a separate value and must not replace a training seed43.
    if source_context:
        # Viewer offsets are relative to the watched lane's world origin. This
        # changes only the viewport, not the third-person or tactile cameras.
        cfg.viewer.origin_type = "env"
        cfg.viewer.env_index = source_context[1]
    seed_everything(data["seed"])
    raw = gym.make(data["task_id"], cfg=cfg)
    controls, audit = None, None
    try:
        base = raw.unwrapped
        assert_scene(base, manifest)
        # Source mode retains ALL other trials and their original lane queues.
        base._lanes = (TrialLanes(source_context[0], args.num_envs) if source_context else
                       CyclingCases(cases, args.num_envs, args.repeat_each))
        wrapped = SkrlVecEnvWrapper(raw, ml_framework="torch")
        agent = build_agent(wrapped, configuration, training=False, manifest=manifest)
        timesteps = (len(source_context[0]) * episode_steps(cfg.reward_version)
                     if source_context else args.steps or 1)
        agent.init(trainer_cfg={"timesteps": timesteps})
        agent.load(str(checkpoint))
        agent.set_running_mode("eval")
        agent.set_mode("eval")
        wrapped.reset()
        states = flatten_tensorized_space(tensorize_space(
            wrapped.observation_space, warmup(raw)["policy"], device=wrapped.device))
        if args.audit_output:
            from paper_reproduction_audit import DecisionAudit
            from tacex_tasks.paper_grasping.artifacts import state_hash
            lane = source_context[1] if source_context else 0
            spec = _bootstrap.offline_module("protocol").ALL_TASKS[data["task_id"]]
            audit = DecisionAudit(args.audit_output, base, agent, wrapped.observation_space,
                lane=lane, grid_index=cases[0]["grid_index"], metadata=dict(
                    task_id=data["task_id"], checkpoint_sha256=data["checkpoint_sha256"],
                    checkpoint=str(checkpoint),
                    encoder_sha256=manifest["files"]["params/encoders.pt"],
                    scene_hash=manifest["scene_hash"],
                    scaler_sha256=state_hash(agent._state_preprocessor.state_dict()),
                    actor_keys=list(spec.actor_keys), num_envs=args.num_envs,
                    environment_seed=cfg.seed, schedule_seed=data["seed"],
                    source_schedule=bool(source_context), gui=args.gui,
                    rendering_mode=args.rendering_mode, control_dt_s=base.step_dt,
                    torch_version=torch.__version__,
                    torch_backend=dict(cudnn_deterministic=torch.backends.cudnn.deterministic,
                        cudnn_benchmark=torch.backends.cudnn.benchmark,
                        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32),
                    action_scales=[cfg.action_scale]*4 + [cfg.gripper_action_scale]))
            print(f"[PAPER AUDIT] target inputs/images and pre-reset states -> {args.audit_output}", flush=True)

        def announce(env_id):
            row = base._trials[env_id]
            if row is None:
                return
            print(f"[PAPER POSITION] env={env_id} grid={row['grid_index']} "
                  f"local_xy=({row['x']:.3f}, {row['y']:.3f})", flush=True)

        print(f"[PAPER POSITION] task={data['task_id']} checkpoint={checkpoint} "
              f"num_envs={args.num_envs} source_num_envs={data['source_num_envs']} "
              f"seed={data['seed']} environment_seed={cfg.seed} step_delay={args.step_delay}s; "
              "exploratory policy playback, not a grid success report", flush=True)
        watched_lanes = [source_context[1]] if source_context else range(base.num_envs)
        if source_context:
            print(f"[PAPER POSITION] source_schedule={data['sources'][0]['run']} "
                  f"watch_env={source_context[1]} target_grid={cases[0]['grid_index']}; "
                  "keeps full predecessor queues; exits after target completes; "
                  "GUI/headless differences still prevent a guaranteed historical outcome", flush=True)
        for env_id in watched_lanes:
            announce(env_id)
        if args.interactive:
            lane = source_context[1] if source_context else 0
            controls = LiveControls(base, lane, paused=args.start_paused, delay=args.step_delay)
            print("[PAPER POSITION] interactive LIVE inference; pauses gate policy/physics steps, "
                  "while GUI rendering continues; extra rendering may change perception versus ordinary evaluation",
                  flush=True)
        step = 0
        target_done = False
        while app.is_running() and (args.steps == 0 or step < args.steps):
            if controls:
                controls.refresh_status()
                if not controls.gate.take_step(time.monotonic()):
                    # Keep UI responsive, without agent.act, observation re-encoding,
                    # physics steps, episode counters, or a manual environment reset.
                    base.sim.render()
                    time.sleep(.03)
                    continue
            with torch.inference_mode():
                if audit:
                    audit.before_decision(states)
                # Flattened observations [N,D] -> saved policy mean [N,5].
                # The eval agent keeps its saved observation scaler frozen.
                _, _, outputs = agent.act(states, timestep=step, timesteps=timesteps)
                if audit:
                    audit.after_decision(outputs)
                if controls:
                    controls.show_decision(base, outputs["mean_actions"])
                states, _, _, _, _ = wrapped.step(outputs["mean_actions"])
            for row in base.pop_completed():
                if source_context and row["env_id"] != source_context[1]:
                    continue
                print(f"[PAPER POSITION] completed env={row['env_id']} grid={row['grid_index']} "
                      f"success={row['success']} reason={row['termination_reason']} "
                      f"steps={row['episode_steps']} max_height={row['max_height']:.5f}m", flush=True)
                announce(row["env_id"])
                if source_context and row["grid_index"] == cases[0]["grid_index"]:
                    target_done = True
            step += 1
            if audit and audit.complete:
                print("[PAPER AUDIT] target episode complete; exiting", flush=True)
                break
            if target_done:
                print("[PAPER POSITION] source target completed; exiting", flush=True)
                break
            if controls:
                controls.gate.after_step(time.monotonic(), controls.delay.model.as_float)
            elif args.step_delay:
                time.sleep(args.step_delay)  # Wall-clock pacing only; physics dt stays unchanged.
    finally:
        try:
            if audit:
                audit.close()
        finally:
            if controls:
                controls.window.visible = False
            raw.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, help="Exported cases.json with checkpoint provenance")
    parser.add_argument("--grid_indices", type=int, nargs="+", help="Subset, in desired playback order")
    parser.add_argument("--checkpoint", help="Optional relocated checkpoint; its SHA256 must still match")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--repeat_each", type=int, default=1)
    parser.add_argument("--steps", type=int, default=0, help="Control steps; 0 plays until window closes")
    parser.add_argument("--step_delay", type=float, default=.05, help="Extra wall seconds per step, from 0 to 1")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--interactive", action="store_true", help="GUI controls for LIVE pause/single-step observation")
    parser.add_argument("--start_paused", action="store_true", help="Wait for interactive Run or One control step")
    parser.add_argument("--source_schedule", action="store_true",
                        help="Keep original full schedule/lane count, watch one target, then exit")
    parser.add_argument("--audit_output", help="New directory for one target episode's actual inputs/images/states")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="Print selected cases without importing Isaac")
    mode.add_argument("--check", action="store_true", help="CPU-only source/checkpoint artifact validation")
    args, unknown = parser.parse_known_args()
    if (args.num_envs < 1 or args.repeat_each < 1 or args.steps < 0
            or not math.isfinite(args.step_delay) or not 0 <= args.step_delay <= 1):
        parser.error("Invalid environment count, repeat count, step count or delay")
    if args.start_paused and not args.interactive:
        parser.error("--start_paused requires --interactive")
    if args.interactive and not args.gui and not (args.list or args.check):
        parser.error("--interactive requires --gui")
    data, cases = read_cases(args.cases, args.grid_indices)
    if args.audit_output:
        if len(cases) != 1 or args.interactive:
            parser.error("--audit_output requires one grid target and no --interactive")
        if not args.source_schedule and args.num_envs != 1:
            parser.error("--audit_output supports full source schedule or one live environment")
        if Path(args.audit_output).exists():
            parser.error("--audit_output directory already exists; choose a new path")
    source_context = None
    if args.source_schedule:
        if args.repeat_each != 1:
            parser.error("--source_schedule preserves the original queue; --repeat_each must be 1")
        source_context = load_source_schedule(data, cases, args.num_envs)
    if args.list or args.check:
        if unknown:
            parser.error(f"Unrecognized offline arguments: {unknown}")
        if args.check:
            checkpoint = checked_checkpoint(data, args.checkpoint)
            _, manifest = _bootstrap.offline_module("artifacts").load_run(checkpoint, data["task_id"])
            if manifest["scene_hash"] != data["scene_hash"]:
                raise ValueError("Source cases and saved scene differ")
            print(f"[PAPER POSITION] CPU source/artifact checks passed: {checkpoint}")
        if source_context:
            lane = source_context[1]
            predecessors = [row["grid_index"] for row in source_context[0][lane::args.num_envs]]
            target_offset = predecessors.index(cases[0]["grid_index"])
            print(f"[PAPER POSITION] source watch_env={lane}; "
                  f"predecessors={predecessors[:target_offset]}; target={cases[0]['grid_index']}")
        print("grid_index,x_m,y_m,failures,repeats,source_env_id")
        for row in cases:
            print(f"{row['grid_index']},{row['x']:.3f},{row['y']:.3f},"
                  f"{row['failures']},{row['repeats']},{row['source_env_id']}")
        return
    checkpoint = checked_checkpoint(data, args.checkpoint)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.task = data["task_id"]
    _bootstrap.configure_launcher(args)
    app = AppLauncher(args).app
    try:
        play(args, data, cases, checkpoint, app, source_context)
    except BaseException:
        # Kit shutdown can exit before Python prints the pending exception.
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
