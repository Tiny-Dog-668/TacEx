"""View a recorded paper trajectory in one sensor-free scene; no policy or physics steps.

The displayed motion comes from recorded joint/object states, not new inference.
Use --check to validate a selected trace on CPU without launching Isaac.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/paper_grasping"))
import _bootstrap  # noqa: E402


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_hash(path, expected):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Recorded file hash mismatch: {path}")


def load_trace(run, grid_index, round_index=0):
    run = Path(run).expanduser().resolve()
    directory = run / "trajectories"
    manifest = read_json(directory / "manifest.json")
    summary = read_json(run / "summary.json")
    if not manifest.get("complete") or not summary.get("complete") or manifest.get("version") != 1:
        raise ValueError("A complete supported trajectory recording is required")
    for name, suffix in (("index", "csv"), ("schema", "json")):
        verify_hash(directory / f"{name}.{suffix}", manifest[f"{name}_sha256"])
    with (directory / "index.csv").open() as stream:
        entries = [row for row in csv.DictReader(stream)
                   if int(row["grid_index"]) == grid_index and int(row["round_index"]) == round_index]
    if len(entries) != 1:
        raise ValueError("Select exactly one recorded grid/round")
    entry = entries[0]
    path = (directory / entry["file"]).resolve()
    if path.parent != directory.resolve():
        raise ValueError("Trace file must be inside the recording directory")
    verify_hash(path, entry["sha256"])
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    metadata = manifest["metadata"]
    for key in ("task_id", "checkpoint_sha256", "scene_hash", "reward_protocol"):
        if str(arrays[key].item()) != metadata[key] or metadata[key] != summary[key]:
            raise ValueError(f"Trajectory identity mismatch: {key}")
    for key in ("grid_index", "trial_index", "round_index"):
        if int(arrays[key]) != int(entry[key]):
            raise ValueError(f"Trajectory index mismatch: {key}")
    count = int(entry["steps"])
    names = metadata["joint_names"]
    if len(names) != 9 or len(set(names)) != 9:
        raise ValueError("Expected nine uniquely named recorded joints")
    dims = {"joint_pos": 9, "joint_vel": 9, "object_pos": 3, "object_quat": 4,
            "object_lin_vel": 3, "object_ang_vel": 3, "tcp_pos": 3}
    for key, dim in dims.items():
        for phase in ("before", "after"):
            values = arrays[f"{key}_{phase}"]
            if values.shape != (count, dim) or not np.isfinite(values).all():
                raise ValueError(f"Invalid recorded state: {key}_{phase}")
    for phase in ("before", "after"):
        if not np.allclose(np.linalg.norm(arrays[f"object_quat_{phase}"], axis=1), 1, atol=1e-3):
            raise ValueError("Object quaternions must be normalized wxyz")
    dt = float(arrays["control_dt_s"])
    if count < 1 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid trajectory length or timestep")
    for key in ("success", "terminated", "truncated"):
        if arrays[key].shape != (count, 1) or int(arrays[key][-1, 0]) != int(entry[key]):
            raise ValueError(f"Terminal state mismatch: {key}")
    # [T,D] before/after -> [T+1,D]: initial decision state, then every post-step
    # state captured BEFORE auto-reset. All positions use env-local world axes.
    frames = {key: np.concatenate([arrays[f"{key}_before"][:1], arrays[f"{key}_after"]])
              for key in dims}
    frames["time_s"] = np.arange(count + 1) * dt
    return dict(run=run, path=path, metadata=metadata, entry=entry, frames=frames, dt=dt)


def joint_order(recorded_names, live_names):
    if len(set(live_names)) != len(live_names) or set(recorded_names) != set(live_names):
        raise ValueError("Live robot joints differ from the recording")
    return [recorded_names.index(name) for name in live_names]


def scene_config(trace, checkpoint=None):
    """Validate saved artifacts on CPU, then restore scene config; no Actor is constructed."""
    import pickle
    from tacex_tasks.paper_grasping.artifacts import load_run
    checkpoint = Path(checkpoint or trace["metadata"]["checkpoint"]).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = REPO / checkpoint
    verify_hash(checkpoint, trace["metadata"]["checkpoint_sha256"])
    run, manifest = load_run(checkpoint, trace["metadata"]["task_id"])
    if manifest["scene_hash"] != trace["metadata"]["scene_hash"]:
        raise ValueError("Recorded scene and checkpoint scene differ")
    with (run / "params/env.pkl").open("rb") as stream:
        return pickle.load(stream), manifest


def view(args, trace, app):
    import torch
    import omni.ui as ui
    import tacex_tasks  # noqa: F401
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext
    import isaaclab.utils.math as math_utils
    from tacex_tasks.paper_grasping.control import PaperControl
    from tacex_tasks.paper_grasping.env import scene_contract
    from tacex_tasks.paper_grasping.artifacts import json_hash

    cfg, manifest = scene_config(trace, args.checkpoint)
    cfg.sim.device = args.device
    cfg.scene.num_envs = 1  # One visualization scene; no training environment is instantiated.
    if json_hash(scene_contract(cfg)) != manifest["scene_hash"]:
        raise ValueError("Saved scene geometry/assets no longer match the recording")
    sim = SimulationContext(cfg.sim)
    scene = InteractiveScene(cfg.scene)
    robot = Articulation(cfg.robot)
    obj = RigidObject(cfg.can)
    scene.articulations["robot"] = robot
    scene.rigid_objects["can"] = obj
    PaperControl._spawn_drawer_scene_geometry(SimpleNamespace(cfg=cfg, scene=scene))
    scene.clone_environments(copy_from_source=False)
    for name in ("ground", "light"):
        asset = getattr(cfg, name)
        asset.spawn.func(asset.prim_path, asset.spawn, translation=asset.init_state.pos,
                         orientation=asset.init_state.rot)
    if scene.sensors:
        raise ValueError("Pose viewer must not instantiate sensor cameras")
    sim.reset()
    scene.reset()
    origin = scene.env_origins[0]
    robot_root = robot.data.default_root_state.clone()
    robot_root[:, :3] += origin
    robot.write_root_state_to_sim(robot_root)
    order = joint_order(trace["metadata"]["joint_names"], list(robot.joint_names))
    frames = {key: torch.as_tensor(values, dtype=torch.float32, device=sim.device)
              for key, values in trace["frames"].items() if key != "time_s"}
    count = len(trace["frames"]["time_s"])
    body = robot.find_bodies("panda_hand")[0][0]
    tcp_offset = torch.tensor([[0., 0., .11841]], device=sim.device)
    identity = torch.tensor([[1., 0., 0., 0.]], device=sim.device)

    def camera(kind):
        center = trace["frames"]["object_pos"][0].tolist()
        target = [center[0], center[1], .12]
        offsets = {"oblique": (.65, .65, .55), "side": (0., -.8, .15), "top": (0., .01, 1.)}
        eye = [target[i] + offsets[kind][i] + float(origin[i]) for i in range(3)]
        sim.set_camera_view(eye, [target[i] + float(origin[i]) for i in range(3)])

    camera("oblique")
    state = dict(playing=not args.start_paused,
                 deadline=time.monotonic() + trace["dt"] / args.speed)
    window = ui.Window("Recorded paper trajectory - pose playback", width=570, height=270)
    with window.frame:
        with ui.VStack(spacing=6):
            ui.Label(f"grid {trace['entry']['grid_index']} | RECORDED {trace['entry']['termination_reason']} "
                     f"| source: {trace['run'].name}", word_wrap=True)
            ui.Label("One scene / no policy / no sensors / no physics stepping", word_wrap=True)
            label = ui.Label("")
            slider = ui.IntSlider(min=0, max=count-1)
            with ui.HStack():
                def toggle():
                    state["playing"] = not state["playing"]
                    state["deadline"] = time.monotonic()
                def seek(delta):
                    state["playing"] = False
                    slider.model.set_value(max(0, min(count-1, slider.model.as_int + delta)))
                ui.Button("Play / Pause", clicked_fn=toggle)
                ui.Button("Previous frame", clicked_fn=lambda: seek(-1))
                ui.Button("Next frame", clicked_fn=lambda: seek(1))
                ui.Button("Restart", clicked_fn=lambda: slider.model.set_value(0))
            with ui.HStack():
                ui.Label("Speed", width=55)
                speed = ui.FloatSlider(min=.05, max=2.)
                speed.model.set_value(args.speed)
                ui.Label("Loop", width=40)
                loop = ui.CheckBox()
                loop.model.set_value(True)
            with ui.HStack():
                for kind in ("oblique", "side", "top"):
                    ui.Button(kind.title(), clicked_fn=lambda kind=kind: camera(kind))
    print(f"[PAPER TRACE] source={trace['path']} grid={trace['entry']['grid_index']} "
          f"recorded_success={trace['entry']['success']} recorded_reason={trace['entry']['termination_reason']} "
          f"frames={count} device={sim.device}; pose replay only, not a new policy evaluation", flush=True)
    last = None
    try:
        while app.is_running():
            index = slider.model.as_int
            now = time.monotonic()
            if state["playing"] and now >= state["deadline"]:
                if index == count-1:
                    if loop.model.as_bool:
                        index = 0
                    else:
                        state["playing"] = False
                else:
                    index += 1
                slider.model.set_value(index)
                state["deadline"] = now + trace["dt"] / max(.05, speed.model.as_float)
            if index != last:
                # Recorded [9] joint states -> live [1,9] by joint NAME.
                robot.write_joint_state_to_sim(frames["joint_pos"][index:index+1, order],
                                               frames["joint_vel"][index:index+1, order])
                # Recorded env-local XYZ + wxyz -> single-scene world pose [1,7].
                pose = torch.cat([frames["object_pos"][index] + origin,
                                  frames["object_quat"][index]]).unsqueeze(0)
                obj.write_root_pose_to_sim(pose)
                obj.write_root_velocity_to_sim(torch.cat([frames["object_lin_vel"][index],
                                                          frames["object_ang_vel"][index]]).unsqueeze(0))
                sim.forward()  # Kinematics/fabric only. NEVER call sim.step().
                actual_tcp = math_utils.combine_frame_transforms(
                    robot.data.body_link_pos_w[:, body], robot.data.body_link_quat_w[:, body],
                    tcp_offset, identity)[0][0] - origin
                error = float(torch.linalg.vector_norm(actual_tcp - frames["tcp_pos"][index]))
                if error > .002:
                    raise ValueError(f"Recorded/live FK mismatch {error:.6f}m; do not interpret this pose replay")
                label.text = (f"Frame {index}/{count-1} | time {trace['frames']['time_s'][index]:.3f}s | "
                              f"object Z {float(frames['object_pos'][index, 2]):.4f}m | FK error {error:.6f}m")
                last = index
            sim.render()  # Render/UI update with physics stepping disabled by SimulationContext.
            time.sleep(.005)
    finally:
        window.visible = False
        sim.clear_all_callbacks()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Completed evaluation directory with trajectories/")
    parser.add_argument("--grid_index", type=int, required=True)
    parser.add_argument("--round_index", type=int, default=0)
    parser.add_argument("--checkpoint", help="Optional relocated original checkpoint")
    parser.add_argument("--speed", type=float, default=.2, help="Recorded-time speed, 0.05 to 2; default fivefold slow")
    parser.add_argument("--start_paused", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate selected trace on CPU; no Isaac import")
    args, unknown = parser.parse_known_args()
    if not math.isfinite(args.speed) or not .05 <= args.speed <= 2:
        parser.error("speed must be finite and between 0.05 and 2")
    trace = load_trace(args.run, args.grid_index, args.round_index)
    if args.check:
        if unknown:
            parser.error(f"Unrecognized offline arguments: {unknown}")
        print(f"[PAPER TRACE] verified {trace['path']}; {len(trace['frames']['time_s'])} frames; "
              f"recorded success={trace['entry']['success']} reason={trace['entry']['termination_reason']}")
        return
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device="cpu", headless=False, enable_cameras=False, rendering_mode="performance")
    args = parser.parse_args()
    if args.headless or args.enable_cameras:
        parser.error("This viewer requires a GUI and disables sensor cameras; omit --headless/--enable_cameras")
    import os
    os.environ["HEADLESS"] = "0"
    os.environ["ENABLE_CAMERAS"] = "0"
    app = AppLauncher(args).app
    try:
        view(args, trace, app)
    finally:
        app.close()


if __name__ == "__main__":
    main()
