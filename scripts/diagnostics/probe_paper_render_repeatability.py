"""Render-only repeatability probe using a saved paper policy's real scene.

Pass the usual play_paper_positions arguments plus --probe_output and a JSON
--probe_plan. Each plan item has name, renders, settings, and optionally an
external_frame value (constant integer, or "sequence"). No policy/physics step
is performed. This is a diagnostic, never a formal success-rate evaluation.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import play_paper_positions as viewer


def json_value(value):
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


def probe(args, data, cases, checkpoint, app, source_context=None):
    import carb
    import gymnasium as gym
    import numpy as np
    import omni.kit.app
    import torch
    import warp as wp
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from tacex_tasks.paper_grasping.protocol import TrialLanes
    from tacex_tasks.paper_grasping.runtime import (
        assert_scene, build_agent, restored_cfg, seed_everything, warmup,
    )

    root = Path(PROBE_ARGS.probe_output)
    root.mkdir(parents=True, exist_ok=False)
    plan = json.loads(Path(PROBE_ARGS.probe_plan).read_text())
    if not isinstance(plan, list) or not plan or len({p['name'] for p in plan}) != len(plan):
        raise ValueError('Plan must be a nonempty list with unique phase names')
    settings = carb.settings.get_settings()
    kit = omni.kit.app.get_app()
    keys = sorted(set([
        '/rtx/post/aa/op', '/rtx-transient/post/aa/limitedOps',
        '/rtx-transient/dldenoiser/enabled', '/rtx/externalFrameCounter',
        '/rtx/directLighting/enabled', '/rtx/directLighting/sampledLighting/enabled',
        '/rtx/directLighting/sampledLighting/autoEnable',
        '/rtx/directLighting/sampledLighting/ris/enabled',
        '/rtx/directLighting/sampledLighting/ris/enableSpatioTemporalRis',
        '/rtx/directLighting/sampledLighting/ris/historyLength',
        '/rtx/directLighting/sampledLighting/lightcache/spatialCache/enabled',
        '/rtx/directLighting/sampledLighting/stochasticLCRefresh',
        '/rtx/directLighting/sampledLighting/irradiance/denoiser/enabled',
        '/rtx/raytracing/lightcache/spatialCache/enabled',
        '/rtx/shadows/constantSeed', '/rtx/shadows/enabled',
        '/omni/replicator/asyncRendering', '/app/renderer/waitIdle',
        '/app/hydraEngine/waitIdle', '/app/asyncRendering',
    ] + [k for p in plan for k in p.get('settings', {})]))

    def snapshot():
        return {k: json_value(settings.get(k)) for k in keys}

    initial_launcher_settings = snapshot()
    cfg, configuration, manifest = restored_cfg(
        data['task_id'], checkpoint, evaluation=True, num_envs=args.num_envs,
        device=args.device, eval_seed=data['seed'], rounds=data.get('rounds', 1))
    seed_everything(data['seed'])
    raw = gym.make(data['task_id'], cfg=cfg)
    started = time.monotonic()
    try:
        base = raw.unwrapped
        assert_scene(base, manifest)
        base._lanes = (TrialLanes(source_context[0], args.num_envs) if source_context
                       else viewer.CyclingCases(cases, args.num_envs))
        lane = source_context[1] if source_context else 0
        wrapped = SkrlVecEnvWrapper(raw, ml_framework='torch')
        agent = build_agent(wrapped, configuration, training=False, manifest=manifest)
        agent.init(trainer_cfg={'timesteps': 1})
        agent.load(str(checkpoint))
        agent.set_running_mode('eval')
        agent.set_mode('eval')
        wrapped.reset()
        observations = warmup(raw)
        torch.save({k: v.detach().cpu() for k, v in observations['policy'].items()},
                   root / 'initial_observations.pt')
        camera = base.third_person_camera
        columns, rows = camera._tiling_grid_shape()
        lanes = sorted(set([lane, 0, min(45, base.num_envs-1),
                            min(48, base.num_envs-1), min(102, base.num_envs-1)]))
        physical = {k: v.clone() for k, v in base._trajectory_state('before').items()}
        np.savez_compressed(root/'physical_initial.npz',
                            **{k: v.cpu().numpy() for k, v in physical.items()})
        defaults = snapshot()
        from pxr import Usd, UsdGeom
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        camera_transforms = np.asarray([
            [list(row) for row in UsdGeom.Xformable(stage.GetPrimAtPath(path))
             .ComputeLocalToWorldTransform(Usd.TimeCode.Default())]
            for path in camera._view.prim_paths])
        np.savez_compressed(root/'camera_initial.npz', world_transforms=camera_transforms,
                            intrinsics=camera._data.intrinsic_matrices.cpu().numpy())
        report = dict(complete=False, scope='Static real task scene; no policy or physics steps',
            task_id=data['task_id'], checkpoint_sha256=data['checkpoint_sha256'],
            scene_hash=manifest['scene_hash'], environment_seed=cfg.seed,
            num_envs=base.num_envs, target_lane=lane, selected_lanes=lanes,
            grid_index=cases[0]['grid_index'], source_schedule=bool(source_context),
            kit_version=kit.get_kit_version(), torch_version=torch.__version__,
            initial_launcher_settings=initial_launcher_settings, defaults=defaults,
            render_product_paths=camera._render_product_paths,
            tiling_grid=[columns, rows], kit_frame_after_warmup=kit.get_update_number(),
            phases=[])
        frame_attributes = [attr for attr in camera._annotators['rgba'].get_node().get_attributes()
                            if 'swhFrameNumber' in attr.get_name()]
        render_events = []

        def on_render(event):
            # Carb dictionary Items support string lookup, not dict(Item)'s
            # integer iteration protocol. Only copy known scalar event fields.
            render_events.append({k: json_value(event.payload[k]) for k in (
                'viewport_handle', 'swh_frame_number', 'frame_number',
                'product_path_handle', 'render_status', 'progression')})
            del render_events[:-8]

        render_subscription = omni.usd.get_context().get_rendering_event_stream().create_subscription_to_pop_by_type(
            int(omni.usd.StageRenderingEventType.NEW_FRAME), on_render,
            name='paper-repeatability-render-frame-metadata')
        # A copied annotator buffer is read directly: no sensor history updates,
        # extra rendering, physics, feature encoding, or policy forward passes.
        def read_rgb():
            result = camera._annotators['rgba'].get_data()
            array = result['data'] if isinstance(result, dict) else result
            if isinstance(array, wp.array):
                array = wp.to_torch(array)
            elif not isinstance(array, torch.Tensor):
                array = torch.as_tensor(array)
            expected = (rows*camera.cfg.height, columns*camera.cfg.width)
            if tuple(array.shape[:2]) != expected:
                raise RuntimeError(f'Unexpected tiled buffer {array.shape}; expected {expected}')
            images = []
            for i in lanes:
                y, x = divmod(i, columns)
                images.append(array[y*camera.cfg.height:(y+1)*camera.cfg.height,
                                    x*camera.cfg.width:(x+1)*camera.cfg.width, :3])
            return torch.stack(images).detach().cpu().numpy().copy()

        def metrics(x, y):
            delta = np.abs(x.astype(np.float64)-y.astype(np.float64))
            return dict(mae=float(delta.mean()), maximum=float(delta.max()),
                        changed_fraction=float(np.mean(delta != 0)))

        np.save(root/'initial_rgb.npy', read_rgb())
        # Save the entire live settings tree before mutations for later discovery.
        for tree in ('/rtx', '/rtx-transient', '/app/renderer', '/renderer'):
            try:
                value = json_value(settings.get(tree))
                (root/(tree.replace('/', '_').strip('_')+'_settings.json')).write_text(
                    json.dumps(value, indent=2)+'\n')
            except Exception as exc:
                report.setdefault('settings_tree_errors', {})[tree] = repr(exc)
        for phase in plan:
            for k, v in defaults.items():
                if v is None:
                    settings.destroy_item(k)
                else:
                    settings.set(k, v)
            requested = phase.get('settings', {})
            for k, v in requested.items():
                settings.set(k, v)
            entry = dict(name=phase['name'], requested=requested,
                         external_frame=phase.get('external_frame'),
                         before=snapshot(), samples=[])
            count = int(phase.get('renders', 60))
            if not 1 <= count <= 300:
                raise ValueError('Each phase must request 1..300 render calls')
            stored, previous, first = {}, None, None
            sample_counts = sorted(set(n for n in [1,2,3,4,5,10,20,30,60,90,120,
                                                    *range(max(1,count-5),count+1)] if n<=count))
            for n in range(1, count+1):
                if 'external_frame' in phase:
                    setting = phase['external_frame']
                    settings.set_int('/rtx/externalFrameCounter', n if setting=='sequence' else int(setting))
                if phase.get('seed_each_render'):
                    seed_everything(data['seed'])
                base.sim.render()
                if n not in sample_counts:
                    continue
                rgb = read_rgb()
                reread = read_rgb()
                first = rgb if first is None else first
                entry['samples'].append(dict(render_count=n, kit_frame=kit.get_update_number(),
                    annotator_frame={attr.get_name(): json_value(attr.get()) for attr in frame_attributes},
                    render_events=list(render_events),
                    external_frame=settings.get('/rtx/externalFrameCounter'),
                    sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                    mean=float(rgb.mean()), reread=metrics(rgb,reread),
                    from_first=metrics(rgb,first),
                    from_previous=None if previous is None else metrics(rgb,previous)))
                stored[f'frame_{n}'] = rgb
                previous = rgb
            np.savez_compressed(root/(phase['name']+'.npz'), **stored)
            entry['after'] = snapshot()
            entry['requested_settings_honored'] = {
                k: entry['after'][k] == v for k,v in requested.items()}
            report['phases'].append(entry)
            (root/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
            print('[RENDER REPEAT] '+json.dumps(dict(name=phase['name'],
                last=entry['samples'][-1], honored=entry['requested_settings_honored'])), flush=True)
        report['physical_state_max_abs_changes'] = {
            k: float((v-base._trajectory_state('before')[k]).abs().max())
            for k,v in physical.items()}
        report['control_steps'] = int(base.common_step_counter)
        camera_after = np.asarray([
            [list(row) for row in UsdGeom.Xformable(stage.GetPrimAtPath(path))
             .ComputeLocalToWorldTransform(Usd.TimeCode.Default())]
            for path in camera._view.prim_paths])
        report['camera_transform_max_abs_change'] = float(np.abs(camera_after-camera_transforms).max())
        if max(report['physical_state_max_abs_changes'].values()) != 0 or report['control_steps'] != 0:
            raise RuntimeError('Physical state changed during render-only probe')
        report['elapsed_capture_seconds'] = time.monotonic()-started
        report['complete'] = True
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        render_subscription.unsubscribe()
    finally:
        raw.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--probe_output', required=True)
    parser.add_argument('--probe_plan', required=True)
    PROBE_ARGS, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    viewer.play = probe
    viewer.main()
