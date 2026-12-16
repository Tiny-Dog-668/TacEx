"""Browse saved policy trajectories by policy, evaluation and grid position.

One pose-only scene plus a fixed third-person viewport, freshly rendered from
the saved camera configuration. No policy inference, sensor or physics steps.
--list and --check work without Isaac. Historical trajectories are never edited.
"""

import argparse
import copy
import csv
import math
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

import view_paper_trajectory as legacy
from paper_replay_catalog import build_catalog, RecordingCatalog, LazyRecordings

REPO = legacy.REPO
EXTRA_RECORDINGS = Path(__file__).with_name('paper_replay_extra_recordings.json')


def source_path(value, repo):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(repo) / path).resolve()


def build_playlist(analysis_path, grid_indices=None, evaluation_ids=None, *, repo=REPO):
    """Re-count source CSVs; select the intersection, never infer it from a name."""
    analysis = legacy.read_json(analysis_path)
    sources = analysis['sources']
    if not sources or len(sources) != analysis['n_evaluations']:
        raise ValueError('Analysis evaluation count differs from its sources')
    if len({s['id'] for s in sources}) != len(sources):
        raise ValueError('Duplicate evaluation IDs')
    grids, positions, fail_sets, recorded = None, {}, [], []
    for source in sources:
        run = source_path(source['run'], repo)
        for name in ('summary.json', 'trials.csv', 'schedule.json'):
            legacy.verify_hash(run/name, source[name+'_sha256'])
        summary = legacy.read_json(run/'summary.json')
        if (not summary.get('complete') or summary['task_id'] != analysis['task_id']
                or summary.get('action_source') != 'policy'):
            raise ValueError('Expected complete, task-matched policy evaluations')
        with (run/'trials.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        by_grid = {int(r['grid_index']): r for r in rows}
        if len(rows) != summary['trials'] or len(by_grid) != len(rows):
            raise ValueError('Expected one complete, unique grid per evaluation')
        current = set(by_grid)
        if grids is not None and current != grids:
            raise ValueError('Source evaluation grids differ')
        grids = current
        if sum(int(r['success']) for r in rows) != summary['successes']:
            raise ValueError('Source CSV and summary success counts differ')
        failed = set()
        for grid, row in by_grid.items():
            if row['success'] not in ('0', '1'):
                raise ValueError('Invalid success flag')
            xy = (float(row['x']), float(row['y']))
            if grid in positions and positions[grid] != xy:
                raise ValueError('Source grid coordinates differ')
            positions[grid] = xy
            if row['success'] == '0':
                failed.add(grid)
        fail_sets.append(failed)
        if (run/'trajectories/manifest.json').exists():
            manifest = legacy.read_json(run/'trajectories/manifest.json')
            if manifest.get('complete'):
                recorded.append((source, run, by_grid))
    common = sorted(set.intersection(*fail_sets))
    if common != sorted(analysis['all_fail_ids']):
        raise ValueError('Declared all-failure positions differ from source CSVs')
    selected = common if grid_indices is None else list(grid_indices)
    if not selected or len(set(selected)) != len(selected) or set(selected)-set(common):
        raise ValueError('Select unique positions that failed in every source evaluation')
    available = {source['id'] for source, _, _ in recorded}
    if evaluation_ids is not None:
        if not evaluation_ids or len(set(evaluation_ids)) != len(evaluation_ids) or set(evaluation_ids)-available:
            raise ValueError('Selected evaluation has no complete trajectory recording')
        recorded = [v for v in recorded if v[0]['id'] in evaluation_ids]
    if not recorded:
        raise ValueError('No complete recorded source evaluations are available')
    playlist = []
    # Grid-major order puts two recordings of the same location next to each other.
    for grid in selected:
        for source, run, rows in recorded:
            row = rows[grid]
            playlist.append(dict(evaluation=source['id'], run=run, grid_index=grid,
                round_index=int(row['round_index']), x=positions[grid][0], y=positions[grid][1],
                checkpoint_sha256=source['checkpoint_sha256'], scene_hash=source['scene_hash'],
                source_count=len(sources), expected_steps=int(row['episode_steps'])))
    if evaluation_ids is None:
        playlist.extend(load_extra_recordings(analysis, selected, repo))
    return playlist


def load_extra_recordings(analysis, selected, repo):
    """Append explicitly listed reference trajectories without changing cohort statistics."""
    if not EXTRA_RECORDINGS.exists():
        return []
    config=legacy.read_json(EXTRA_RECORDINGS)
    if (analysis['task_id']!=config['target_task_id'] or not any(
            s['checkpoint_sha256']==config['target_checkpoint_sha256'] for s in analysis['sources'])):
        return []
    result=[]
    for source in config['recordings']:
        if source['grid_index'] not in selected:
            continue
        run=source_path(source['run'],repo)
        for name in ('summary.json','trials.csv','schedule.json'):
            legacy.verify_hash(run/name,source[name+'_sha256'])
        summary=legacy.read_json(run/'summary.json')
        if (not summary.get('complete') or summary.get('action_source')!='policy'
                or any(summary[k]!=source[k] for k in ('task_id','checkpoint_sha256','scene_hash'))):
            raise ValueError('Additional recording evaluation identity differs')
        with (run/'trials.csv').open() as stream:
            rows=[r for r in csv.DictReader(stream) if int(r['grid_index'])==source['grid_index']
                  and int(r['round_index'])==source['round_index']]
        if len(rows)!=1 or rows[0]['success'] not in ('0','1'):
            raise ValueError('Expected one additional recorded trial')
        row=rows[0]
        result.append(dict(evaluation=source['label'],run=run,grid_index=source['grid_index'],
            round_index=source['round_index'],x=float(row['x']),y=float(row['y']),
            checkpoint_sha256=source['checkpoint_sha256'],scene_hash=source['scene_hash'],
            task_id=source['task_id'],expected_steps=int(row['episode_steps']),
            expected_success=int(row['success']),additional_recording=True,
            selection_note='additional reference: recorded '+('success' if row['success']=='1' else 'failure')))
    return result


def load_recording(item):
    for name, expected in item.get('source_hashes', {}).items():
        legacy.verify_hash(item['run'] / name, expected)
    trace = legacy.load_trace(item['run'], item['grid_index'], item['round_index'])
    if 'trajectory_sha256' in item:
        legacy.verify_hash(trace['path'], item['trajectory_sha256'])
    if (int(trace['entry']['success']) != item.get('expected_success',0)
            or int(trace['entry']['steps']) != item['expected_steps']
            or trace['metadata']['checkpoint_sha256'] != item['checkpoint_sha256']
            or trace['metadata']['scene_hash'] != item['scene_hash']
            or ('task_id' in item and trace['metadata']['task_id']!=item['task_id'])):
        raise ValueError('Recorded trajectory differs from its selected evaluation')
    if not np.allclose(trace['frames']['object_pos'][0, :2], [item['x'], item['y']], atol=1e-5, rtol=0):
        raise ValueError('Recorded starting position differs from the selected grid')
    with np.load(trace['path'], allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    count = int(trace['entry']['steps'])
    for key in ('policy_mean_actions', 'processed_actions'):
        if key not in arrays or arrays[key].shape != (count, 5) or not np.isfinite(arrays[key]).all():
            raise ValueError(f'Missing or invalid recorded action: {key}')
    trace.update(item=item, arrays=arrays, steps=count)
    return trace


def sample_recording(trace, index, after=False):
    """Decision t uses BEFORE[t] and action[t]; terminal T has no new action.

    Poses [D] use env-local world axes (XYZ m, wxyz); actions [5] are
    robot-base-frame dx/dy/dz/dyaw plus gripper command, as recorded.
    """
    if not 0 <= index <= trace['steps']:
        raise ValueError('Frame outside the recording')
    terminal = index == trace['steps']
    decision = trace['steps']-1 if terminal else index
    phase = 'after' if terminal or after else 'before'
    arrays = trace['arrays']
    state_keys = ('joint_pos', 'joint_vel', 'object_pos', 'object_quat',
                  'object_lin_vel', 'object_ang_vel', 'tcp_pos')
    return dict(state={k: arrays[f'{k}_{phase}'][decision] for k in state_keys},
        time_s=(decision + int(phase == 'after')) * trace['dt'],
        phase='terminal' if terminal else phase, decision=None if terminal else decision,
        mean=None if terminal else arrays['policy_mean_actions'][decision],
        command=None if terminal else arrays['processed_actions'][decision])


def check_compatible(traces):
    first = traces[0]
    for trace in traces[1:]:
        if trace['dt'] != first['dt'] or any(trace['metadata'][k] != first['metadata'][k]
                for k in ('scene_hash', 'joint_names', 'action_scales')):
            raise ValueError('Recordings cannot share one scene/camera/control timeline')
        browser_pair = all(t.get('item', {}).get('browser_recording') for t in (first, trace))
        if browser_pair and trace['item']['scene_signature'] != first['item']['scene_signature']:
            raise ValueError('Recordings cannot share one scene/camera/control timeline')
        if trace['metadata']['task_id']!=first['metadata']['task_id'] and not (
                (trace.get('item',{}).get('additional_recording') or browser_pair)
                and first['metadata'].get('reward_protocol')
                and trace['metadata'].get('reward_protocol')==first['metadata'].get('reward_protocol')):
            raise ValueError('Recordings cannot share one scene/camera/control timeline')


def spawn_third_person_view(cfg, scene):
    """USD camera/viewport only: no TiledCamera, annotator or sensor updates."""
    import torch
    from pxr import Sdf
    from isaaclab.utils.math import convert_camera_frame_orientation_convention
    from omni.kit.viewport.utility import create_viewport_window

    camera = cfg.third_person_camera
    if camera is None or camera.spawn is None:
        raise ValueError('Recorded configuration has no third-person camera')
    if camera.prim_path.rsplit('/', 1)[0] != scene.env_regex_ns:
        raise ValueError('This viewer expects an environment-root-mounted third-person camera')
    path = scene.env_prim_paths[0] + '/' + camera.prim_path.rsplit('/', 1)[-1]
    spawn = copy.deepcopy(camera.spawn)
    if spawn.vertical_aperture is None:
        spawn.vertical_aperture = spawn.horizontal_aperture * camera.height / camera.width
    spawn.lock_camera = True
    # Saved wxyz offset in its declared convention -> USD camera OpenGL axes.
    rotation = convert_camera_frame_orientation_convention(
        torch.tensor(camera.offset.rot, dtype=torch.float32)[None],
        origin=camera.offset.convention, target='opengl')[0].tolist()
    spawn.func(path, spawn, translation=camera.offset.pos, orientation=rotation)
    window = create_viewport_window('Third-person camera | RE-RENDERED replay',
        width=420, height=450, camera_path=Sdf.Path(path))
    if window is None:
        raise RuntimeError('Could not create the third-person viewport window')
    window.viewport_api.resolution = (camera.width, camera.height)
    window.viewport_api.fill_frame = False
    return window


def view(args, traces, app):
    import torch
    import omni.ui as ui
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext
    import isaaclab.utils.math as math_utils
    from tacex_tasks.paper_grasping.control import PaperControl
    from tacex_tasks.paper_grasping.env import scene_contract
    from tacex_tasks.paper_grasping.artifacts import json_hash

    print('[PAPER FAILURES] Restoring saved scene configuration',flush=True)
    cfg, manifest = legacy.scene_config(traces[0], args.checkpoint)
    cfg.sim.device = args.device
    cfg.scene.num_envs = 1  # Explicit one-scene display, never a policy evaluation.
    if json_hash(scene_contract(cfg)) != manifest['scene_hash']:
        raise ValueError('Scene/assets differ from the recorded evaluation')
    sim = SimulationContext(cfg.sim)
    print('[PAPER FAILURES] Creating one playback scene',flush=True)
    scene = InteractiveScene(cfg.scene)
    robot, obj = Articulation(cfg.robot), RigidObject(cfg.can)
    scene.articulations['robot'], scene.rigid_objects['can'] = robot, obj
    PaperControl._spawn_drawer_scene_geometry(SimpleNamespace(cfg=cfg, scene=scene))
    scene.clone_environments(copy_from_source=False)
    for name in ('ground', 'light'):
        asset = getattr(cfg, name)
        asset.spawn.func(asset.prim_path, asset.spawn, translation=asset.init_state.pos,
                         orientation=asset.init_state.rot)
    if scene.sensors:
        raise ValueError('Pose replay must not instantiate image/tactile sensors')
    print('[PAPER FAILURES] Initializing physics handles for pose writes',flush=True)
    sim.reset()
    scene.reset()
    print('[PAPER FAILURES] Pose-write handles initialized',flush=True)
    origin = scene.env_origins[0]
    root = robot.data.default_root_state.clone()
    root[:, :3] += origin
    robot.write_root_state_to_sim(root)
    order = legacy.joint_order(traces[0]['metadata']['joint_names'], list(robot.joint_names))
    body = robot.find_bodies('panda_hand')[0][0]
    offset = torch.tensor([[0., 0., .11841]], device=sim.device)
    identity = torch.tensor([[1., 0., 0., 0.]], device=sim.device)

    def observer_camera(kind):
        center = traces[state['selected']]['frames']['object_pos'][0]
        target = [float(center[0])+float(origin[0]), float(center[1])+float(origin[1]), .12+float(origin[2])]
        offsets = {'oblique': (.65,.65,.55), 'side': (0.,-.8,.15), 'top': (0.,.01,1.)}
        sim.set_camera_view([target[i]+offsets[kind][i] for i in range(3)], target)

    catalog = traces.catalog if isinstance(traces, LazyRecordings) else None
    widgets = {}
    initial = catalog.select(0, grid=args.start_grid) if catalog and args.start_grid is not None else 0
    state = dict(selected=initial, playing=not args.start_paused, last=None, syncing=False,
                 deadline=time.monotonic()+traces[initial]['dt']/args.speed)
    observer_camera('oblique')
    print('[PAPER FAILURES] Creating fixed third-person viewport',flush=True)
    third = spawn_third_person_view(cfg, scene)
    panel = ui.Window('Recorded trajectories | timeline and actions', width=880, height=720 if catalog else 480)
    with panel.frame:
        with ui.VStack(spacing=6):
            source_label = ui.Label('', word_wrap=True, height=62)
            ui.Label('Third-person window is RE-RENDERED from recorded poses; historical policy RGB was not saved.',
                     word_wrap=True, height=34)
            status_label = ui.Label('', word_wrap=True, height=36)
            action_label = ui.Label('', word_wrap=True, height=64)
            ui.Label('dx/dy/dz/dyaw: robot-base frame; gripper: negative=close, positive=open.', height=20)
            slider = ui.IntSlider(min=0, max=traces[initial]['steps'])

            def select(index, autoplay=False):
                target = index % len(traces)
                # Validate/load before changing the visible selection. A failed
                # load must leave the previous trajectory and controls intact.
                trace = traces[target]
                state.update(selected=target, playing=autoplay, last=None,
                             deadline=time.monotonic()+trace['dt']/max(.05, speed.model.as_float))
                slider.max=trace['steps']
                slider.model.set_value(0)
                if catalog:
                    sync_selectors()

            def choose_catalog(**selection):
                if state['syncing']:
                    return
                try:
                    select(catalog.select(state['selected'], **selection))
                    widgets['error'].text = ''
                except (ValueError, OSError, KeyError) as exc:
                    state['playing'] = False
                    widgets['error'].text = str(exc)
                    sync_selectors()

            def sync_selectors():
                state['syncing'] = True
                try:
                    item = catalog.items[state['selected']]
                    widgets['policy'].model.get_item_value_model().set_value(catalog.policies.index(item['policy_label']))
                    widgets['runs'] = catalog.runs(item['policy_label'])
                    widgets['run_frame'].clear()
                    with widgets['run_frame']:
                        combo = ui.ComboBox(widgets['runs'].index(item['run']),
                                            *[r.name for r in widgets['runs']])
                        combo.model.add_item_changed_fn(lambda model, _, choices=tuple(widgets['runs']):
                            choose_catalog(run=choices[model.get_item_value_model().as_int]))
                        widgets['run'] = combo
                    widgets['grid'].model.set_value(item['grid_index'])
                    available = catalog.positions(state['selected'])
                    widgets['available'].text = (f'{len(available)} positions; grid {available[0]}..{available[-1]}; '
                        f"round {item['round_index']}; {item['selection_note']}")
                finally:
                    state['syncing'] = False

            if catalog:
                with ui.HStack(height=26):
                    ui.Label('Policy / training seed', width=165)
                    widgets['policy'] = ui.ComboBox(0, *catalog.policies)
                    widgets['policy'].model.add_item_changed_fn(lambda model, _:
                        choose_catalog(policy=catalog.policies[model.get_item_value_model().as_int]))
                with ui.HStack(height=26):
                    ui.Label('Evaluation recording', width=165)
                    widgets['run_frame'] = ui.Frame()
                with ui.HStack(height=26):
                    ui.Label('Grid index', width=80)
                    widgets['grid'] = ui.IntField(width=85)
                    ui.Button('Go to position', width=130, clicked_fn=lambda:
                        choose_catalog(grid=widgets['grid'].model.as_int))

                    def adjacent(delta):
                        try:
                            select(catalog.adjacent_position(state['selected'], delta))
                            widgets['error'].text = ''
                        except (ValueError, OSError, KeyError) as exc:
                            state['playing'] = False
                            widgets['error'].text = str(exc)

                    ui.Button('Previous position', clicked_fn=lambda: adjacent(-1))
                    ui.Button('Next position', clicked_fn=lambda: adjacent(1))
                widgets['available'] = ui.Label('', height=20)
                widgets['error'] = ui.Label('', word_wrap=True, height=30,
                                            style={'color': 0xff5555ff})
                sync_selectors()

            def toggle():
                state['playing'] = not state['playing']
                state['deadline'] = time.monotonic()+traces[state['selected']]['dt']/max(.05,speed.model.as_float)

            def seek(delta):
                state['playing'] = False
                slider.model.set_value(max(0,min(traces[state['selected']]['steps'],slider.model.as_int+delta)))

            with ui.HStack():
                ui.Button('Play / Pause', clicked_fn=toggle)
                ui.Button('Previous step', clicked_fn=lambda: seek(-1))
                ui.Button('Next step', clicked_fn=lambda: seek(1))
                ui.Button('Restart', clicked_fn=lambda: (slider.model.set_value(0), state.update(last=None)))
            with ui.HStack():
                ui.Label('Speed', width=55)
                speed = ui.FloatSlider(min=.05,max=2.)
                speed.model.set_value(args.speed)
                ui.Label('Next recording at end',width=160)
                advance = ui.CheckBox()
                advance.model.set_value(catalog is None)
                ui.Label('Loop playlist',width=90)
                loop = ui.CheckBox()
                loop.model.set_value(False)
            with ui.HStack():
                ui.Label('Show result of selected action',width=230)
                after = ui.CheckBox()
                after.model.set_value(False)
                ui.Button('Previous recording',clicked_fn=lambda: select(state['selected']-1))
                ui.Button('Next recording',clicked_fn=lambda: select(state['selected']+1))
            if catalog is None:
                with ui.HStack():
                    for i, trace in enumerate(traces):
                        item=trace['item']
                        ui.Button(f"{item['evaluation']} / {item['grid_index']}",clicked_fn=lambda i=i: select(i))
            with ui.HStack():
                for kind in ('oblique','side','top'):
                    ui.Button(kind.title(),clicked_fn=lambda kind=kind: observer_camera(kind))
                ui.Button('Show third-person window',clicked_fn=lambda: setattr(third,'visible',True))
    print(f'[PAPER FAILURES] {len(traces)} recorded episodes; one scene; no policy/physics steps; '
          'third-person camera is re-rendered, not archived policy input',flush=True)
    rendered=0
    try:
        while app.is_running():
            trace = traces[state['selected']]
            index = min(slider.model.as_int,trace['steps'])
            if index != slider.model.as_int:
                slider.model.set_value(index)
            now=time.monotonic()
            if state['playing'] and now>=state['deadline']:
                if index<trace['steps']:
                    index+=1
                    slider.model.set_value(index)
                elif advance.model.as_bool and (state['selected']+1<len(traces) or loop.model.as_bool):
                    select(state['selected']+1,autoplay=True)
                    trace=traces[state['selected']]
                    index=0
                elif loop.model.as_bool and not advance.model.as_bool:
                    index=0
                    slider.model.set_value(0)
                else:
                    state['playing']=False
                state['deadline']=now+trace['dt']/max(.05,speed.model.as_float)
            stamp=(state['selected'],index,after.model.as_bool,state['playing'])
            if stamp!=state['last']:
                sample=sample_recording(trace,index,after.model.as_bool)
                values={k:torch.as_tensor(v,dtype=torch.float32,device=sim.device)[None]
                        for k,v in sample['state'].items()}
                robot.write_joint_state_to_sim(values['joint_pos'][:,order],values['joint_vel'][:,order])
                obj.write_root_pose_to_sim(torch.cat([values['object_pos']+origin,values['object_quat']],dim=-1))
                obj.write_root_velocity_to_sim(torch.cat([values['object_lin_vel'],values['object_ang_vel']],dim=-1))
                sim.forward()  # Kinematics/fabric only; NEVER advance physics.
                actual=math_utils.combine_frame_transforms(robot.data.body_link_pos_w[:,body],
                    robot.data.body_link_quat_w[:,body],offset,identity)[0][0]-origin
                error=float(torch.linalg.vector_norm(actual-values['tcp_pos'][0]))
                if error>.002:
                    raise ValueError(f'Recorded/live TCP mismatch {error:.6f}m')
                item=trace['item']
                selection_note=item.get('selection_note')
                if selection_note is None:
                    selection_note=f"failed in {item['source_count']}/{item['source_count']} evaluations"
                source_label.text=(f"Recording {state['selected']+1}/{len(traces)} | {item.get('method',item['evaluation'])} | "
                    f"grid {item['grid_index']} XY=({item['x']:.3f},{item['y']:.3f}) | "
                    f"{selection_note}\n{item.get('policy_label', trace['metadata']['task_id'])}\n{trace['run'].name}")
                status_label.text=(f"{'PLAYING' if state['playing'] else 'PAUSED'} | state {index}/{trace['steps']} "
                    f"{sample['phase']} | time {sample['time_s']:.3f}s | object Z {float(values['object_pos'][0,2]):.4f}m | "
                    f"FK error {error:.6f}m | recorded {trace['entry']['termination_reason']}")
                if sample['decision'] is None:
                    action_label.text='TERMINAL STATE: no new policy decision or action at this frame.'
                else:
                    fmt=lambda v:'['+', '.join(f'{x:+.4f}' for x in v)+']'
                    action_label.text=(f"Recorded decision {sample['decision']+1} | showing {sample['phase']} state\n"
                        f"Policy mean: {fmt(sample['mean'])}\nExecuted scaled/clipped command: {fmt(sample['command'])}")
                state['last']=stamp
            # Both viewports display this recorded state; GUI rendering never
            # feeds a policy, and changing the main camera cannot change motion.
            sim.render()
            rendered+=1
            if args.render_frames and rendered>=args.render_frames:
                print(f'[PAPER FAILURES] Completed {rendered} render-only verification frames',flush=True)
                break
            time.sleep(.005)
    finally:
        panel.visible=False
        third.destroy()
        sim.clear_all_callbacks()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--analysis',help='Original all-failure analysis mode (unchanged)')
    source.add_argument('--runs',nargs='+',help='Explicit recorded evaluation directories to browse')
    parser.add_argument('--evaluation_root',type=Path,default=REPO/'logs/paper_grasping/evaluation',
                        help='Root to discover recorded evaluations when --analysis/--runs are omitted')
    parser.add_argument('--batch',help='Evaluation directory prefix, e.g. repeat5_traj_20261207_195915')
    parser.add_argument('--policies',nargs='+',help='Method names or task IDs; first is initially selected')
    parser.add_argument('--training_seeds',type=int,nargs='+',help='Training seeds to include in the browser')
    parser.add_argument('--grid_indices',type=int,nargs='+',help='Optional positions to include; omit to browse all')
    parser.add_argument('--start_grid',type=int,help='Initially selected grid; keeps all other positions browsable')
    parser.add_argument('--evaluation_ids',nargs='+',help='Recorded source IDs, e.g. E01 E02')
    parser.add_argument('--checkpoint',help='Optional relocated original checkpoint, still hash-checked')
    parser.add_argument('--speed',type=float,default=.2)
    parser.add_argument('--start_paused',action='store_true')
    parser.add_argument('--render_frames',type=int,default=0,help='Exit after this many display refreshes;0 keeps the GUI open')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--list',action='store_true')
    mode.add_argument('--check',action='store_true')
    args,unknown=parser.parse_known_args()
    if not math.isfinite(args.speed) or not .05<=args.speed<=2:
        parser.error('speed must be in0.05..2')
    if args.render_frames<0:
        parser.error('render_frames must be nonnegative')
    if args.analysis:
        if args.batch or args.policies or args.training_seeds or args.start_grid is not None:
            parser.error('--batch/--policies/--training_seeds/--start_grid apply to the browser, not --analysis')
        playlist=build_playlist(args.analysis,args.grid_indices,args.evaluation_ids)
        catalog=None
    else:
        if args.evaluation_ids:
            parser.error('--evaluation_ids requires --analysis; select runs in the browser or use --runs')
        if args.check and not args.grid_indices:
            parser.error('Browser --check requires --grid_indices to bound NPZ verification')
        playlist, skipped=build_catalog(args.evaluation_root,runs=args.runs,batch=args.batch,
            policies=args.policies,training_seeds=args.training_seeds,grid_indices=args.grid_indices)
        catalog=RecordingCatalog(playlist)
        if args.start_grid is not None:
            catalog.select(0,grid=args.start_grid)  # Reject unavailable positions before starting Kit.
        print(f'[PAPER REPLAY] {len(catalog.policies)} policies/checkpoints; '
              f'{len({v["run"] for v in playlist})} evaluations; {len(playlist)} episodes; '
              'NPZ loading is on demand (cache <=4 episodes)',flush=True)
        if skipped:
            print(f'[PAPER REPLAY] Skipped {len(skipped)} unavailable/incompatible evaluations',flush=True)
            for reason in skipped[:5]:print(f'[PAPER REPLAY] {reason}',flush=True)
    if catalog and args.list and not args.grid_indices:
        print('policy,recorded_episodes,source',flush=True)
        for policy in catalog.policies:
            for run in catalog.runs(policy):
                print(f'{policy},{catalog.recording_count(run)},{run}',flush=True)
    elif catalog is None or args.list:
        print('evaluation,grid_index,x_m,y_m,steps,success,source',flush=True)
        for item in playlist:
            print(f"{item['evaluation']},{item['grid_index']},{item['x']:.3f},{item['y']:.3f},"
                  f"{item['expected_steps']},{item.get('expected_success',0)},{item['run']}",flush=True)
    if args.list:
        if unknown:parser.error(f'Unrecognized arguments: {unknown}')
        return
    if catalog:
        traces=LazyRecordings(catalog,load_recording,check_compatible)
    else:
        traces=[load_recording(item) for item in playlist]
        check_compatible(traces)
    if args.check:
        if unknown:parser.error(f'Unrecognized arguments: {unknown}')
        if catalog:
            for i in range(len(traces)):traces[i]
        print(f'[PAPER FAILURES] Verified {len(traces)} source-matched recorded trajectories; no Isaac started')
        return
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device='cpu',headless=False,enable_cameras=False,rendering_mode='balanced')
    args=parser.parse_args()
    if args.headless or args.enable_cameras:
        parser.error('GUI pose viewer: omit --headless and --enable_cameras; only USD viewports are used')
    import os
    os.environ['HEADLESS']='0'
    os.environ['ENABLE_CAMERAS']='0'
    app=AppLauncher(args).app
    try:
        view(args,traces,app)
    except BaseException:
        # Kit shutdown may block before Python prints a pending traceback.
        traceback.print_exc()
        raise
    finally:
        # Isaac Lab2.1.1's STOP callback keeps rendering until PLAY resumes.
        # Unsubscribe it before app.close() stops the timeline, including when
        # scene/window creation raised before the playback loop was entered.
        from isaaclab.sim import SimulationContext
        if SimulationContext.instance() is not None:
            SimulationContext.instance().clear_all_callbacks()
            SimulationContext.clear_instance()
        app.close()


if __name__=='__main__':
    main()
