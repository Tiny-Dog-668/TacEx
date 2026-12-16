"""Profile the existing Paper training loop without editing experiment source.

Use --timing_mode wall for throughput, sync for exclusive stage attribution.
This trains a disposable diagnostic agent; no policy checkpoints are written.
"""
import argparse
import json
from pathlib import Path
import sys
import traceback

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO/'scripts/paper_grasping'))
import _bootstrap
from paper_training_timing import TrainingTimer


def parse_args():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--num_envs', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--checkpoint', help='Optional existing run; normal strict provenance and environment-count checks apply')
    parser.add_argument('--encoder_artifact', default='')
    parser.add_argument('--occlusion_predictor', default='')
    parser.add_argument('--visual_memory_profile',choices=('throughput','checkpointed'))
    parser.add_argument('--warmup_steps', type=int, default=256)
    parser.add_argument('--measure_steps', type=int, default=512)
    parser.add_argument('--timing_mode', choices=('wall', 'sync'), default='sync')
    parser.add_argument('--output', help='New directory, must not already exist')
    parser.add_argument('--gui', action='store_true')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.warmup_steps < 1 or args.measure_steps < 1 or (args.num_envs is not None and args.num_envs < 1):
        parser.error('warmup_steps, measure_steps and num_envs must be positive')
    if args.output and Path(args.output).expanduser().exists():
        parser.error('--output must be a new directory')
    if args.checkpoint and (args.encoder_artifact or args.occlusion_predictor):
        parser.error('Checkpoint profiling restores its saved encoder/predictor')
    _bootstrap.configure_launcher(args)
    return args


def main(args):
    import gymnasium as gym
    import torch
    import yaml
    import tacex_tasks  # noqa: F401
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from tacex_tasks.paper_grasping import runtime
    from tacex_tasks.paper_grasping.artifacts import code_identity, file_hash

    previous = None
    if args.checkpoint:
        cfg, configuration, previous = runtime.restored_cfg(args.task, args.checkpoint,
            num_envs=args.num_envs, device=args.device)
        if args.seed is not None and args.seed != cfg.seed:
            raise ValueError('Checkpoint profiling must retain the saved training seed')
    else:
        cfg = runtime.fresh_cfg(args.task, seed=args.seed if args.seed is not None else 42,
            num_envs=args.num_envs if args.num_envs is not None else 128, device=args.device,
            predictor=args.occlusion_predictor, encoder=args.encoder_artifact)
        configuration = runtime.agent_configuration(cfg.modality, getattr(cfg, 'policy_variant', 'default'))
    if args.visual_memory_profile:
        from tacex_tasks.paper_grasping.methods.visual_pos_aux.memory_profiles import configure_memory_profile
        configure_memory_profile(configuration,args.visual_memory_profile)
    rollout = configuration['agent']['rollouts']
    if args.warmup_steps % rollout or args.measure_steps % rollout:
        raise ValueError(f'Warmup and measurement must each be whole PPO rollouts (multiples of {rollout})')
    start = runtime.checkpoint_steps(args.checkpoint) if args.checkpoint else 0
    target = start+args.warmup_steps+args.measure_steps
    runtime.seed_everything(cfg.seed)
    output = Path(args.output).expanduser().resolve() if args.output else runtime.new_output('profiling', args.task)
    if args.output:
        output.mkdir(parents=True, exist_ok=False)
    # Isolate diagnostic output and suppress disk checkpoint/TensorBoard writes only.
    configuration['agent']['experiment'].update(write_interval=0, checkpoint_interval=0)
    configuration['console'] = {'reward_log_interval': 0}
    configuration['trainer']['timesteps'] = target
    (output/'agent.yaml').write_text(yaml.safe_dump(configuration, sort_keys=False))
    raw = timer = None
    report = dict(complete=False, task=args.task, output=str(output))
    try:
        raw = gym.make(args.task, cfg=cfg)
        base = raw.unwrapped
        if previous:
            runtime.assert_scene(base, previous)
        wrapped = SkrlVecEnvWrapper(raw, ml_framework='torch')
        identity = previous or {'spec':runtime.ALL_TASKS[args.task].to_dict()}
        agent = runtime.build_agent(wrapped, configuration, training=True, run_dir=output, manifest=identity)
        trainer = runtime.make_trainer(wrapped, agent, timesteps=target, start=start, headless=args.headless)
        if args.checkpoint:
            agent.load(args.checkpoint)
        device = torch.device(base.device)
        sync = (lambda: torch.cuda.synchronize(device)) if device.type == 'cuda' else (lambda: None)
        timer = TrainingTimer(mode=args.timing_mode, synchronize=sync)
        timer.instrument(base, agent)
        timer.bind_window(agent, start_step=start, warmup_steps=args.warmup_steps)
        if device.type == 'cuda':
            # Reset peaks at the measurement boundary, not during setup/warmup.
            original_start = timer.start
            def start_measurement():
                original_start()
                torch.cuda.reset_peak_memory_stats(device)
            timer.start = start_measurement
        print(f'[PROFILE] output={output} mode={args.timing_mode} envs={base.num_envs} '
              f'warmup={args.warmup_steps} measure={args.measure_steps} rollout={rollout}', flush=True)
        try:
            trainer.train()
        finally:
            report.update(timer.finish(num_envs=base.num_envs, expected_steps=args.measure_steps, rollout=rollout))
        report.update(task=args.task, seed=cfg.seed, warmup_steps=args.warmup_steps,
            training_execution=dict(
                visual_memory_profile=configuration['agent'].get('visual_memory_profile'),
                update_microbatch_size=configuration['agent'].get('update_microbatch_size',0),
                visual_chunk_size=configuration['models']['policy'].get('visual_chunk_size'),
                visual_gradient_checkpointing=configuration['models']['policy'].get('visual_gradient_checkpointing')),
            training_metrics={name:list(values) for name,values in agent.tracking_data.items()
                if name.startswith(('Performance /','Auxiliary /','Loss /'))},
            scene_hash=base.scene_hash, checkpoint=str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
            checkpoint_sha256=file_hash(args.checkpoint) if args.checkpoint else None,
            source=code_identity(), diagnostic_source={str(p.relative_to(REPO)):file_hash(p)
                for p in (Path(__file__).resolve(), REPO/'tools/paper_training_timing.py')},
            framework=dict(torch=torch.__version__, cuda=torch.version.cuda),
            device=str(device), gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None,
            memory_note='PyTorch allocator peaks only; excludes RTX/PhysX and other processes. Compare with nvidia-smi.',
            existing_optimizations=dict(headless=args.headless,
                third_person_camera_type=type(base.third_person_camera).__name__,
                frozen_encoders=all(not p.requires_grad for p in base.encoders.parameters()),
                vision_profile=cfg.vision_profile,
                evaluation_optimizations_enabled=bool(getattr(base, '_evaluation_optimizations', False))),
            diagnostic_changes='Runtime timing wrappers; disk checkpoint/TensorBoard/reward-console writes disabled. Optional explicit visual execution profile is recorded in training_execution. Physics, observations, action, reward, sensors and effective PPO hyperparameters unchanged.',
            scope='Post-warmup training cycles including PPO and trainer scalar reads; excludes setup, final report, disk checkpoint/TensorBoard writes. No evaluation cache enabled.')
        if args.timing_mode == 'sync':
            for group, entry in report['groups'].items():
                print(f"[PROFILE] {group:20s} {entry['seconds']:9.3f}s {entry['percent']:6.2f}%", flush=True)
        print(f"[PROFILE] complete={report['complete']} samples/s={report['transitions_per_second']:.2f} "
              f"report={output/'timing.json'}", flush=True)
        if not report['complete']:
            raise RuntimeError('Incomplete profiling window or missing expected PPO updates')
    except BaseException as error:
        report['complete'] = False
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if timer is not None:
            timer.close()
        (output/'timing.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
        if raw is not None:
            raw.close()


if __name__ == '__main__':
    from isaaclab.app import AppLauncher
    args = parse_args()
    app = AppLauncher(args).app
    try:
        main(args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
