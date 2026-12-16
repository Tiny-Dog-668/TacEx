"""Optional, reversible training instrumentation. No Isaac or torch imports at module load.

Exclusive wall times partition the measurement window; inclusive method times overlap.
CUDA synchronization is deliberately diagnostic and prevents throughput comparisons
against uninstrumented training. Use wall mode for end-to-end throughput instead.
"""
from contextlib import contextmanager
from functools import wraps
from time import perf_counter

GROUPS = ('physics', 'render_camera', 'tactile', 'encoders', 'ppo_update',
          'policy_inference', 'rollout_recording', 'environment', 'other')

DIRECTIONS = {
    'physics': 'Compare environment-count scaling; inspect contact/solver cost. Changing dt, decimation or solver iterations changes the experiment.',
    'render_camera': 'Inspect actual rendered resolutions and camera buffer readback. Downsample32 currently still renders and encodes at 224x224; changing that requires a new observation experiment.',
    'tactile': 'Inspect Taxim kernels, fixed calibration tensors and reset image generation. Evaluation-only caches already exist; do not enable them for training without equivalence checks.',
    'encoders': 'Inspect visual/tactile batch sizes, interpolation and finite-check synchronizations. Mixed precision or smaller images require numerical/learning validation.',
    'ppo_update': 'Inspect minibatch sizes, launch overhead and the Python GAE loop. Changing rollout, epochs or minibatches changes PPO semantics.',
    'policy_inference': 'Inspect scaler/policy launches and batching before increasing network size.',
    'rollout_recording': 'Inspect memory writes and normalization; preserve the transition order and on-policy rollout boundaries.',
    'environment': 'Inspect per-environment .item()/int()/tolist() and reset bookkeeping; batch GPU-to-CPU snapshots where equivalent.',
    'other': 'Inspect trainer scalar logging, Python dispatch and timer synchronization overhead before attributing this remainder to hardware.',
}


class TrainingTimer:
    def __init__(self, *, mode='sync', clock=perf_counter, synchronize=lambda: None):
        if mode not in ('sync', 'wall'):
            raise ValueError('mode must be sync or wall')
        self.mode = mode
        self.clock = clock
        self.synchronize = synchronize
        self.active = False
        self.started = None
        self.elapsed = None
        self.completed_steps = 0
        self.stages = {}
        self.stack = []
        self.originals = []
        self.hooks = []
        self._attached = set()

    def start(self):
        if self.started is not None:
            raise RuntimeError('Timer already started')
        self.synchronize()  # Flush warmup work, including in wall mode.
        self.started = self.clock()
        self.active = True

    @contextmanager
    def stage(self, name, group):
        if not self.active or self.mode == 'wall':
            yield
            return
        self.synchronize()
        frame = [name, group, self.clock(), 0.]
        self.stack.append(frame)
        try:
            yield
        finally:
            self.synchronize()
            elapsed = self.clock() - frame[2]
            self.stack.pop()
            entry = self.stages.setdefault(name, dict(group=group, calls=0, inclusive_seconds=0., exclusive_seconds=0.))
            entry['calls'] += 1
            entry['inclusive_seconds'] += elapsed
            entry['exclusive_seconds'] += max(0., elapsed-frame[3])
            if self.stack:
                self.stack[-1][3] += elapsed

    def attach(self, owner, method, name, group, *, required=True):
        if not hasattr(owner, method):
            if required:
                raise AttributeError(f'Missing profiling hook: {name} ({method})')
            return
        key = (id(owner), method)
        if key in self._attached:
            return
        self._attached.add(key)
        self.hooks.append(name)
        if self.mode == 'wall':
            return
        original = getattr(owner, method)
        had_own = method in owner.__dict__

        @wraps(original)
        def measured(*args, **kwargs):
            with self.stage(name, group):
                return original(*args, **kwargs)
        self.originals.append((owner, method, original, had_own))
        setattr(owner, method, measured)

    def instrument(self, base, agent):
        """Wrap actual runtime instances; never edit their classes or source files."""
        self.attach(base.sim, 'step', 'simulation/step', 'physics')
        self.attach(base.sim, 'forward', 'simulation/forward', 'physics')
        self.attach(base.sim, 'render', 'render/rtx', 'render_camera')
        for method in ('_pre_physics_step', '_apply_action', '_get_dones', '_get_rewards',
                       '_reset_idx', '_get_observations'):
            self.attach(base, method, 'environment/'+method[1:], 'environment')
        self.attach(base, '_rgb', 'encoders/image_preprocessing', 'encoders', required=False)
        self.attach(base.scene, 'update', 'environment/scene_update', 'environment')
        self.attach(base.scene, 'write_data_to_sim', 'environment/scene_write', 'environment')
        self.attach(base.encoders, 'forward', 'encoders/forward', 'encoders')
        self.attach(base.encoders, 'forward_spatial', 'encoders/forward_spatial', 'encoders', required=False)
        for name in ('vision', 'tactile'):
            encoder = getattr(base.encoders, name, None)
            if encoder is not None:
                self.attach(encoder, 'forward', 'encoders/'+name, 'encoders')
        camera = getattr(base, 'third_person_camera', None)
        if camera is not None:
            self.attach(camera, '_update_buffers_impl', 'camera/third_person', 'render_camera')
        for name in ('left', 'right', 'left_down', 'right_down'):
            sensor = getattr(base, 'gsmini_'+name, None)
            if sensor is None:
                continue
            self.attach(sensor, '_update_buffers_impl', 'tactile/'+name+'/sensor_update', 'tactile')
            self.attach(sensor, 'reset', 'tactile/'+name+'/sensor_reset', 'tactile')
            camera = getattr(sensor, 'camera', None)
            if camera is not None:
                self.attach(camera, '_update_buffers_impl', 'camera/'+name+'/depth_readback', 'render_camera')
            optical = getattr(sensor, 'optical_simulator', None)
            if optical is not None:
                self.attach(optical, 'optical_simulation', 'tactile/'+name+'/taxim', 'tactile')
                self.attach(optical, 'reset_optical_simulation', 'tactile/'+name+'/taxim_reset', 'tactile', required=False)
        self.attach(agent, 'act', 'policy/act', 'policy_inference')
        self.attach(agent, 'record_transition', 'rollout/record_transition', 'rollout_recording')
        self.attach(agent, '_update', 'ppo/update', 'ppo_update')

    def bind_window(self, agent, *, start_step, warmup_steps):
        """Measure after full warmup rollouts, counting only completed vector steps."""
        original_pre, original_post = agent.pre_interaction, agent.post_interaction
        for name, original in (('pre_interaction', original_pre), ('post_interaction', original_post)):
            self.originals.append((agent, name, original, name in agent.__dict__))

        @wraps(original_pre)
        def pre(*args, **kwargs):
            step = kwargs['timestep'] if 'timestep' in kwargs else args[0]
            if step-start_step == warmup_steps:
                self.start()
            return original_pre(*args, **kwargs)

        @wraps(original_post)
        def post(*args, **kwargs):
            result = original_post(*args, **kwargs)
            if self.active:
                self.completed_steps += 1
            return result
        agent.pre_interaction, agent.post_interaction = pre, post

    def finish(self, *, num_envs, expected_steps, rollout):
        if self.stack:
            raise RuntimeError('Unclosed timing stage')
        if self.started is not None and self.elapsed is None:
            self.synchronize()
            self.elapsed = self.clock()-self.started
        self.active = False
        elapsed = self.elapsed or 0.
        totals = {group: 0. for group in GROUPS}
        for entry in self.stages.values():
            totals[entry['group']] += entry['exclusive_seconds']
        totals['other'] += max(0., elapsed-sum(totals.values()))
        groups = {key: dict(seconds=value, percent=100*value/elapsed if elapsed else None)
                  for key, value in totals.items()} if self.mode == 'sync' else {}
        for entry in self.stages.values():
            entry['inclusive_ms_per_call'] = 1000*entry['inclusive_seconds']/entry['calls']
            entry['exclusive_ms_per_call'] = 1000*entry['exclusive_seconds']/entry['calls']
        updates = self.stages.get('ppo/update', {}).get('calls') if self.mode == 'sync' else None
        complete = self.completed_steps == expected_steps and elapsed > 0
        if self.mode == 'sync':
            complete &= updates == expected_steps//rollout
        return dict(complete=bool(complete), mode=self.mode, measured_vector_steps=self.completed_steps,
                    expected_vector_steps=expected_steps, num_envs=num_envs, wall_seconds=elapsed,
                    vector_steps_per_second=self.completed_steps/elapsed if elapsed else None,
                    transitions_per_second=self.completed_steps*num_envs/elapsed if elapsed else None,
                    ppo_updates=updates, expected_ppo_updates=expected_steps//rollout,
                    groups=groups, stages=self.stages, installed_hooks=self.hooks,
                    accounting='groups are exclusive wall times, sum to 100%; inclusive method times overlap',
                    caveat='sync mode inserts CUDA barriers and alters throughput; use wall mode for throughput comparisons',
                    optimization_directions=[dict(group=key, percent=groups[key]['percent'], direction=DIRECTIONS[key])
                                             for key in sorted(groups, key=lambda k: totals[k], reverse=True)])

    def close(self):
        for owner, name, original, had_own in reversed(self.originals):
            if had_own:
                setattr(owner, name, original)
            else:
                delattr(owner, name)
        self.originals.clear()
