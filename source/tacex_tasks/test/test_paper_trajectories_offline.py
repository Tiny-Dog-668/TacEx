"""CPU-only regression tests for trajectory storage, diagnosis and sequence replay."""

import csv
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np
import torch

import test_paper_grasping_offline as base

trajectory = base.bootstrap.offline_module("trajectory")
analysis = base.bootstrap.offline_module("trajectory_analysis")


def metadata(checkpoint="unused", digest="checkpoint"):
    return dict(task_id="TacEx-Paper-P-Drawer-Occlusion-Cuboid-v2", scene_hash="scene",
        checkpoint=checkpoint, checkpoint_sha256=digest, reward_protocol="terminal_lift35_v3",
        spec={"modality": "P"}, action_source="policy", seed=42, num_envs=2, schedule_sha256="schedule",
        finger_joint_indices=[7, 8], success_definition={"success_height_m": .0948})


def fields(trials, steps, *, after=False, ends=None, actor=None):
    n = len(trials)
    values = {f"{key}_{'after' if after else 'before'}": np.zeros((n, dim), np.float32)
              for key, dim in trajectory.STATE_DIMS.items()}
    for i, trial in enumerate(trials):
        if trial is not None:
            values[f"object_pos_{'after' if after else 'before'}"][i] = [trial['x'], trial['y'], .06]
    if not after:
        proprio = np.zeros((n, 18), np.float32)
        for i, trial in enumerate(trials):
            proprio[i, 7] = 0 if steps[i] == 0 else (trial["trial_index"]*.2 if trial else 0)
        if actor is None:
            actions = np.zeros((n, 5), np.float32)
            actions[:, 0] = [2+(.1*t["trial_index"] if t else 0) for t in trials]
        else:
            with torch.no_grad():
                actions = actor.compute({"states": {"proprio_obs": torch.from_numpy(proprio)}})[0].numpy()
        values.update(episode_step=np.asarray(steps, np.float32)[:, None]+1,
            actions=actions, policy_mean_actions=actions.copy(),
            actor_proprio_raw=proprio.copy(), actor_proprio_normalized=proprio.copy())
    else:
        end = np.asarray(ends, np.float32)[:, None]
        commands = np.zeros((n, 5), np.float32)
        commands[:, 0] = .05  # Different raw actions can yield identical clipped commands.
        values.update(processed_actions=commands, reward=np.ones((n, 1), np.float32),
            reward_reach=np.ones((n, 1), np.float32), reward_lift=np.zeros((n, 1), np.float32),
            reward_success=np.zeros((n, 1), np.float32), success_hold=np.zeros((n, 1), np.float32),
            success=np.zeros((n, 1), np.float32), terminated=np.zeros((n, 1), np.float32),
            truncated=end, collision=np.zeros((n, 1), np.float32))
    return values


def make_recording(root, *, actor=None, checkpoint=None):
    root = Path(root)
    schedule = base.protocol.schedule800()[:4]
    meta = metadata(str(checkpoint) if checkpoint else "unused",
                    base.artifacts.file_hash(checkpoint) if checkpoint else "checkpoint")
    meta['schedule_sha256'] = base.artifacts.json_hash(schedule)
    base.artifacts.write_json(root / "metadata.json", meta)
    base.artifacts.write_json(root / "schedule.json", schedule)
    lengths = [5, 6, 7, 6]
    recorder = trajectory.TrajectoryRecorder(root, meta, schedule, control_dt=1/60, action_scales=[.05]*4+[1.])
    completed = []
    for step in range(max(lengths)):
        trials = [trial if step < lengths[i] else None for i, trial in enumerate(schedule)]
        recorder.before_step(trials, fields(trials, [step]*4, actor=actor))
        recorder.after_step(fields(trials, [step]*4, after=True, ends=[step+1 == length for length in lengths]))
        for i, trial in enumerate(trials):
            if trial is not None and step+1 == lengths[i]:
                completed.append({**trial, "env_id": i, "success": 0, "terminated": 0, "truncated": 1,
                    "episode_steps": step+1, "max_height": .06, "termination_reason": "timeout",
                    "initial_occlusion": None})
    recorder.finalize(completed)
    recorder.close()
    base.evaluation.write_csv(root / "trials.csv", completed)
    base.artifacts.write_json(root / "summary.json", {**meta, "complete": True})
    return meta, completed


class TrajectoryTests(unittest.TestCase):
    def test_wide_protocol_records_150_frames_and_rejects_longer_episodes(self):
        meta=metadata()
        meta.update(task_id='TacEx-Paper-P-Drawer-Occlusion-Cuboid-v3',
                    reward_protocol='terminal_lift35_wide150_v4')
        meta['success_definition']['max_episode_steps']=150
        self.assertEqual(trajectory.trajectory_horizon(meta),150)
        wrong=deepcopy(meta);wrong['success_definition']['max_episode_steps']=200
        with self.assertRaisesRegex(ValueError,'horizon'):
            trajectory.trajectory_horizon(wrong)
        trial=base.protocol.schedule_for_version()[:1]
        with tempfile.TemporaryDirectory() as tmp:
            recorder=trajectory.TrajectoryRecorder(tmp,meta,trial,control_dt=1/60,action_scales=[.05]*4+[1.])
            for step in range(150):
                recorder.before_step(trial,fields(trial,[step]))
                recorder.after_step(fields(trial,[step],after=True,ends=[step==149]))
            rows=[{**trial[0],'success':0,'terminated':0,'truncated':1,'episode_steps':150,
                   'termination_reason':'timeout'}]
            recorder.finalize(rows);recorder.close()
            path=Path(tmp)/'trajectories/trial_000000.npz'
            replay=trajectory.ReplayActions(path,meta,control_dt=1/60,action_scales=[.05]*4+[1.])
            self.assertEqual(len(replay.actions),150)
            self.assertEqual(replay.at([149,150]).shape,(2,5))
            with np.load(path) as a:
                arrays={k:a[k] for k in a.files}
            arrays['actions']=np.zeros((151,5),np.float32)
            np.savez_compressed(path,**arrays)
            with self.assertRaisesRegex(ValueError,'150'):
                trajectory.ReplayActions(path,meta,control_dt=1/60,action_scales=[.05]*4+[1.])

    def test_async_reset_final_tail_and_sparse_round_ids(self):
        schedule = base.protocol.schedule800()[:3]
        schedule[-1].update(trial_index=800, round_index=1)
        with tempfile.TemporaryDirectory() as tmp:
            recorder = trajectory.TrajectoryRecorder(tmp, metadata(), schedule, control_dt=1/60,
                                                     action_scales=[.05]*4+[1.])
            cases = [([schedule[0], schedule[1]], [0, 0], [True, False]),
                     ([schedule[2], schedule[1]], [0, 1], [False, False]),
                     ([schedule[2], schedule[1]], [1, 2], [True, True])]
            completed = []
            for trials, steps, done in cases:
                recorder.before_step(trials, fields(trials, steps))
                recorder.after_step(fields(trials, steps, after=True, ends=done))
                for trial, step, ended in zip(trials, steps, done):
                    if ended:
                        completed.append({**trial, "success": 0, "terminated": 0, "truncated": 1,
                                          "episode_steps": step+1, "termination_reason": "timeout"})
            # Exhausted lanes don't produce an extra episode.
            recorder.before_step([None, None], fields([None, None], [0, 0]))
            recorder.after_step(fields([None, None], [0, 0], after=True, ends=[False, False]))
            result = recorder.finalize(completed)
            recorder.close()
            self.assertEqual((result['trials'], result['frames']), (3, 6))
            for trial_id, length in ((0, 1), (1, 3), (800, 2)):
                with np.load(Path(tmp) / f"trajectories/trial_{trial_id:06d}.npz", allow_pickle=False) as data:
                    self.assertEqual(len(data['actions']), length)
                    self.assertEqual(data['episode_step'][0, 0], 1)

    def test_incomplete_wrong_initial_position_and_nonfinite_fail(self):
        schedule = base.protocol.schedule800()[:1]
        with tempfile.TemporaryDirectory() as tmp:
            recorder = trajectory.TrajectoryRecorder(tmp, metadata(), schedule, control_dt=1/60, action_scales=[.05]*4+[1.])
            with self.assertRaises(ValueError):
                recorder.finalize([])
            pre = fields(schedule, [0])
            pre['actions'][0, 0] = np.nan
            with self.assertRaises(ValueError):
                recorder.before_step(schedule, pre)
            pre = fields(schedule, [0])
            pre['object_pos_before'][0, 0] += .01
            recorder.before_step(schedule, pre)
            with self.assertRaisesRegex(ValueError, "initial XY"):
                recorder.after_step(fields(schedule, [0], after=True, ends=[True]))
            recorder.close()
            self.assertFalse(json.loads((Path(tmp)/'trajectories/manifest.json').read_text())['complete'])

    def test_real_environment_captures_terminal_frame_before_reset(self):
        env = base.TerminalRewardTests.make_environment(count=1)
        env.cfg.evaluation = True
        env.episode_length_buf.zero_()
        env._can.data.root_pos_w[0, :2] = torch.tensor([.54, -.12])
        robot, obj = env._robot.data, env._can.data
        robot.joint_pos, robot.joint_vel = torch.zeros(1, 9), torch.zeros(1, 9)
        robot.body_link_quat_w = torch.tensor([[[1., 0., 0., 0.]]]).expand(1, 9, 4)
        obj.root_quat_w = torch.tensor([[1., 0., 0., 0.]])
        obj.root_lin_vel_w, obj.root_ang_vel_w = torch.zeros(1, 3), torch.zeros(1, 3)
        env._body_idx = 0
        env._offset_pos, env._offset_rot = torch.zeros(1, 3), torch.tensor([[1., 0., 0., 0.]])
        math_utils = env._trajectory_state.__globals__['math_utils']
        math_utils.combine_frame_transforms = lambda p, q, offset, rot: (p+offset, q)
        env.processed_actions = torch.zeros(1, 5)
        with tempfile.TemporaryDirectory() as tmp:
            recorder = trajectory.TrajectoryRecorder(tmp, metadata(), env._trials, control_dt=1/60, action_scales=[.05]*4+[1.])
            env._trajectory_recorder = recorder
            for step in range(1, 6):
                env.begin_trajectory_step(torch.zeros(1, 5), torch.zeros(1, 5), torch.zeros(1, 18), torch.zeros(1, 18))
                env.common_step_counter = step
                env.episode_length_buf.fill_(step)
                env.reset_terminated, env.reset_time_outs = env._get_dones()
                env.reset_buf = env.reset_terminated | env.reset_time_outs
                env._get_rewards()
            rows = env.pop_completed()
            env.episode.reset([0])
            env._can.data.root_pos_w.zero_()  # Deliberately destroy live terminal state.
            recorder.finalize(rows)
            recorder.close()
            with np.load(Path(tmp)/'trajectories/trial_000000.npz', allow_pickle=False) as data:
                self.assertAlmostEqual(float(data['object_pos_after'][-1, 2]), .0948, places=6)
                self.assertEqual(data['reward_success'][-1, 0], 1000)
                self.assertEqual(data['terminated'][-1, 0], 1)
                self.assertEqual(data['success_hold'][-1, 0], 5)

    def test_capture_does_not_change_scaler_rng_or_actor_mean(self):
        runtime = base.bootstrap.offline_module('runtime')
        from skrl.utils.spaces.torch import flatten_tensorized_space
        obs_space, action_space = base.spaces(base.protocol.observation_dims('P'))
        wrapped = types.SimpleNamespace(observation_space=obs_space, action_space=action_space,
                                        device='cpu', num_envs=2, num_agents=1)
        agent = runtime.build_agent(wrapped, runtime.agent_configuration('P'), training=False, manifest={'test': True})
        states = flatten_tensorized_space(base.sample_obs(dims=base.protocol.observation_dims('P')))
        mean = agent.policy.compute({'states': agent._state_preprocessor(states)})[0].detach().clone()
        rng = torch.random.get_rng_state().clone()
        buffers = deepcopy(agent._state_preprocessor.state_dict())
        raw, normalized = trajectory.actor_proprio_inputs(agent, states, obs_space)
        trajectory.tensor_batch_to_numpy({'raw': raw, 'normalized': normalized})
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        for key, value in buffers.items():
            torch.testing.assert_close(agent._state_preprocessor.state_dict()[key], value)
        torch.testing.assert_close(agent.policy.compute({'states': agent._state_preprocessor(states)})[0], mean)

    def test_analysis_separates_clipping_and_reports_survivors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'run'
            make_recording(root)
            report = analysis.analyze_recording(root, Path(tmp)/'analysis', plots=False)
            self.assertEqual(report['shared_prefix_steps'], 5)
            self.assertEqual(report['identical_requested_action_prefix_steps'], 0)
            self.assertEqual(report['identical_executed_command_prefix_steps'], 5)
            self.assertEqual(report['initial_proprio_max_span'], 0)
            with (Path(tmp)/'analysis/timewise.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r['n_active']) for r in rows], [4, 4, 4, 4, 4, 3, 1])
            self.assertEqual(rows[-1]['requested_action_rms_spread'], '')

    def test_modified_npz_is_not_silently_analyzed(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_recording(tmp)
            p = Path(tmp)/'trajectories/trial_000000.npz'
            p.write_bytes(p.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                analysis.load_recording(tmp)

    def test_sequence_replay_per_episode_clock_padding_and_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta, _ = make_recording(tmp)
            path = Path(tmp)/'trajectories/trial_000000.npz'
            replay = trajectory.ReplayActions(path, meta, control_dt=1/60, action_scales=[.05]*4+[1.])
            out = replay.at([0, 4, 5])
            np.testing.assert_array_equal(out[0], out[1])
            np.testing.assert_array_equal(out[2], np.zeros(5))
            np.testing.assert_array_equal(replay.at([0])[0], out[0])
            last = trajectory.ReplayActions(path, meta, control_dt=1/60, action_scales=[.05]*4+[1.], padding='last')
            np.testing.assert_array_equal(last.at([50])[0], out[1])
            changed = {**meta, 'checkpoint_sha256': 'wrong'}
            with self.assertRaisesRegex(ValueError, 'contract mismatch'):
                trajectory.ReplayActions(path, changed, control_dt=1/60, action_scales=[.05]*4+[1.])

    def test_actual_cpu_actor_finger_sensitivity_and_reproduction(self):
        import gymnasium as gym
        space = gym.spaces.Dict({'proprio_obs': gym.spaces.Box(-np.inf, np.inf, (18,), np.float32)})
        actor = base.models.StateBaselineActor(space, gym.spaces.Box(-1, 1, (5,), np.float32), 'cpu', modality='P')
        with torch.no_grad():
            for value in actor.parameters():
                value.zero_()
            actor.mlp[0].weight[0, 7] = 1
            actor.mlp[2].weight[0, 0] = 1
            actor.mlp[4].weight[0, 0] = 1
            actor.mu.weight[0, 0] = 1
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/'policy.pt'
            torch.save({'policy': actor.state_dict()}, checkpoint)
            meta, _ = make_recording(Path(tmp)/'run', actor=actor, checkpoint=checkpoint)
            _, records = analysis.load_recording(Path(tmp)/'run')
            result = analysis.policy_sensitivity(meta, records)
            self.assertLess(result['cpu_reproduction_max_abs_error'], 1e-6)
            self.assertGreater(result['normalized_executed_command_rms_change'], 0)

    def test_nominal_reset_inspection_is_explicit_and_reproduces_clipping(self):
        obs_space, action_space = base.spaces(base.protocol.observation_dims('P'))
        actor = base.models.StateBaselineActor(obs_space, action_space, 'cpu', modality='P')
        with torch.no_grad():
            for p in actor.parameters():
                p.zero_()
            actor.mu.bias.copy_(torch.tensor([2., -3., 0., .5, 1.2]))
        scaler = base.models.PaperStateScaler(obs_space, device='cpu')
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/'params').mkdir()
            (run/'checkpoints').mkdir()
            cfg = dict(observation_space=base.protocol.observation_dims('P'), action_scale=.05, gripper_action_scale=1.,
                robot={'init_state': {'joint_pos': {**{f'panda_joint{i}': .1 for i in range(1, 8)}, 'panda_finger_joint.*': .02}}})
            base.artifacts.write_json(run/'params/env.json', cfg)
            m = dict(version=3, task_id='TacEx-Paper-P-Drawer-Occlusion-Cuboid-v2',
                reward_protocol='terminal_lift35_v3', spec={'modality': 'P'}, code=base.artifacts.code_identity(),
                files={'params/env.json': base.artifacts.file_hash(run/'params/env.json')})
            base.artifacts.write_json(run/'params/manifest.json', m)
            digest = torch.tensor(list(bytes.fromhex(base.artifacts.json_hash(m))), dtype=torch.uint8)
            checkpoint = run/'checkpoints/agent.pt'
            torch.save({'policy': actor.state_dict(), 'state_preprocessor': scaler.state_dict(),
                        'paper_manifest': {'digest': digest}}, checkpoint)
            result = analysis.inspect_nominal_reset(checkpoint)
            self.assertIn('NOT an observed', result['definition'])
            self.assertEqual(result['normalized_commands'], [1., -1., 0., .5, 1.])
            self.assertEqual(result['saturated_channels'], [True, True, False, False, True])

    def test_optional_occlusion_and_mixed_labels_fail(self):
        rows = [{**r, 'success': 1, 'initial_occlusion': None} for r in base.protocol.schedule800()]
        with tempfile.TemporaryDirectory() as tmp:
            base.evaluation.aggregate(rows, base.protocol.schedule800(), Path(tmp), {})
            self.assertFalse((Path(tmp)/'occlusion_bins.csv').exists())
            self.assertFalse(json.loads((Path(tmp)/'summary.json').read_text())['occlusion_bins_available'])
            rows[0]['initial_occlusion'] = .5
            with self.assertRaisesRegex(ValueError, 'every trial'):
                base.evaluation.aggregate(rows, base.protocol.schedule800(), Path(tmp), {})

    def test_paired_comparison_counts_and_mismatched_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp)/'first', Path(tmp)/'second'
            make_recording(first)
            make_recording(second)
            result = analysis.compare_runs(first, second)
            self.assertEqual(result['both_fail'], 4)
            m = json.loads((second/'metadata.json').read_text())
            m['num_envs'] = 1
            base.artifacts.write_json(second/'metadata.json', m)
            with self.assertRaisesRegex(ValueError, 'num_envs'):
                analysis.compare_runs(first, second)


if __name__ == '__main__':
    unittest.main(verbosity=2)
