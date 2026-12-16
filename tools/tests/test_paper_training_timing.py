"""Deterministic timing contract tests; no Isaac, CUDA or sleep required.

Suggested command: python -m unittest discover -s tools/tests -p test_paper_training_timing.py -v
These tests are supplied separately from the actual profiling run.
"""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_training_timing import TrainingTimer


class Clock:
    def __init__(self):
        self.now = 0.
        self.syncs = 0
    def __call__(self):
        return self.now
    def advance(self, seconds):
        self.now += seconds
    def sync(self):
        self.syncs += 1


class TimingTests(unittest.TestCase):
    def timer(self, mode='sync'):
        clock = Clock()
        return clock, TrainingTimer(mode=mode, clock=clock, synchronize=clock.sync)

    def finish(self, timer, steps=128):
        timer.completed_steps = steps
        return timer.finish(num_envs=2, expected_steps=128, rollout=128)

    def test_nested_stages_exclusive_partition(self):
        clock, timer = self.timer()
        timer.start()
        clock.advance(1)
        with timer.stage('observation', 'environment'):
            clock.advance(2)
            with timer.stage('encoder', 'encoders'):
                clock.advance(3)
            clock.advance(2)
        with timer.stage('ppo/update', 'ppo_update'):
            clock.advance(2)
        result = self.finish(timer)
        self.assertTrue(result['complete'])
        self.assertEqual(result['wall_seconds'], 10.)
        self.assertEqual(result['groups']['environment']['seconds'], 4.)
        self.assertEqual(result['groups']['encoders']['seconds'], 3.)
        self.assertEqual(result['groups']['other']['seconds'], 1.)
        self.assertEqual(sum(g['percent'] for g in result['groups'].values()), 100.)
        self.assertEqual(result['stages']['observation']['inclusive_seconds'], 7.)
        self.assertEqual(result['transitions_per_second'], 25.6)

    def test_reentrant_same_group_is_not_double_counted(self):
        clock, timer = self.timer()
        timer.start()
        with timer.stage('reset', 'tactile'):
            clock.advance(1)
            with timer.stage('optical_reset', 'tactile'):
                clock.advance(3)
            clock.advance(1)
        result = self.finish(timer)
        self.assertEqual(result['groups']['tactile']['seconds'], 5.)
        self.assertFalse(result['complete'])  # Missing PPO update cannot pass.

    def test_warmup_is_excluded_and_window_counts_completed_steps(self):
        clock, timer = self.timer()
        agent = SimpleNamespace(pre_interaction=lambda **kwargs: None,
                                post_interaction=lambda **kwargs: clock.advance(1))
        timer.bind_window(agent, start_step=100, warmup_steps=2)
        for step in range(100, 104):
            agent.pre_interaction(timestep=step, timesteps=104)
            clock.advance(2)
            agent.post_interaction(timestep=step, timesteps=104)
        result = timer.finish(num_envs=3, expected_steps=2, rollout=1)
        self.assertEqual(result['measured_vector_steps'], 2)
        self.assertEqual(result['wall_seconds'], 6.)
        timer.close()
        self.assertFalse(timer.originals)

    def test_wall_mode_no_stage_sync_or_method_replacement(self):
        clock, timer = self.timer('wall')
        owner = SimpleNamespace(call=lambda: clock.advance(2))
        original = owner.call
        timer.attach(owner, 'call', 'fake', 'environment')
        self.assertIs(owner.call, original)
        timer.start()
        with timer.stage('fake', 'environment'):
            owner.call()
        result = self.finish(timer)
        self.assertTrue(result['complete'])
        self.assertEqual(result['groups'], {})
        self.assertEqual(clock.syncs, 2)  # Measurement endpoints only.
        self.assertEqual(result['stages'], {})

    def test_exception_propagates_and_inherited_method_is_restored(self):
        clock, timer = self.timer()
        class Owner:
            def call(self, arg):
                clock.advance(arg)
                raise ValueError('expected')
        owner = Owner()
        timer.attach(owner, 'call', 'failure', 'environment')
        timer.start()
        with self.assertRaisesRegex(ValueError, 'expected'):
            owner.call(2)
        self.assertEqual(timer.stack, [])
        self.assertEqual(timer.stages['failure']['exclusive_seconds'], 2.)
        timer.close()
        self.assertNotIn('call', owner.__dict__)
        self.assertEqual(owner.call.__func__, Owner.call)

    def test_own_method_restored_and_duplicate_hook_ignored(self):
        _, timer = self.timer()
        owner = SimpleNamespace(call=lambda x: x+1)
        original = owner.call
        timer.attach(owner, 'call', 'one', 'environment')
        timer.attach(owner, 'call', 'duplicate', 'environment')
        self.assertEqual(owner.call(2), 3)
        self.assertEqual(timer.hooks, ['one'])
        timer.close()
        self.assertIs(owner.call, original)

    def test_incomplete_and_missing_hook_are_explicit(self):
        clock, timer = self.timer()
        with self.assertRaises(AttributeError):
            timer.attach(SimpleNamespace(), 'missing', 'required', 'physics')
        result = timer.finish(num_envs=2, expected_steps=128, rollout=128)
        self.assertFalse(result['complete'])
        self.assertEqual(result['measured_vector_steps'], 0)
        self.assertIsNone(result['transitions_per_second'])


if __name__ == '__main__':
    unittest.main()
