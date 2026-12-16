"""Gradient/optimizer parity for memory-for-throughput VisualPosAux execution."""

from copy import deepcopy
import sys
from types import SimpleNamespace
import unittest

import torch
from skrl.utils.spaces.torch import flatten_tensorized_space
import test_paper_visual_pos_aux_offline as visual

runtime=visual.runtime
module=visual.base.bootstrap.offline_module('methods.visual_pos_aux.microbatch_update')
profiles=visual.base.bootstrap.offline_module('methods.visual_pos_aux.memory_profiles')


def agent(microbatch):
    space,action=visual.base.spaces(visual.dims())
    configuration=runtime.agent_configuration('VTP',visual.VARIANTS[0])
    configuration['agent'].update(rollouts=4,mini_batches=1,learning_epochs=2,
                                  update_microbatch_size=microbatch)
    configuration['agent']['experiment'].update(write_interval=0,checkpoint_interval=0)
    env=SimpleNamespace(observation_space=space,action_space=action,device='cpu',num_envs=2,
        num_agents=1,unwrapped=SimpleNamespace(encoders=visual.frozen_encoder()))
    result=runtime.build_agent(env,configuration,training=True,manifest={'test':True})
    result.init(trainer_cfg={'timesteps':4})
    result.set_running_mode('train')
    return result


class VisualMemoryTests(unittest.TestCase):
    def test_profiles_preserve_ppo_hyperparameters_and_original_yaml(self):
        for variant in visual.VARIANTS:
            configuration=runtime.agent_configuration('VTP',variant)
            before=deepcopy(configuration)
            self.assertEqual(configuration['agent']['update_microbatch_size'],128)
            self.assertFalse(configuration['models']['policy']['visual_gradient_checkpointing'])
            profiles.configure_memory_profile(configuration,'checkpointed')
            self.assertEqual(configuration['agent']['update_microbatch_size'],0)
            self.assertTrue(configuration['models']['policy']['visual_gradient_checkpointing'])
            for key in ('rollouts','mini_batches','learning_epochs','learning_rate','visual_learning_rate',
                        'ratio_clip','discount_factor','lambda'):
                self.assertEqual(configuration['agent'][key],before['agent'][key])
            profiles.configure_memory_profile(configuration,'throughput')
            self.assertEqual(configuration,before)
        with self.assertRaises(ValueError):
            profiles.configure_memory_profile(runtime.agent_configuration('VTP'),'throughput')

    def test_uneven_microbatch_losses_and_gradients_match_full_minibatch(self):
        full=agent(0);split=agent(3)
        split.policy.load_state_dict(full.policy.state_dict());split.value.load_state_dict(full.value.state_dict())
        full.set_mode('train');split.set_mode('train')
        raw=flatten_tensorized_space(visual.sample(n=7))
        states=full._state_preprocessor(raw,train=True).detach()
        actions=torch.rand(7,5)
        with torch.no_grad():
            _,log_prob,_=full.policy.act({'states':states,'taken_actions':actions},role='policy')
        # Include ratios on both sides of the PPO clipping interval.
        old_log_prob=log_prob-torch.tensor([[-.4],[-.1],[.1],[.4],[0.],[-.3],[.3]])
        old_values=torch.randn(7,1);returns=torch.randn(7,1);advantages=torch.randn(7,1)
        one=module.microbatch_backward(full,states,actions,old_log_prob,old_values,returns,advantages,7)
        two=module.microbatch_backward(split,states,actions,old_log_prob,old_values,returns,advantages,3)
        for name,value in one[0].items():
            torch.testing.assert_close(value,two[0][name],rtol=2e-5,atol=2e-5)
        for a,b in zip(list(full.policy.parameters())+list(full.value.parameters()),
                       list(split.policy.parameters())+list(split.value.parameters())):
            self.assertEqual(a.grad is None,b.grad is None)
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,rtol=1e-3,atol=2e-5)

    def test_actual_update_matches_original_ppo_step_count_normalization_and_weights(self):
        full=agent(0);split=agent(3)
        split.policy.load_state_dict(full.policy.state_dict());split.value.load_state_dict(full.value.state_dict())
        for step in range(4):
            torch.manual_seed(100+step)
            states=flatten_tensorized_space(visual.sample())
            for learner in (full,split):
                torch.manual_seed(200+step)
                with torch.no_grad():actions,_,_=learner.act(states,step,4)
                learner.record_transition(states,actions,torch.ones(2,1),states,
                    torch.zeros(2,1,dtype=torch.bool),torch.zeros(2,1,dtype=torch.bool),{},step,4)
        counts=[]
        for learner in (full,split):
            calls=[];original_step=learner.optimizer.step
            def track(*args,**kwargs):
                calls.append(1);return original_step(*args,**kwargs)
            learner.optimizer.step=track
            learner.set_mode('train')
            torch.manual_seed(999)
            learner._update(3,4)
            counts.append(len(calls))
        self.assertEqual(counts,[2,2])
        torch.testing.assert_close(full._state_preprocessor.running_mean,split._state_preprocessor.running_mean,rtol=0,atol=0)
        torch.testing.assert_close(full._state_preprocessor.running_variance,split._state_preprocessor.running_variance,rtol=0,atol=0)
        # Different reduction order can perturb near-zero Adam coordinates.
        for name,value in full.policy.state_dict().items():
            torch.testing.assert_close(value,split.policy.state_dict()[name],rtol=2e-3,atol=1e-4)
        for name,value in full.value.state_dict().items():
            torch.testing.assert_close(value,split.value.state_dict()[name],rtol=2e-3,atol=1e-4)


if __name__=='__main__':unittest.main()
