"""Small CPU contract/geometry tests. Run directly, without Isaac Sim."""
import importlib
from pathlib import Path
import sys
import types
import unittest
import math
import torch
import numpy as np
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET

REPO=Path(__file__).resolve().parents[3]
ROOT=REPO/'source/tacex_tasks/tacex_tasks'
for name,path in (('_cabinet_offline',ROOT),('_cabinet_offline.paper_grasping',ROOT/'paper_grasping'),
                  ('_cabinet_offline.paper_cabinet_grasping',ROOT/'paper_cabinet_grasping')):
    mod=types.ModuleType(name);mod.__path__=[str(path)];sys.modules[name]=mod
p=importlib.import_module('_cabinet_offline.paper_cabinet_grasping.protocol')

class CabinetTests(unittest.TestCase):
    def args(self,x=.42,z=.80):
        return (torch.tensor([[x,0,z]]),torch.tensor([[1.,0,0,0]]),torch.zeros(1,3),
                torch.tensor([[2.,2.]]),torch.tensor([.60]))
    def test_grid_and_dimensions(self):
        self.assertEqual(len(p.grid()),273)
        self.assertEqual(len(set((x,y) for _,x,y in p.grid())),273)
        self.assertEqual(sum(p.OBS_DIMS.values()),1328)
        self.assertEqual(p.ALL_TASKS[p.TASK_ID].reward_version, 2)
        self.assertEqual(p.ALL_TASKS[p.LEGACY_TASK_ID].reward_version, 1)
        lanes=p.TrialLanes(p.schedule(2),7)
        rows=[]
        for i in range(7):
            while (trial:=lanes.next(i)) is not None: rows.append(trial)
        self.assertEqual(sorted(r['trial_index'] for r in rows),list(range(546)))
    def test_true_extraction(self):
        progress,grasp,eligible,_=p.extraction(*self.args())
        self.assertEqual(progress.item(),1.)
        self.assertTrue(grasp.item() and eligible.item())
    def test_center_out_but_corner_inside(self):
        self.assertFalse(p.extraction(*self.args(x=.44))[2].item())
    def test_rotated_corner(self):
        args=list(self.args(x=.42))
        args[1]=torch.tensor([[math.cos(math.pi/8),0,0,math.sin(math.pi/8)]])
        self.assertFalse(p.extraction(*args)[2].item())
    def test_push_empty_gripper_and_fast_motion(self):
        for forces in ([[0.,0.]],[[2.,0.]],[[0.,2.]]):
            args=list(self.args());args[3]=torch.tensor(forces)
            _,grasp,eligible,_=p.extraction(*args)
            self.assertFalse(grasp.item() or eligible.item())
        args=list(self.args());args[2]=torch.ones(1,3)
        self.assertFalse(p.extraction(*args)[2].item())
    def test_drop_and_support(self):
        self.assertFalse(p.extraction(*self.args(z=.751))[2].item())
        self.assertFalse(p.extraction(*self.args(z=.60))[2].item())
    def test_hold_interruption_reset_and_one_bonus(self):
        hold=p.Hold(2,'cpu')
        for _ in range(14): self.assertFalse(hold.advance(torch.tensor([True,False])).any())
        self.assertEqual(hold.advance(torch.tensor([True,False])).tolist(),[True,False])
        self.assertFalse(hold.advance(torch.tensor([True,False])).any())
        hold.reset(torch.tensor([1]))
        self.assertTrue(hold.success[0])
        hold.reset(torch.tensor([0]))
        for _ in range(14): hold.advance(torch.tensor([True,False]))
        hold.advance(torch.tensor([False,False]))
        self.assertEqual(hold.count[0],0)
    def test_actual_done_success_wins_timeout(self):
        import ast
        from types import SimpleNamespace
        tree=ast.parse((ROOT/'paper_cabinet_grasping/env.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
        node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_get_dones')
        namespace={}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'cabinet_done','exec'),namespace)
        fake=SimpleNamespace(_advance=lambda:None,hold=SimpleNamespace(success=torch.tensor([True,False,False])),
            _failed=torch.tensor([False,False,True]),episode_length_buf=torch.tensor([300,300,100]),
            cfg=SimpleNamespace(max_episode_steps=300))
        terminal,timeout=namespace['_get_dones'](fake)
        self.assertEqual(terminal.tolist(),[True,False,True])
        self.assertEqual(timeout.tolist(),[False,True,False])
    def test_actual_rewards_ungated_progress_and_empty_retreat(self):
        import ast
        from types import SimpleNamespace
        tree=ast.parse((ROOT/'paper_cabinet_grasping/env.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
        node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_get_rewards')
        namespace={'torch':torch}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'cabinet_reward','exec'),namespace)
        fake=SimpleNamespace(_advance=lambda:None,
            _can=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[.4,0,.8]]))),
            _tcp_world=lambda:torch.tensor([[.4,0,.8]]),
            cfg=SimpleNamespace(reach_sigma=.1,reach_weight=2.5,outward_weight=2.5,
                                success_reward_weight=1000.,collect_episodes=False,reward_version=p.VERSION),
            _progress=torch.ones(1),_grasped=torch.tensor([False]),_new_success=torch.tensor([False]),
            reset_terminated=torch.tensor([False]),reset_time_outs=torch.tensor([False]),
            hold=SimpleNamespace(success=torch.tensor([False])),extras={})
        reward=namespace['_get_rewards'](fake)
        # Object moved outward: reward is available without either target contact.
        self.assertEqual(reward.item(),5.)
        self.assertEqual(fake.extras['log']['reward/outward'].item(),2.5)
        self.assertEqual(fake.extras['log']['reward/success'].item(),0.)
        self.assertEqual(set(fake.extras['log']),{'reward/reach','reward/outward','reward/success'})
        # Legacy v0 keeps its gate, and cannot silently use the new reward.
        fake.cfg.reward_version=1
        self.assertEqual(namespace['_get_rewards'](fake).item(),2.5)
        fake.cfg.reward_version=p.VERSION
        # A hand retreat with stationary/inward object has zero outward progress.
        fake._progress[:]=0
        namespace['_get_rewards'](fake)
        self.assertEqual(fake.extras['log']['reward/outward'].item(),0.)
        fake._progress[:]=1
        fake._grasped[:]=True;fake._new_success[:]=True
        self.assertEqual(namespace['_get_rewards'](fake).item(),1005.)
    def test_inward_motion_has_zero_progress_and_ungrasped_exit_is_not_success(self):
        args=list(self.args(x=.62));args[3]=torch.zeros(1,2)
        progress,_,eligible,_=p.extraction(*args)
        self.assertEqual(progress.item(),0.)
        self.assertFalse(eligible.item())
        args[0][0,0]=.42
        progress,_,eligible,_=p.extraction(*args)
        self.assertEqual(progress.item(),1.)
        self.assertFalse(eligible.item())
    def test_old_reward_checkpoint_rejected_for_new_task(self):
        import tempfile,json
        artifacts=importlib.import_module('_cabinet_offline.paper_cabinet_grasping.artifacts')
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            (run/'checkpoints').mkdir();(run/'params').mkdir()
            checkpoint=run/'checkpoints/agent_30000.pt';checkpoint.touch()
            for task in (p.LEGACY_TASK_ID,p.TASK_ID):
                (run/'params/manifest.json').write_text(json.dumps({'version':1,'task_id':task}))
                with self.assertRaisesRegex(ValueError,'task/version mismatch'):
                    artifacts.load_run(checkpoint,p.TASK_ID)
    def test_initial_fk_against_urdf(self):
        root=ET.parse(REPO/'source/tacex_assets/tacex_assets/data/Robots/Franka/GelSight_Mini/Gripper/panda_arm_hand/panda_arm_hand.urdf').getroot()
        transform=np.eye(4)
        for i,name in enumerate([*[f'panda_joint{i}' for i in range(1,9)],'panda_hand_joint']):
            joint=root.find(f"joint[@name='{name}']");origin=joint.find('origin')
            t=np.eye(4);t[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            t[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
            transform=transform@t
            if i<7:
                limit=joint.find('limit')
                self.assertGreater(p.INITIAL_Q[i],float(limit.get('lower'))+.1)
                self.assertLess(p.INITIAL_Q[i],float(limit.get('upper'))-.1)
                t=np.eye(4);t[:3,:3]=Rotation.from_rotvec(np.fromstring(joint.find('axis').get('xyz'),sep=' ')*p.INITIAL_Q[i]).as_matrix()
                transform=transform@t
        tcp=transform[:3,3]+transform[:3,:3]@np.array([0,0,.11841])
        np.testing.assert_allclose(tcp,p.INITIAL_TCP,atol=1e-6)
        np.testing.assert_allclose(transform[:3,2],[1,0,0],atol=1e-6)
        np.testing.assert_allclose(transform[:3,1],[0,-1,0],atol=1e-6)

class PolicyTests(unittest.TestCase):
    def test_cpu_ppo_update_and_checkpoint_identity(self):
        import tempfile
        import gymnasium as gym
        from types import SimpleNamespace
        runtime=importlib.import_module('_cabinet_offline.paper_cabinet_grasping.runtime')
        artifacts=importlib.import_module('_cabinet_offline.paper_cabinet_grasping.artifacts')
        torch.set_num_threads(1)
        space=gym.spaces.Dict({k:gym.spaces.Box(-float('inf'),float('inf'),(n,)) for k,n in p.OBS_DIMS.items()})
        wrapped=SimpleNamespace(observation_space=space,action_space=gym.spaces.Box(-1.,1.,(5,)),
                                num_envs=2,device='cpu')
        config=runtime.agent_configuration('VTP','vtp_concat')
        config['agent'].update(rollouts=4,mini_batches=2,learning_epochs=1)
        config['agent']['experiment'].update(write_interval=0,checkpoint_interval=0)
        manifest={'spec':p.TaskSpec().to_dict()}
        with tempfile.TemporaryDirectory() as directory:
            agent=runtime.build_agent(wrapped,config,training=True,run_dir=Path(directory)/'run',manifest=manifest)
            agent.init(trainer_cfg={'timesteps':4})
            agent.set_running_mode('train')
            states=torch.randn(2,1328)
            for step in range(4):
                agent.pre_interaction(step,4)
                with torch.no_grad():
                    actions,_,_=agent.act(states,timestep=step,timesteps=4)
                self.assertEqual(actions.shape,(2,5))
                agent.record_transition(states,actions,torch.ones(2,1),states,
                    torch.zeros(2,1,dtype=torch.bool),torch.zeros(2,1,dtype=torch.bool),{},step,4)
                agent.post_interaction(step,4)
            checkpoint=Path(directory)/'agent.pt';agent.save(str(checkpoint))
            payload=torch.load(checkpoint,weights_only=False)
            self.assertEqual(bytes(payload['paper_manifest']['digest'].tolist()).hex(),artifacts.json_hash(manifest))
            self.assertEqual(int(payload['paper_manifest']['completed_steps']),4)
            self.assertTrue(all(torch.isfinite(v).all() for v in agent.models['policy'].state_dict().values()))
            agent.load(str(checkpoint))

if __name__=='__main__': unittest.main()
