"""Cabinet extraction with horizontal pose tracking and target-filtered grasp checks."""
import math
import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.controllers import DifferentialIKController
from isaaclab.sensors import TiledCamera, ContactSensor, ContactSensorCfg
from isaaclab.utils.math import sample_uniform
import isaaclab.utils.math as math_utils
from tacex import GelSightSensor
from ..paper_grasping.control import PaperControl
from ..paper_grasping.encoders import SelectiveEncoders
from ..paper_grasping.scene import make_fixed_panel_cfg
from .protocol import (TACTILE_KEYS, SHELF_Z, REWARD_PROTOCOLS, Hold, extraction, TrialLanes, schedule)
from .artifacts import json_hash, scene_contract

class CabinetEnv(PaperControl, DirectRLEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        for name in ('left','right','left_down','right_down'):
            sensor = getattr(cfg, 'gsmini_'+name)
            sensor.device = sensor.optical_sim_cfg.device = cfg.sim.device
        super().__init__(cfg, render_mode, **kwargs)
        self._body_idx = self._robot.find_bodies('panda_hand')[0][0]
        self._jacobi_body_idx = self._body_idx-1
        self._finger_joint_ids = self._robot.find_joints(['panda_finger.*'])[0]
        self._offset_pos = torch.tensor([0.,0.,.11841],device=self.device).repeat(self.num_envs,1)
        self._offset_rot = torch.tensor([1.,0.,0.,0.],device=self.device).repeat(self.num_envs,1)
        self._ik_controller = DifferentialIKController(cfg.ik_controller_cfg,self.num_envs,self.device)
        self.encoders = SelectiveEncoders('VTP',cfg.encoder_seed,cfg.encoder_artifact).to(self.device)
        self.hold = Hold(self.num_envs,self.device)
        self.processed_actions = torch.zeros((self.num_envs,5),device=self.device)
        self.reset_x = torch.zeros(self.num_envs,device=self.device)
        self._new_success = torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        self._progress = torch.zeros(self.num_envs,device=self.device)
        self._max_progress = torch.zeros_like(self._progress)
        self._contact_steps = torch.zeros_like(self._progress)
        self._advanced_step = -1
        self._feature_step = -1
        self._features = None
        self._lanes = TrialLanes(schedule(cfg.evaluation_rounds,cfg.evaluation_seed),self.num_envs) if cfg.evaluation else None
        self._trials = [None]*self.num_envs
        self._completed = []
        self.scene_identity = scene_contract(cfg)
        self.scene_hash = json_hash(self.scene_identity)
        self.perception_execution = {'third_person_rendering':True,'tactile_rendering':True,
                                     'reward_protocol':REWARD_PROTOCOLS[cfg.reward_version]}

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations['robot'] = self._robot
        self._can = RigidObject(self.cfg.can)
        self.scene.rigid_objects['can'] = self._can
        self._panel_contacts = []
        for name,(pos,size) in self.cfg.cabinet_panels.items():
            spawn = make_fixed_panel_cfg(size,(.48,.36,.25))
            spawn.activate_contact_sensors = True
            panel = RigidObject(RigidObjectCfg(prim_path=f'/World/envs/env_.*/cabinet_{name}',
                spawn=spawn,init_state=RigidObjectCfg.InitialStateCfg(pos=pos)))
            self.scene.rigid_objects['cabinet_'+name] = panel
        self.scene.clone_environments(copy_from_source=False)
        self.third_person_camera = TiledCamera(self.cfg.third_person_camera)
        self.scene.sensors['third_person_camera'] = self.third_person_camera
        for name in ('left','right','left_down','right_down'):
            sensor = GelSightSensor(getattr(self.cfg,'gsmini_'+name))
            setattr(self,'gsmini_'+name,sensor)
            self.scene.sensors['gsmini_'+name] = sensor
        self.target_contacts = ContactSensor(self.cfg.target_contacts)
        self.scene.sensors['target_contacts'] = self.target_contacts
        # One reporting panel per sensor; only robot contact counts, never target support.
        robot_paths = [f'/World/envs/env_.*/Robot/{body}' for body in
                       ('panda_link0','panda_link1','panda_link2','panda_link3','panda_link4',
                        'panda_link5','panda_link6','panda_link7','panda_hand','panda_leftfinger',
                        'panda_rightfinger','gelpad_left','gelpad_right','gelpad_left_01','gelpad_right_01',
                        'gelsight_mini_case_left','gelsight_mini_case_right',
                        'gelsight_mini_case_left_down','gelsight_mini_case_right_down')]
        for name in self.cfg.cabinet_panels:
            sensor = ContactSensor(ContactSensorCfg(prim_path=f'/World/envs/env_.*/cabinet_{name}',
                update_period=0.,history_length=1,filter_prim_paths_expr=robot_paths))
            self.scene.sensors['contact_'+name] = sensor
            self._panel_contacts.append(sensor)
        for asset in (self.cfg.ground,self.cfg.light):
            asset.spawn.func(asset.prim_path,asset.spawn,translation=asset.init_state.pos,
                             orientation=asset.init_state.rot)

    def _pre_physics_step(self, actions):
        if actions.shape != (self.num_envs,5) or not torch.isfinite(actions).all():
            raise ValueError('Cabinet actions must be finite [N,5]')
        self.actions = actions.clamp(-1,1)
        self.processed_actions = self.actions.clone()
        self.processed_actions[:,:3] *= self.cfg.translation_step
        self.processed_actions[:,3] *= self.cfg.yaw_step
        pos,quat = self._compute_frame_pose()
        # Project actual hand approach (+Z) onto horizontal plane, then command full pose.
        approach = math_utils.quat_apply(quat,quat.new_tensor([0.,0.,1.]).expand(self.num_envs,-1))
        yaw = torch.atan2(approach[:,1],approach[:,0])+self.processed_actions[:,3]
        z = torch.zeros_like(yaw)
        qyaw = torch.stack((torch.cos(yaw/2),z,z,torch.sin(yaw/2)),-1)
        qbase = quat.new_tensor([0.,math.sqrt(.5),0.,math.sqrt(.5)]).expand(self.num_envs,-1)
        goal = math_utils.quat_mul(qyaw,qbase)
        delta = math_utils.axis_angle_from_quat(math_utils.quat_mul(goal,math_utils.quat_inv(quat)))
        command = torch.cat((self.processed_actions[:,:3],delta),-1)
        self._ik_controller.set_command(command,pos,quat)

    def _tcp_world(self):
        return math_utils.combine_frame_transforms(self._robot.data.body_link_pos_w[:,self._body_idx],
            self._robot.data.body_link_quat_w[:,self._body_idx],self._offset_pos,self._offset_rot)[0]

    def _advance(self):
        if self._advanced_step == self.common_step_counter:
            return
        self._advanced_step = self.common_step_counter
        obj = self._can.data
        for value in (obj.root_state_w,self._robot.data.joint_pos,self._robot.data.joint_vel):
            if not torch.isfinite(value).all():
                raise RuntimeError('Non-finite cabinet physics state; training stopped')
        force = self.target_contacts.data.force_matrix_w
        if force is None or force.shape[2] != 2:
            raise RuntimeError('Expected two target-filtered inner GelPad contacts')
        forces = force[:,0].norm(dim=-1)  # [N,1,2,3] -> [N,2], Newton.
        position = obj.root_pos_w-self.scene.env_origins
        self._progress,self._grasped,eligible,lowest = extraction(
            position,obj.root_quat_w,obj.root_lin_vel_w,forces,self.reset_x)
        self._new_success = self.hold.advance(eligible)
        self._max_progress = torch.maximum(self._max_progress,self._progress)
        contact = torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        for sensor in self._panel_contacts:
            matrix = sensor.data.force_matrix_w
            if matrix is None:
                raise RuntimeError('Missing cabinet/robot filtered contact matrix')
            contact |= matrix.norm(dim=-1).flatten(1).max(-1).values > 1.
        self._contact_steps += contact
        self._dropped = lowest < SHELF_Z-.10
        ground = (self._robot.data.body_link_pos_w[:,:,2]-self.scene.env_origins[:,None,2] < 0).any(-1)
        self._failed = self._dropped | ground

    def _get_dones(self):
        self._advance()
        terminated = self.hold.success | self._failed
        return terminated,(self.episode_length_buf >= self.cfg.max_episode_steps) & ~terminated

    def _get_rewards(self):
        self._advance()
        reach = 1-torch.tanh((self._can.data.root_pos_w-self._tcp_world()).norm(dim=-1)/self.cfg.reach_sigma)
        # [N]: object displacement toward the cabinet opening; hand-only retreat earns zero.
        outward = self.cfg.outward_weight*self._progress
        if self.cfg.reward_version == 1:
            outward = outward*self._grasped  # Historical v0 only; success still requires grasp in both versions.
        terms = {'reach':self.cfg.reach_weight*reach,
                 'outward':outward,
                 'success':self.cfg.success_reward_weight*self._new_success.float()}
        done = self.reset_terminated | self.reset_time_outs
        self.extras['log'] = {'reward/'+k:v.mean() for k,v in terms.items()}
        self.extras['paper_episode_counts'] = {'completed':int(done.sum()),'successes':int((done & self.hold.success).sum())}
        for i in (done.nonzero().flatten().tolist() if self.cfg.collect_episodes else []):
            if self._lanes is not None and self._trials[i] is None:
                continue
            row = dict(self._trials[i] or {})
            row.update(success=int(self.hold.success[i]),steps=int(self.episode_length_buf[i]),
                seconds=float(self.episode_length_buf[i]*self.step_dt),
                max_progress=float(self._max_progress[i]),cabinet_contact_steps=int(self._contact_steps[i]),
                termination_reason='success' if self.hold.success[i] else 'drop' if self._dropped[i] else
                                   'failure' if self._failed[i] else 'timeout')
            self._completed.append(row)
        return sum(terms.values())

    def _get_observations(self):
        if self._feature_step != self.common_step_counter:
            def rgb(value):
                if value is None:
                    raise RuntimeError('Missing sensor RGB; enable cameras')
                out = value.float()/255. if value.dtype == torch.uint8 else value.float()
                if not torch.isfinite(out).all():
                    raise RuntimeError('Non-finite sensor RGB')
                return out.clamp(0,1).permute(0,3,1,2).contiguous()
            vision = rgb(self.third_person_camera.data.output.get('rgb'))
            touch = torch.stack([rgb(getattr(self,'gsmini_'+name).data.output.get('tactile_rgb'))
                                 for name in ('left','right','left_down','right_down')],1)
            v,t = self.encoders(vision,touch,'Full')
            self._features = {'third_resnet':v,**{k:t[:,i] for i,k in enumerate(TACTILE_KEYS)}}
            self._feature_step = self.common_step_counter
        robot,obj = self._robot.data,self._can.data
        relative = obj.root_pos_w-self._tcp_world()
        obs = dict(self._features)
        obs.update(proprio_obs=torch.cat((robot.joint_pos,robot.joint_vel),-1),
            critic_can_pos=obj.root_pos_w-self.scene.env_origins,critic_can_quat=obj.root_quat_w,
            critic_can_lin_vel=obj.root_lin_vel_w,critic_can_ang_vel=obj.root_ang_vel_w,
            critic_gripper_pos=robot.body_link_pos_w[:,self._body_idx]-self.scene.env_origins,
            critic_gripper_quat=robot.body_link_quat_w[:,self._body_idx],
            critic_gripper_lin_vel=robot.body_link_lin_vel_w[:,self._body_idx],
            critic_gripper_ang_vel=robot.body_link_ang_vel_w[:,self._body_idx],
            critic_target_pos=relative,critic_target_distance=relative.norm(dim=-1,keepdim=True))
        if not torch.isfinite(torch.cat(list(obs.values()),dim=-1)).all():
            raise RuntimeError('Non-finite cabinet observation; training stopped')
        return {'policy':obs}

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        n = len(env_ids)
        q = self._robot.data.default_joint_pos[env_ids].clone()
        self._robot.write_joint_state_to_sim(q,torch.zeros_like(q),env_ids=env_ids)
        self._robot.set_joint_position_target(q,env_ids=env_ids)
        state = self._can.data.default_root_state[env_ids].clone()
        x0,x1,y0,y1 = self.cfg.train_xy_bounds
        state[:,0] = sample_uniform(x0,x1,(n,),self.device)
        state[:,1] = sample_uniform(y0,y1,(n,),self.device)
        if self._lanes is not None:
            for row,i in enumerate(env_ids.tolist()):
                trial = self._lanes.next(i)
                self._trials[i] = trial
                if trial is not None:
                    state[row,0],state[row,1] = trial['x'],trial['y']
        self.reset_x[env_ids] = state[:,0]
        state[:,3:7] = state.new_tensor([1,0,0,0]); state[:,7:] = 0
        state[:,:3] += self.scene.env_origins[env_ids]
        self._can.write_root_state_to_sim(state,env_ids=env_ids)
        self.hold.reset(env_ids)
        self._max_progress[env_ids] = self._contact_steps[env_ids] = 0
        self.processed_actions[env_ids] = 0
        self._ik_controller.reset(env_ids)
        self._feature_step = -1

    def pop_completed(self):
        result,self._completed = self._completed,[]
        return result
