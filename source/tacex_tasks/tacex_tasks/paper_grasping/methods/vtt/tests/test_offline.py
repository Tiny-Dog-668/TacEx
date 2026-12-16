"""CPU-only checks for spatial VTT fusion, auxiliary learning and provenance."""

import ast
from copy import deepcopy
import csv
import json
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock,patch

import torch

REPO=next(p for p in Path(__file__).resolve().parents if (p/"scripts/paper_grasping/_bootstrap.py").is_file())
sys.path.insert(0,str(REPO/"source/tacex_tasks/test"))
import test_paper_grasping_offline as base

config=base.bootstrap.offline_module("methods.vtt.config")
qknorm_config=base.bootstrap.offline_module("methods.vtt_qknorm.config")
dim256_config=base.bootstrap.offline_module("methods.vtt_qknorm.config_dim256")
state=base.bootstrap.offline_module("methods.vtt.observations")
auxiliary=base.bootstrap.offline_module("methods.vtt.auxiliary")
methods=base.bootstrap.offline_module("methods")
runtime=base.bootstrap.offline_module("runtime")
artifacts=base.artifacts
TASK="TacEx-Paper-VTT-Full-Drawer-Occlusion-Cuboid-v3"
QKNORM_TASK="TacEx-Paper-VTT-QKNorm-Downsample32-Drawer-Occlusion-Cuboid-v3"
DIM256_TASK="TacEx-Paper-VTT-QKNorm-Dim256-Downsample32-Drawer-Occlusion-Cuboid-v3"
DIMS=base.protocol.observation_dims("VTP",4,"vtt")


class OfflineConfig(types.SimpleNamespace):
    def to_dict(self):return vars(self)


class EncoderArtifactStub:
    def save(self,path):torch.save({"test_encoder":torch.tensor([1.])},path)


def sample(n=4):
    obs=base.sample_obs(n=n,dims=DIMS)
    obs[config.CONTACT_KEY][:,0]=torch.arange(n)%2
    obs[config.TIME_KEY][:,0]=torch.arange(n)
    return obs


def sensor_env(n=2):
    env=types.SimpleNamespace(num_envs=n,cfg=types.SimpleNamespace(
        vtt_indentation_threshold_mm=.05,vtt_contact_area_threshold=.01))
    for name in base.protocol.SENSORS:
        setattr(env,f"gsmini_{name}",types.SimpleNamespace(data=types.SimpleNamespace(output={
            "height_map":torch.full((n,10,10),34.,dtype=torch.float64)}),
            cfg=types.SimpleNamespace(sensor_camera_cfg=types.SimpleNamespace(resolution=(10,10)),
                optical_sim_cfg=types.SimpleNamespace(gelpad_height=.0045,gelpad_to_camera_min_distance=.024))))
    return env


class VTTTests(unittest.TestCase):
    def actor(self, variant="vtt"):
        return base.models.make_actor(*base.spaces(DIMS),"cpu",
            runtime.agent_configuration("VTP",variant)["models"]["policy"])

    def test_six_tasks_and_common_ppo_configuration(self):
        specs=[s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant=="vtt"]
        self.assertEqual((len(specs),len(base.protocol.CURRENT_TASKS),len(base.protocol.ALL_TASKS),sum(DIMS.values())),(6,105,159,13618))
        for spec in specs:
            self.assertEqual(set(spec.actor_keys),set(DIMS)-set(base.protocol.CRITIC_DIMS)-set(config.RAW_STATE_KEYS))
            self.assertEqual(base.protocol.training_bounds(spec.reward_version),(.515,.640,-.1192,.1326))
            self.assertEqual(base.protocol.episode_steps(spec.reward_version),150)
        cfg=runtime.agent_configuration("VTP","vtt")
        self.assertEqual(cfg["agent"],runtime.agent_configuration("VTP")["agent"])
        self.assertEqual(cfg["models"]["value"],{"class":"PaperCritic"})
        self.assertEqual(cfg["trainer"]["timesteps"],200000)
        self.assertFalse(methods.requires_occlusion_predictor(types.SimpleNamespace(modality="VTP",policy_variant="vtt")))
        actor=self.actor();self.assertEqual(type(actor).__name__,"VTTActor")
        self.assertEqual(len(actor.backbone.blocks),6)
        wrong=deepcopy(cfg["models"]["policy"]);wrong["class"]="GelFusionActor"
        with self.assertRaises(ValueError):base.models.make_actor(*base.spaces(DIMS),"cpu",wrong)

    def test_qknorm_matches_vtt_contract_and_initial_parameters(self):
        variant = qknorm_config.POLICY_VARIANT
        specs = [s for s in base.protocol.CURRENT_TASKS.values() if s.policy_variant == variant]
        self.assertEqual({s.object_name for s in specs},set(base.protocol.OBJECTS))
        self.assertIn(QKNORM_TASK,[s.task_id for s in specs])
        spec = specs[0]
        self.assertEqual(spec.actor_keys, base.protocol.ALL_TASKS[TASK].actor_keys)
        self.assertEqual(base.protocol.observation_dims("VTP", 4, variant), DIMS)
        self.assertFalse(methods.requires_occlusion_predictor(spec))
        cfg = runtime.agent_configuration("VTP", variant)
        old_cfg = runtime.agent_configuration("VTP", "vtt")
        policy = cfg["models"]["policy"]
        self.assertEqual(policy.pop("qk_scale"), 2.0)
        self.assertEqual(policy.pop("qk_epsilon"), 1e-6)
        policy.update({"class": "VTTActor", "policy_variant": "vtt"})
        self.assertEqual(cfg, old_cfg)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            old = self.actor()
            torch.manual_seed(42)
            new = self.actor(variant)
        self.assertEqual(type(new).__name__, qknorm_config.ACTOR_CLASS_NAME)
        self.assertEqual(artifacts.state_hash(old.state_dict()), artifacts.state_hash(new.state_dict()))

    def test_qknorm_per_head_scores_bound_and_gradient(self):
        attention = self.actor(qknorm_config.POLICY_VARIANT).backbone.blocks[0].attention
        q = torch.ones(1, 8, 55, 48) * 9
        k = torch.ones_like(q) * -15
        k[:, :, 0] = 5
        value = torch.randn_like(q)
        attended, weights = attention._attend(q, k, value, slice(None))
        bound = 1 / (1 + 54 * torch.exp(torch.tensor(-4.0)))
        torch.testing.assert_close(weights[..., 0], bound.expand_as(weights[..., 0]))
        scaled, scaled_weights = attention._attend(q * 37, k * 51, value, slice(None))
        torch.testing.assert_close(scaled_weights, weights)
        torch.testing.assert_close(scaled, attended)
        zero = torch.zeros_like(q)
        _, uniform = attention._attend(zero, zero, value, slice(None))
        torch.testing.assert_close(uniform, torch.full_like(uniform, 1 / 55))
        x = torch.randn(1, 55, 384, requires_grad=True)
        output, returned = attention(x)
        self.assertIsNone(returned)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        grad = attention.qkv.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue(all(chunk.abs().sum() > 0 for chunk in grad.chunk(3)))

    def test_dim256_keeps_raw_sensor_token_width_and_uses_it_through_attention(self):
        old_spec = base.protocol.ALL_TASKS[QKNORM_TASK]
        spec = base.protocol.ALL_TASKS[DIM256_TASK]
        self.assertEqual(spec.actor_keys, old_spec.actor_keys)
        self.assertEqual(base.protocol.observation_dims("VTP", 4, spec.policy_variant), DIMS)
        cfg = runtime.agent_configuration("VTP", spec.policy_variant)
        old_cfg = runtime.agent_configuration("VTP", old_spec.policy_variant)
        self.assertEqual(cfg["models"]["policy"]["class"], dim256_config.ACTOR_CLASS_NAME)
        self.assertEqual(cfg["models"]["policy"]["embed_dim"], 256)
        cfg["models"]["policy"].update({key: old_cfg["models"]["policy"][key]
                                        for key in ("class", "policy_variant", "embed_dim")})
        self.assertEqual(cfg, old_cfg)
        actor = self.actor(spec.policy_variant).eval()
        obs = sample(2)
        vision, touch = actor.perception(obs)
        tokens = actor.backbone.prepare_tokens(vision, touch) - actor.backbone.position
        self.assertEqual(tokens.shape, (2, 55, 256))
        torch.testing.assert_close(tokens[:, 0], actor.backbone.alignment_token[:, 0].expand(2, -1))
        torch.testing.assert_close(tokens[:, 1], actor.backbone.contact_token[:, 0].expand(2, -1))
        torch.testing.assert_close(tokens[:, 2:51], vision)
        torch.testing.assert_close(tokens[:, 51:], touch)
        for block in actor.backbone.blocks:
            self.assertEqual(block.attention.qkv.weight.shape, (768, 256))
            self.assertEqual(block.attention.heads, 8)
            self.assertEqual(block.ffn[0].weight.shape, (1024, 256))
        self.assertEqual(actor.contact_head.in_features, 256)
        self.assertEqual(actor.alignment_head.in_features, 256)
        self.assertEqual(actor.mlp[0].in_features, 306)
        with torch.no_grad():
            mean, _, extra = actor.compute({"states": obs, "return_attention": True})
        self.assertEqual(mean.shape, (2, 5))
        self.assertEqual(extra["vtt_attention_weights"].shape, (2, 8, 55, 55))

    def test_registration_is_serializable_and_records_source_and_pairing(self):
        captured={}
        stubs={"gymnasium":types.SimpleNamespace(register=lambda **kw:captured.update({kw["id"]:kw})),
            "isaaclab.utils":types.SimpleNamespace(configclass=lambda cls:cls),
            "paper_grasping_offline.scene":types.SimpleNamespace(PaperGraspCfg=type("Cfg",(),{}))}
        with patch.dict(sys.modules,stubs):
            for spec in base.protocol.METHOD_TASKS.values():
                if spec.policy_variant=="vtt":config.register_task(spec)
            qknorm_config.register_task(base.protocol.ALL_TASKS[QKNORM_TASK])
            dim256_config.register_task(base.protocol.ALL_TASKS[DIM256_TASK])
            self.assertEqual(len(captured),8)
            for entry in captured.values():
                cls=entry["kwargs"]["env_cfg_entry_point"]
                cfg=pickle.loads(pickle.dumps(cls()))
                self.assertEqual(cfg.vtt_source_commit,config.SOURCE_COMMIT)
                self.assertEqual(cfg.vtt_token_order,config.TOKEN_ORDER)
                self.assertEqual(cfg.vtt_pair_time_modulus,65536)
                self.assertEqual((cfg.vtt_indentation_threshold_mm,cfg.vtt_contact_area_threshold),(.05,.01))
                if cfg.task_id == QKNORM_TASK:
                    self.assertEqual((cfg.vtt_qk_scale, cfg.vtt_qk_epsilon), (2.0, 1e-6))
                    self.assertTrue(entry["kwargs"]["skrl_cfg_entry_point"].endswith("vtt_qknorm.agents:ppo.yaml"))
                if cfg.task_id == DIM256_TASK:
                    self.assertEqual(cfg.vtt_embed_dim, 256)
                    self.assertTrue(entry["kwargs"]["skrl_cfg_entry_point"].endswith("vtt_qknorm.agents:ppo_dim256.yaml"))

    def test_actual_scene_post_init_keeps_all_physics_reward_action_parameters(self):
        class Replaceable(types.SimpleNamespace):
            def replace(self,**values):return type(self)(**{**vars(self),**values})
        class Base:
            def __post_init__(self):pass
        tree=ast.parse((base.PACKAGE/"scene.py").read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="PaperGraspCfg")
        post=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="__post_init__")
        module=ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name="Cfg",bases=[ast.Name(id="Base",ctx=ast.Load())],
            keywords=[],body=[post],decorator_list=[])],type_ignores=[]))
        ns=dict(Base=Base,OBJECTS=base.protocol.OBJECTS,observation_dims=base.protocol.observation_dims,
            training_bounds=base.protocol.training_bounds,episode_steps=base.protocol.episode_steps,
            settled_center_height=base.protocol.settled_center_height,CAN_RANDOM_CENTER_X=.58,CAN_RANDOM_CENTER_Y=0.,
            sim_utils=types.SimpleNamespace(CuboidCfg=Replaceable,CylinderCfg=Replaceable,PreviewSurfaceCfg=Replaceable))
        exec(compile(module,"actual_scene_post_init","exec"),ns)
        for obj in base.protocol.OBJECTS:
            for vision in ("Full","Downsample32"):
                configs=[]
                variants = ("default", "gelfusion", "visuotactile_rl", "vtt")
                if (obj, vision) == ("Cuboid", "Downsample32"):
                    variants += (qknorm_config.POLICY_VARIANT, dim256_config.POLICY_VARIANT)
                for variant in variants:
                    cfg=ns["Cfg"]();cfg.object_name,cfg.modality,cfg.reward_version=obj,"VTP",4
                    cfg.policy_variant,cfg.vision_profile,cfg.evaluation=variant,vision,False
                    cfg.sim,cfg.decimation=Replaceable(dt=1/60),1
                    cfg.can=Replaceable(spawn=Replaceable(rigid_props={"mass":.1},collision_props=Replaceable(rest_offset=.0005)),
                        init_state=Replaceable(pos=(0.,0.,0.)))
                    cfg.box_floor=Replaceable(init_state=Replaceable(pos=(.66,0.,.0144)),spawn=Replaceable(
                        size=(.45,.522,.0288),collision_props=Replaceable(rest_offset=.0005)))
                    cfg.success_lift_delta=.035;cfg.__post_init__()
                    configs.append({k:v for k,v in vars(cfg).items() if k not in ("policy_variant","observation_space")})
                self.assertTrue(all(c==configs[0] for c in configs))

    def test_frozen_spatial_encoder_global_equivalence_row_order_and_exact_restore(self):
        import torchvision.models
        encoders=base.bootstrap.offline_module("encoders");original=torchvision.models.resnet18
        with patch.object(torchvision.models,"resnet18",side_effect=lambda **kw:original(weights=None)):
            encoder=encoders.SelectiveEncoders("VTP");same=encoders.SelectiveEncoders("VTP")
        self.assertEqual(artifacts.state_hash(encoder.state_dict()),artifacts.state_hash(same.state_dict()))
        rgb,touch=torch.rand(1,3,224,224),torch.rand(1,4,3,96,128)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"encoders.pt";encoder.save(path)
            restored=encoders.SelectiveEncoders("VTP",artifact=path)
            for profile in ("Full","Downsample32"):
                spatial,t=encoder.forward_spatial(rgb,touch,profile)
                global_features,old_t=encoder(rgb,touch,profile)
                self.assertEqual(spatial.shape,(1,49,256))
                torch.testing.assert_close(spatial.mean(1),global_features,rtol=1e-5,atol=2e-6)
                torch.testing.assert_close(t,old_t,rtol=0,atol=0)
                for a,b in zip((spatial,t),restored.forward_spatial(rgb,touch,profile)):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
            with torch.no_grad():
                raw_map=encoder.vision[:-3]((rgb-encoder.mean)/encoder.std)
            torch.testing.assert_close(encoder.forward_spatial(rgb,touch,"Full")[0][:,8],
                raw_map[:,:,1,1].reshape(1,256,2).mean(-1))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in encoder.parameters()))
        self.assertFalse(encoder.forward_spatial(rgb,touch,"Full")[0].requires_grad)

    def test_token_order_official_dimensions_attention_and_input_dependence(self):
        actor=self.actor().eval();obs=sample(n=2);vision,touch=actor.perception(obs)
        tokens=actor.backbone.prepare_tokens(vision,touch)-actor.backbone.position
        self.assertEqual(tokens.shape,(2,55,384))
        torch.testing.assert_close(tokens[:,0],actor.backbone.alignment_token[:,0].expand(2,-1))
        torch.testing.assert_close(tokens[:,1],actor.backbone.contact_token[:,0].expand(2,-1))
        torch.testing.assert_close(tokens[:,2:51],actor.backbone.vision_projection(vision))
        torch.testing.assert_close(tokens[:,51:],actor.backbone.tactile_projection(touch))
        with torch.no_grad():
            mean,_,extra=actor.compute({"states":obs,"return_attention":True})
            plain=actor.compute({"states":obs})[0]
            changed=deepcopy(obs);changed[config.VISION_KEY][:,:256]+=10
            other,_,other_extra=actor.compute({"states":changed,"return_attention":True})
        weights=extra["vtt_attention_weights"]
        self.assertEqual(weights.shape,(2,8,55,55));self.assertEqual(mean.shape,(2,5))
        torch.testing.assert_close(weights.sum(-1),torch.ones(2,8,55),rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(mean,plain,rtol=0,atol=0)
        self.assertFalse(torch.allclose(mean,other));self.assertFalse(torch.allclose(weights,other_extra["vtt_attention_weights"]))
        self.assertEqual(actor.compress_tokens[0].out_features,96)
        self.assertEqual(actor.compress[0].in_features,1760)
        self.assertEqual(actor.compress[-1].out_features,288)

    def test_labels_privileged_states_and_time_cannot_change_actions(self):
        actor=self.actor();obs=sample()
        fixed=torch.tensor([1,0,3,2])
        with patch.object(auxiliary.torch,"randperm",return_value=fixed):
            mean,_,out=actor.compute({"states":obs})
            changed=deepcopy(obs)
            for key in base.protocol.CRITIC_DIMS:changed[key]=torch.randn_like(obs[key])*1e6
            changed[config.CONTACT_KEY]=1-obs[config.CONTACT_KEY]
            changed[config.TIME_KEY].fill_(99)
            changed["aux_occlusion_gt"]=torch.rand(4,1)
            actual,_,changed_out=actor.compute({"states":changed})
        torch.testing.assert_close(mean,actual,rtol=0,atol=0)
        self.assertGreater(out["aux_metrics"]["alignment_valid_fraction"].item(),0.)
        self.assertEqual(changed_out["aux_metrics"]["alignment_valid_fraction"].item(),0.)
        actor.eval()
        inference={key:obs[key] for key in base.protocol.ALL_TASKS[TASK].actor_keys}
        with torch.no_grad():
            torch.testing.assert_close(actor.compute({"states":inference})[0],mean,rtol=0,atol=0)
        actor.train()
        with torch.no_grad():self.assertNotIn("aux_loss",actor.compute({"states":inference})[2])

    def test_contact_targets_change_loss_and_missing_or_invalid_targets_fail(self):
        actor=self.actor();obs=sample()
        with torch.no_grad():actor.contact_head.weight.zero_();actor.contact_head.bias.fill_(.7)
        obs[config.CONTACT_KEY].zero_()
        _,_,a=actor.compute({"states":obs});obs[config.CONTACT_KEY].fill_(1.)
        _,_,b=actor.compute({"states":obs})
        self.assertNotEqual(a["aux_metrics"]["contact_loss"].item(),b["aux_metrics"]["contact_loss"].item())
        del obs[config.CONTACT_KEY]
        with self.assertRaises(KeyError):actor.compute({"states":obs})
        obs[config.CONTACT_KEY]=torch.full((4,1),.5)
        with self.assertRaises(ValueError):actor.compute({"states":obs})

    def test_pairing_exclusions_raw_tolerance_empty_batch_and_cross_episode(self):
        obs=sample();perm=torch.tensor([1,0,3,2])
        _,valid=auxiliary.negative_pairs(obs,perm);self.assertTrue(valid.all())
        obs[config.TIME_KEY][:,0]=torch.tensor([1.,1.,2.,3.])
        _,valid=auxiliary.negative_pairs(obs,perm);self.assertEqual(valid.tolist(),[False,False,True,True])
        for key in base.protocol.TACTILE_KEYS:obs[key][3]=obs[key][2]
        self.assertFalse(auxiliary.negative_pairs(obs,perm)[1].any())
        self.assertFalse(auxiliary.negative_pairs(sample(1),torch.tensor([0]))[1].any())
        self.assertFalse(auxiliary.negative_pairs(sample(),torch.arange(4))[1].any())
        raw=sample(n=2)
        for key in base.protocol.TACTILE_KEYS:raw[key][1]=raw[key][0]+1e-7
        self.assertFalse(auxiliary.negative_pairs(raw,torch.tensor([1,0]))[1].any())
        # Pair selection has no episode/lane requirement, like the original replay sampler.
        raw=sample(n=2);raw["unused_episode_id"]=torch.tensor([[1.],[999.]])
        self.assertTrue(auxiliary.negative_pairs(raw,torch.tensor([1,0]))[1].all())
        raw[config.TIME_KEY][0]=float('nan')
        with self.assertRaises(ValueError):auxiliary.negative_pairs(raw)

    def test_auxiliary_gradients_do_not_reach_action_compression_or_critic(self):
        actor=self.actor();obs=sample()
        with patch.object(auxiliary.torch,"randperm",return_value=torch.tensor([1,0,3,2])):
            mean,_,out=actor.compute({"states":obs})
        out["aux_loss"].backward(retain_graph=True)
        for component in (actor.backbone,actor.contact_head,actor.alignment_head):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in component.parameters() if p.grad is not None),0.)
        for component in (actor.compress_tokens,actor.compress,actor.mlp,actor.mu):
            self.assertTrue(all(p.grad is None for p in component.parameters()))
        actor.zero_grad();mean.square().mean().backward()
        for component in (actor.backbone,actor.compress_tokens,actor.compress,actor.mlp,actor.mu):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in component.parameters() if p.grad is not None),0.)
        # The negative path computes no contact head or policy/critic outputs.
        obs=sample(1);actor.zero_grad();_,_,out=actor.compute({"states":obs})
        self.assertEqual(out["aux_metrics"]["alignment_loss"].item(),0.)
        out["aux_loss"].backward()
        self.assertTrue(all(p.grad is None for p in actor.alignment_head.parameters()))

    def test_depth_labels_match_existing_definition_and_reject_bad_measurements(self):
        env=sensor_env();self.assertFalse(state.measured_contact(env).any())
        for sensor in base.protocol.SENSORS:
            getattr(env,f"gsmini_{sensor}").data.output["height_map"][0,0,0]=28.449
            self.assertEqual(state.measured_contact(env)[:,0].tolist(),[1.,0.])
            getattr(env,f"gsmini_{sensor}").data.output["height_map"].fill_(34.)
        other=base.bootstrap.offline_module("methods.visuotactile_rl.observations")
        env.gsmini_left.data.output["height_map"][0,0,0]=28.449
        depth=torch.stack([getattr(env,f"gsmini_{s}").data.output["height_map"] for s in base.protocol.SENSORS],1)
        torch.testing.assert_close(state.measured_contact(env),other.contact_gate(depth,[28.5]*4,[4.5]*4)[0])
        for invalid in (None,torch.zeros(2,1),torch.zeros(2,10,10),torch.full((2,10,10),float('nan'))):
            env.gsmini_left.data.output["height_map"]=invalid
            with self.assertRaises(ValueError):state.measured_contact(env)

    def test_cache_repeat_partial_reset_time_wrap_and_immutable_snapshots(self):
        cache=state.VTTObservations(2,"cpu");v=torch.zeros(2,49,256);t=torch.zeros(2,4,256);c=torch.zeros(2,1)
        first=cache.update(v,t,None,65535,contact=c)
        repeat=cache.update(v+99,t+99,None,65535,contact=c+1)
        for key in first:torch.testing.assert_close(first[key],repeat[key],rtol=0,atol=0)
        cache.reset([0]);partial=cache.update(v+2,t+2,None,65535,contact=c+1)
        self.assertEqual(partial[config.CONTACT_KEY][:,0].tolist(),[1.,0.])
        self.assertEqual(partial[config.VISION_KEY][0,0].item(),2.)
        self.assertEqual(partial[config.VISION_KEY][1,0].item(),0.)
        newer=cache.update(v+3,t+3,None,65536,contact=c)
        self.assertFalse(newer[config.TIME_KEY].any());self.assertFalse(first[config.VISION_KEY].any())
        env=types.SimpleNamespace(cfg=types.SimpleNamespace(policy_variant="vtt"),common_step_counter=65536,
            episode_length_buf=torch.tensor([0,10]),history=cache,physics_dt=1/60,
            sim=types.SimpleNamespace(has_rtx_sensors=lambda:True,render=Mock()),scene=types.SimpleNamespace(update=Mock()))
        env.unwrapped=env;env._get_observations=lambda:{"policy":cache.update(v+5,t+5,None,65536,contact=c)}
        runtime.warmup(env)
        self.assertEqual(cache.values[:,0,0].tolist(),[5.,3.])

    def test_real_environment_dispatches_spatial_once_and_caches_auxiliary(self):
        env=object.__new__(base.environment_class_without_isaac());n=2
        sensors=sensor_env(n);env.device,env.num_envs,env.common_step_counter="cpu",n,0
        env.cfg=types.SimpleNamespace(**vars(sensors.cfg),modality="VTP",reward_version=4,
            policy_variant="vtt",vision_profile="Full",observation_space=DIMS)
        for name in base.protocol.SENSORS:setattr(env,f"gsmini_{name}",getattr(sensors,f"gsmini_{name}"))
        env.history=state.VTTObservations(n,"cpu")
        env.encoders=Mock();env.encoders.forward_spatial.return_value=(torch.ones(n,49,256),torch.ones(n,4,256))
        env._touch=Mock(return_value=(torch.zeros(n,4,3,2,2),torch.zeros(n,4)))
        env.third_person_camera=types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb":torch.zeros(n,2,2,3)}))
        env._rgb=lambda raw,h,w:torch.zeros(n,3,h,w);env._feature_step,env._features=-1,None
        env._previous_tcp=None;env._previous_tcp_valid=torch.zeros(n,dtype=torch.bool)
        env._tcp_world=lambda:torch.zeros(n,3);env._body_idx=0;env.predictor=None
        env._robot=types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=torch.rand(n,9),joint_vel=torch.rand(n,9),
            body_link_pos_w=torch.rand(n,9,3),body_link_quat_w=torch.rand(n,9,4),
            body_link_lin_vel_w=torch.rand(n,9,3),body_link_ang_vel_w=torch.rand(n,9,3)))
        env._can=types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.rand(n,3),root_quat_w=torch.rand(n,4),
            root_lin_vel_w=torch.rand(n,3),root_ang_vel_w=torch.rand(n,3)))
        env.scene=types.SimpleNamespace(env_origins=torch.zeros(n,3))
        first=env._get_observations()["policy"];config.validate_observations(env,first)
        second=env._get_observations()["policy"]
        self.assertEqual(env.encoders.forward_spatial.call_count,1);env.encoders.assert_not_called()
        for key,dim in DIMS.items():
            self.assertEqual(first[key].shape,(n,dim));torch.testing.assert_close(first[key],second[key])

    def test_scaler_preserves_labels_and_auxiliary_uses_raw_touch_tolerance(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space,unflatten_tensorized_space
        space,_=base.spaces(DIMS);scaler=base.models.PaperStateScaler(space,device="cpu")
        raw=sample(2);raw[config.TIME_KEY][:,0]=torch.tensor([0.,65535.])
        for key in base.protocol.TACTILE_KEYS:raw[key][1]=raw[key][0]+1e-7
        normalized=unflatten_tensorized_space(space,scaler(flatten_tensorized_space(raw),train=True))
        for key in config.RAW_STATE_KEYS:torch.testing.assert_close(normalized[key],raw[key],rtol=0,atol=0)
        # Simulate a large state normalization gain; raw distinctness is still authoritative.
        for key in base.protocol.TACTILE_KEYS:normalized[key][1]=normalized[key][0]+1.
        actor=self.actor()
        with patch.object(auxiliary.torch,"randperm",return_value=torch.tensor([1,0])):
            out=actor.compute({"states":normalized,"aux_raw_states":raw})[2]
        self.assertEqual(out["aux_metrics"]["alignment_valid_fraction"].item(),0.)

    def test_actual_ppo_update_auxiliary_metrics_and_exact_checkpoint_restore(self):
        self._check_ppo_update("vtt", TASK)

    def test_qknorm_ppo_update_keeps_auxiliary_losses_and_logs_saturation(self):
        self._check_ppo_update(qknorm_config.POLICY_VARIANT, QKNORM_TASK)

    def test_dim256_ppo_update_and_save_restore(self):
        self._check_ppo_update(dim256_config.POLICY_VARIANT, DIM256_TASK)

    def _check_ppo_update(self, variant, task):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        wrapped=types.SimpleNamespace(observation_space=base.spaces(DIMS)[0],action_space=base.spaces(DIMS)[1],device="cpu",num_envs=2)
        cfg=runtime.agent_configuration("VTP",variant);cfg["agent"].update(rollouts=4,learning_epochs=1,mini_batches=2)
        cfg["agent"]["experiment"].update(write_interval=0,checkpoint_interval=0)
        manifest={"spec":base.protocol.ALL_TASKS[task].to_dict()}
        agent=runtime.build_agent(wrapped,cfg,training=True,manifest=manifest)
        agent.init(trainer_cfg={"timesteps":4});agent.set_running_mode("train")
        agent.track_data=Mock(wraps=agent.track_data)
        # No real event writer needed: verify final diagnostics flush even when
        # the run ends before the configured 1000-step writing interval.
        agent.write_interval=1000;agent.writer=Mock()
        before=agent.policy.backbone.blocks[0].attention.qkv.weight.detach().clone()
        for step in range(4):
            values=sample(2);values[config.TIME_KEY].fill_(step);obs=flatten_tensorized_space(values)
            with torch.no_grad():actions,_,_=agent.act(obs,step,4)
            agent.record_transition(obs,actions,torch.ones(2,1),obs,torch.zeros(2,1,dtype=torch.bool),
                torch.zeros(2,1,dtype=torch.bool),{},step,4)
            agent.post_interaction(step,4)
        self.assertFalse(torch.equal(before,agent.policy.backbone.blocks[0].attention.qkv.weight))
        agent.writer.flush.assert_called_once()
        self.assertFalse(agent.tracking_data)
        self.assertIn("Auxiliary / alignment_valid_fraction",{c.args[0] for c in agent.writer.add_scalar.call_args_list})
        logged={call.args[0]:call.args[1] for call in agent.track_data.call_args_list}
        for name in ("contact_loss","alignment_loss","alignment_valid_fraction"):
            self.assertIn("Auxiliary / "+name,logged)
            self.assertTrue(torch.isfinite(torch.tensor(logged["Auxiliary / "+name])))
        if variant in (qknorm_config.POLICY_VARIANT, dim256_config.POLICY_VARIANT):
            self.assertEqual(logged["Policy / qknorm_saturation_99"], 0.0)
            self.assertLessEqual(logged["Policy / qknorm_max_weight"], 0.504)
            self.assertIn("Policy / qknorm_saturation_99", {c.args[0] for c in agent.writer.add_scalar.call_args_list})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"agent.pt";agent.save(str(path))
            restored=runtime.build_agent(wrapped,cfg,training=False,manifest=manifest)
            restored.init(trainer_cfg={"timesteps":4});restored.load(str(path))
            with torch.no_grad():
                expected=agent.policy.compute({"states":agent._state_preprocessor(obs,train=False)})[0]
                actual=restored.policy.compute({"states":restored._state_preprocessor(obs,train=False)})[0]
            torch.testing.assert_close(expected,actual,rtol=0,atol=0)

    def test_save_resume_without_predictor_and_cross_method_and_source_rejection(self):
        self._check_run_restore("vtt", TASK, QKNORM_TASK)
        self._check_run_restore(qknorm_config.POLICY_VARIANT, QKNORM_TASK, TASK)
        self._check_run_restore(dim256_config.POLICY_VARIANT, DIM256_TASK, QKNORM_TASK)
        files=artifacts.code_identity()["files"];prefix="source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/"
        for suffix in ("actor.py","transformer.py","auxiliary.py","agents/ppo.yaml"):self.assertIn(prefix+suffix,files)
        self.assertFalse(any("/tests/" in p or "__pycache__" in p for p in files))
        compatibility=base.bootstrap.offline_module("compatibility")
        for previous in (compatibility.BEFORE_VTT_QKNORM_DIM256, compatibility.BEFORE_VTT_QKNORM, compatibility.BEFORE_VTT,
                         compatibility.BEFORE_VISUOTACTILE_RL, compatibility.BEFORE_GELFUSION):
            with self.assertWarns(UserWarning):artifacts.verify_code({"files":previous})
        wrong=dict(files);wrong[prefix+"auxiliary.py"]="unknown"
        with self.assertRaises(ValueError):artifacts.verify_code({"files":wrong})

    def _check_run_restore(self, variant, task, other_vtt_task):
        cfg=OfflineConfig(task_id=task,modality="VTP",policy_variant=variant,reward_version=4,object_name="Cuboid",seed=42,
            scene=types.SimpleNamespace(num_envs=2),occlusion_predictor="",encoder_artifact="",robot_joint_pos_noise=.03,
            robot_joint_vel_noise=.1,action_noise_scale=.01,vtt_source_commit=config.SOURCE_COMMIT,vtt_token_order=config.TOKEN_ORDER)
        env=types.SimpleNamespace(cfg=cfg,encoders=EncoderArtifactStub(),scene_hash="scene",scene_identity={},perception_execution={})
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);manifest=runtime.save_run(env,runtime.agent_configuration("VTP",variant),run,["test"],200000)
            self.assertNotIn("params/occlusion_predictor.pt",manifest["files"])
            (run/"checkpoints").mkdir();checkpoint=run/"checkpoints/agent_200000.pt"
            digest=torch.tensor(list(bytes.fromhex(artifacts.json_hash(manifest))),dtype=torch.uint8)
            torch.save({"paper_manifest":{"digest":digest}},checkpoint)
            restored,restored_cfg,_=runtime.restored_cfg(task,checkpoint,evaluation=True,num_envs=2)
            self.assertEqual(restored.occlusion_predictor,"");self.assertEqual(restored.vtt_source_commit,config.SOURCE_COMMIT)
            self.assertEqual(restored.policy_variant, variant)
            self.assertEqual(restored_cfg["models"]["policy"]["policy_variant"], variant)
            for wrong in (other_vtt_task,"TacEx-Paper-GelFusion-Full-Drawer-Occlusion-Cuboid-v3"):
                with self.assertRaises(ValueError):artifacts.load_run(checkpoint,wrong)
            broken=deepcopy(manifest);broken["spec"]["policy_variant"]="default"
            artifacts.write_json(run/"params/manifest.json",broken)
            with self.assertRaisesRegex(ValueError,"method mismatch"):artifacts.load_run(checkpoint,task)

    def test_150_step_terminal_snapshot_and_1300_multiround_tail_buckets(self):
        env=base.TerminalRewardTests.make_environment();env.cfg.reward_version=4;env.cfg.policy_variant="vtt"
        env._trials=base.protocol.schedule_for_version()[:3];env.episode_length_buf.fill_(150);env.episode.hold[0]=4
        env._can.data.root_pos_w[1:,2]=2.0598;env._robot.data.body_link_pos_w[1,0,2]=-.01
        env.reset_terminated,env.reset_time_outs=env._get_dones();env.reset_buf=env.reset_terminated|env.reset_time_outs
        env._get_rewards();rows=env.pop_completed()
        self.assertEqual([r["termination_reason"] for r in rows],["success","collision","timeout"])
        schedule=base.protocol.schedule_for_version(2);lanes=base.protocol.TrialLanes(schedule,128);seen=[];sizes=[]
        while True:
            batch=[r for i in range(128) if (r:=lanes.next(i)) is not None]
            if not batch:break
            seen.extend(batch);sizes.append(len(batch))
        self.assertEqual(len({r["trial_index"] for r in seen}),2600);self.assertEqual(sizes[-1],40)
        completed=[{**r,"success":int(r["grid_index"]%2==0),"initial_occlusion":(r["grid_index"]%11)/10} for r in seen]
        with tempfile.TemporaryDirectory() as tmp:
            base.evaluation.aggregate(completed,schedule,Path(tmp),{"spec":base.protocol.ALL_TASKS[TASK].to_dict()})
            for name,count in (("occlusion_levels.csv",5),("occlusion_10pct_bins.csv",11)):
                with (Path(tmp)/name).open() as stream:groups=list(csv.DictReader(stream))
                self.assertEqual(len(groups),count);self.assertEqual(sum(int(r["trials"]) for r in groups),2600)
            self.assertTrue(json.loads((Path(tmp)/"summary.json").read_text())["complete"])


if __name__=="__main__":unittest.main(verbosity=2)
