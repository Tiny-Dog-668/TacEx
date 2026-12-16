"""Offline contracts for dual supervision, spatial splits and frozen-feature PPO."""

from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
import pickle
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from skrl.utils.spaces.torch import flatten_tensorized_space
import test_paper_visual_pos_aux_offline as visual

base = visual.base
data = base.bootstrap.offline_module('visual_pretraining.data')
models = base.bootstrap.offline_module('visual_pretraining.model')
training = base.bootstrap.offline_module('visual_pretraining.training')
artifact = base.bootstrap.offline_module('visual_pretraining.artifact')
runtime = visual.runtime
VARIANTS = ('vtp_visual_pretrained', 'vtp_weighted_concat_visual_pretrained')


def dataset_fixture(root):
    """Synthetic CPU test fixture; its random vision weights are NOT a result."""
    root.mkdir()
    initial = visual.frozen_encoder()
    initial.save(root/'initial_encoders.pt')
    rng = np.random.default_rng(42)
    xy = np.array([[.52+i*.01, -.1+j*.1] for j in range(2) for i in range(6)], dtype=np.float32)
    arrays = dict(rgb32=rng.random((12, 3, 32, 32), dtype=np.float32), xy=xy, initial_xy=xy,
                  occlusion=np.linspace(0, 1, 12, dtype=np.float32)[:, None])
    for name, values in arrays.items():
        np.save(root/f'{name}.npy', values)
    scene = dict(train_xy_bounds=list(base.protocol.TRAIN_BOUNDS), max_episode_steps=150)
    metadata = dict(kind=data.DATASET_KIND, version=1, complete=True, samples=12, num_envs=2,
        object_name='Cuboid', reward_version=4, seed=42, preprocessing=data.PREPROCESSING,
        initialization='ResNet18.IMAGENET1K_V1', label_source='replicator.bounding_box_3d.occlusionRatio',
        scene=scene, scene_hash=base.artifacts.json_hash(scene), splits=data.spatial_splits(xy, 42),
        code=base.artifacts.code_identity(), files={p.name: base.artifacts.file_hash(p) for p in root.iterdir()})
    base.artifacts.write_json(root/'metadata.json', metadata)
    return metadata


def train_args(dataset, output, **kwargs):
    settings = dict(dataset=str(dataset), output=str(output), resume=None, device='cpu', seed=42,
        epochs=2, warmup_epochs=1, patience=10, batch_size=2, visual_lr=2.5e-5, head_lr=1e-3,
        xy_weight=1., occlusion_weight=1., threads=2)
    settings.update(kwargs)
    return Namespace(**settings)


class VisualPretrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.dataset = cls.root/'dataset'
        cls.metadata = dataset_fixture(cls.dataset)
        cls.output = training.train(train_args(cls.dataset, cls.root/'pretrain'))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_spatial_splits_keep_neighbor_samples_and_all_rows_together(self):
        points = np.array([[.5225+i*.01, .001] for i in range(10)])
        points = np.concatenate([points, points+np.array([.00001, .00001])])
        splits = data.spatial_splits(points)
        self.assertEqual(sorted(i for ids in splits.values() for i in ids), list(range(20)))
        for i in range(10):
            self.assertEqual(next(k for k, ids in splits.items() if i in ids),
                             next(k for k, ids in splits.items() if i+10 in ids))
        self.assertTrue(all(splits.values()))

    def test_auxiliary_annotation_batches_destroy_products_and_match_camera_lanes(self):
        module = base.bootstrap.offline_module('visual_pretraining.annotation')
        created, destroyed, detached = [], [], []
        def product(camera, **kwargs):
            created.append(camera)
            return SimpleNamespace(path='/Render/test', destroy=lambda: destroyed.append(camera))
        annotator = SimpleNamespace(attach=lambda _: None, detach=lambda paths: detached.extend(paths),
            get_data=lambda: {'data': [{'occlusionRatio': .5}],
                             'info': {'primPaths': ['/World/envs/env_1/can']}})
        rep = SimpleNamespace(create=SimpleNamespace(render_product=product),
            AnnotatorRegistry=SimpleNamespace(get_annotator=lambda *a, **kw: annotator))
        env = SimpleNamespace(third_person_camera=SimpleNamespace(_view=SimpleNamespace(
            prim_paths=[f'/World/envs/env_{i}/Camera' for i in range(3)])))
        parent = SimpleNamespace(replicator=SimpleNamespace(core=rep))
        with patch.dict('sys.modules', {'omni': parent, 'omni.replicator': parent.replicator,
                                      'omni.replicator.core': rep}):
            reader = module.CameraBatchBBoxReader(env, [1])
        self.assertEqual(created, ['/World/envs/env_1/Camera'])
        self.assertEqual(reader.read({1: (.6, 0.)}), {1: .5})
        reader.close(); reader.close()
        self.assertEqual(destroyed, created)
        self.assertEqual(detached, ['/Render/test'])

    def test_dataset_memmaps_targets_and_rejects_incomplete_or_tampered_inputs(self):
        dataset = data.VisualDataset(self.dataset)
        self.assertIsInstance(dataset.rgb, np.memmap)
        rgb, xy, occ = dataset[0]
        self.assertEqual(tuple(rgb.shape), (3, 32, 32))
        self.assertEqual(tuple(xy.shape), (2,))
        self.assertEqual(tuple(occ.shape), (1,))
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)/'data'; shutil.copytree(self.dataset, copy)
            metadata = deepcopy(self.metadata); metadata['complete'] = False
            base.artifacts.write_json(copy/'metadata.json', metadata)
            with self.assertRaisesRegex(ValueError, 'complete'):
                data.VisualDataset(copy)
            base.artifacts.write_json(copy/'metadata.json', self.metadata)
            with (copy/'occlusion.npy').open('ab') as stream:
                stream.write(b'tampered')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                data.VisualDataset(copy)

    def test_image_transform_matches_frozen_encoder_and_both_losses_train_resnet(self):
        model = models.PositionOcclusionModel(str(self.dataset/'initial_encoders.pt')).train()
        initial = visual.encoders.SelectiveEncoders('VTP', artifact=str(self.dataset/'initial_encoders.pt'))
        rgb, xy, occ = [torch.stack([data.VisualDataset(self.dataset)[i][k] for i in range(2)]) for k in range(3)]
        actual = []
        handle = model.vision.register_forward_hook(lambda _, __, out: actual.append(out))
        _, _, metrics = model.objectives(rgb, xy, occ)
        handle.remove()
        with torch.no_grad():
            expected = initial.vision((F.interpolate(rgb, (224, 224), mode='bilinear', align_corners=False)
                                       - initial.mean)/initial.std)
        torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
        for name in ('xy', 'occlusion'):
            model.zero_grad(set_to_none=True)
            xy_loss, occ_loss, _ = model.objectives(rgb, xy, occ)
            (xy_loss if name == 'xy' else occ_loss).backward()
            self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.vision.parameters()))
        self.assertTrue(all(not m.training for m in model.vision.modules()
                            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)))

    def test_offline_training_selects_finetuned_best_and_exports_only_encoders(self):
        result = json.loads((self.output/'summary.json').read_text())
        self.assertTrue(result['complete'])
        self.assertGreater(result['best_epoch'], 1)
        self.assertEqual(set(result['metrics']), {'train', 'validation', 'test'})
        self.assertEqual(set(result['constant_baselines']), {'train', 'validation', 'test'})
        payload = torch.load(self.output/'encoders.pt', weights_only=True)
        self.assertFalse(any('head' in k for k in payload['state_dict']))
        initial = torch.load(self.dataset/'initial_encoders.pt', weights_only=True)['state_dict']
        self.assertTrue(any(not torch.equal(v, initial[k]) for k, v in payload['state_dict'].items()
                            if k.startswith('vision.') and 'running_' not in k))
        for key, value in initial.items():
            if key.startswith('tactile.') or 'running_' in key or 'num_batches_tracked' in key:
                torch.testing.assert_close(payload['state_dict'][key], value, rtol=0, atol=0)

    def test_resume_restores_supervised_optimizer_and_continues_into_new_run(self):
        output = training.train(train_args(self.dataset, self.root/'resumed', epochs=3,
                                          resume=str(self.output/'last.pt')))
        saved = torch.load(output/'last.pt', weights_only=False)
        self.assertEqual(saved['epoch'], 3)
        self.assertEqual(len(saved['history']), 3)
        self.assertTrue(saved['optimizer']['state'])
        with self.assertRaisesRegex(ValueError, 'retain dataset'):
            training.train(train_args(self.dataset, self.root/'bad_resume', epochs=3,
                head_lr=2e-3, resume=str(self.output/'last.pt')))

    def test_exported_asset_checks_object_scene_hash_and_preserves_provenance(self):
        path = self.output/'encoders.pt'
        metadata = artifact.load_pretrained_metadata(path, 'Cuboid', self.metadata['scene_hash'])
        self.assertEqual(metadata['targets'], ['env_local_xy', 'geometric_bbox_occlusion_ratio'])
        with self.assertRaises(ValueError):
            artifact.load_pretrained_metadata(path, 'Cube')
        with self.assertRaises(ValueError):
            artifact.load_pretrained_metadata(path, 'Cuboid', 'wrong-scene')
        with self.assertRaises(FileNotFoundError):
            artifact.load_pretrained_metadata('', 'Cuboid')
        encoder = visual.encoders.SelectiveEncoders('VTP', artifact=str(path))
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)/'encoders.pt'; encoder.save(copy)
            self.assertEqual(artifact.load_pretrained_metadata(copy, 'Cuboid'), metadata)
        self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))

    def test_six_registered_tasks_preserve_original_actor_weights_and_dimensions(self):
        for variant, old_variant in zip(VARIANTS, ('default', 'vtp_weighted_concat')):
            specs = [s for s in base.protocol.CURRENT_TASKS.values() if s.policy_variant == variant]
            self.assertEqual({s.object_name for s in specs}, {'Cube', 'Cuboid', 'Cylinder'})
            captured = {}
            stubs = {'gymnasium': SimpleNamespace(register=lambda **kw: captured.update({kw['id']: kw})),
                     'isaaclab.utils': SimpleNamespace(configclass=lambda cls: cls),
                     'paper_grasping_offline.scene': SimpleNamespace(PaperGraspCfg=type('Cfg', (), {}))}
            for spec in specs:
                with patch.dict('sys.modules', stubs):
                    visual.methods.get_method(variant).register_task(spec)
                    cfg = pickle.loads(pickle.dumps(captured[spec.task_id]['kwargs']['env_cfg_entry_point']()))
                self.assertEqual(cfg.task_id, spec.task_id)
                self.assertNotIn('action_space', vars(type(cfg)))
            new_config = runtime.agent_configuration('VTP', variant)
            old_config = runtime.agent_configuration('VTP', old_variant)
            self.assertEqual(new_config['agent'], old_config['agent'])
            dims = base.protocol.observation_dims('VTP', 4, variant)
            self.assertEqual(sum(dims.values()), 10549)
            self.assertNotIn('aux_object_xy', dims)
            torch.manual_seed(23)
            old = base.models.make_actor(*base.spaces(), 'cpu', old_config['models']['policy'])
            torch.manual_seed(23)
            new = base.models.make_actor(*base.spaces(dims), 'cpu', new_config['models']['policy'])
            for key, value in old.state_dict().items():
                torch.testing.assert_close(new.state_dict()[key], value, rtol=0, atol=0)
            self.assertEqual(new.mlp[0].in_features, visual.methods.get_method(variant).ACTOR_INPUT_DIM)

    def test_ppo_update_never_modifies_pretrained_resnet_or_imports_heads(self):
        for variant in VARIANTS:
            dims = base.protocol.observation_dims('VTP', 4, variant)
            space, action = base.spaces(dims)
            encoders = visual.encoders.SelectiveEncoders('VTP', artifact=str(self.output/'encoders.pt'))
            before = base.artifacts.state_hash(encoders.state_dict())
            cfg = runtime.agent_configuration('VTP', variant)
            cfg['agent'].update(rollouts=4, mini_batches=1, learning_epochs=1)
            cfg['agent']['experiment'].update(write_interval=0, checkpoint_interval=0)
            wrapped = SimpleNamespace(observation_space=space, action_space=action, device='cpu',
                num_agents=1, num_envs=2, unwrapped=SimpleNamespace(encoders=encoders))
            agent = runtime.build_agent(wrapped, cfg, training=True, manifest={'test': True})
            agent.init(trainer_cfg={'timesteps': 4})
            for step in range(4):
                states = flatten_tensorized_space(base.sample_obs())
                with torch.no_grad():
                    actions, _, _ = agent.act(states, step, 4)
                    agent.record_transition(states, actions, torch.ones(2, 1), states,
                        torch.zeros(2, 1, dtype=torch.bool), torch.zeros(2, 1, dtype=torch.bool), {}, step, 4)
            agent.set_mode('train'); agent._update(3, 4)
            self.assertTrue(agent.optimizer.state)
            self.assertEqual(base.artifacts.state_hash(encoders.state_dict()), before)
            self.assertFalse(any('vision_encoder' in key or 'xy_head' in key for key in agent.policy.state_dict()))

    def test_dashboard_requires_asset_and_auto_passes_matching_export(self):
        from training_dashboard.catalog import Catalog
        catalog = Catalog(base.REPO)
        with tempfile.TemporaryDirectory() as tmp:
            catalog.repo = Path(tmp)
            predictor = Path(tmp)/'predictor.pt'; predictor.touch()
            catalog._predictor = lambda _: str(predictor)
            task = next(s.task_id for s in base.protocol.CURRENT_TASKS.values()
                        if s.policy_variant == VARIANTS[0] and s.object_name == 'Cuboid')
            self.assertFalse(catalog.defaults(task)['artifacts_ready'])
            export = Path(tmp)/'logs/paper_grasping/visual_pretraining/Cuboid/training/2026-12-09_fixture'
            export.mkdir(parents=True)
            shutil.copyfile(self.output/'encoders.pt', export/'encoders.pt')
            shutil.copyfile(self.output/'encoders.json', export/'encoders.json')
            defaults = catalog.defaults(task)
            self.assertTrue(defaults['artifacts_ready'])
            config = catalog.validate(dict(defaults, seed=42, num_envs=2, timesteps=128))
            self.assertEqual(config['encoder_artifact'], str(export/'encoders.pt'))
            self.assertIn(str(export/'encoders.pt'), catalog.command(config))

    def test_manifest_preserves_frozen_source_and_old_tasks_reject_new_checkpoint(self):
        for variant in VARIANTS:
            spec = next(s for s in base.protocol.CURRENT_TASKS.values()
                        if s.policy_variant == variant and s.object_name == 'Cuboid')
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); predictor = root/'predictor.pt'; predictor.touch()
                cfg = visual.SavedConfig(task_id=spec.task_id, policy_variant=variant, modality='VTP',
                    reward_version=4, seed=42, scene=SimpleNamespace(num_envs=2), sim=SimpleNamespace(device='cpu'),
                    encoder_artifact=str(self.output/'encoders.pt'), occlusion_predictor=str(predictor), evaluation=False)
                encoders = visual.encoders.SelectiveEncoders('VTP', artifact=cfg.encoder_artifact)
                env = SimpleNamespace(cfg=cfg, encoders=encoders, scene_hash=self.metadata['scene_hash'],
                                      scene_identity=self.metadata['scene'], perception_execution={})
                run = root/'run'; run.mkdir()
                manifest = runtime.save_run(env, runtime.agent_configuration('VTP', variant), run, ['test'], 4)
                self.assertTrue(manifest['visual_pretraining']['frozen_during_ppo'])
                self.assertFalse(manifest['visual_pretraining']['heads_transferred'])
                artifact.load_pretrained_metadata(run/'params/encoders.pt', 'Cuboid', self.metadata['scene_hash'])
                cp = run/'checkpoints/agent_4.pt'; cp.parent.mkdir()
                digest = torch.tensor(list(bytes.fromhex(base.artifacts.json_hash(manifest))), dtype=torch.uint8)
                torch.save({'paper_manifest': {'digest': digest}}, cp)
                restored, _, loaded = runtime.restored_cfg(spec.task_id, cp, evaluation=True)
                self.assertTrue(restored.evaluation)
                self.assertEqual(loaded, manifest)
                with self.assertRaisesRegex(ValueError, 'task/version'):
                    base.artifacts.load_run(cp, 'TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3')


if __name__ == '__main__':
    unittest.main()
