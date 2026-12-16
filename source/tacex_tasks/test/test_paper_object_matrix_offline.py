"""CPU registration and provenance checks for the three-object Paper matrix."""
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

import test_paper_grasping_offline as base

protocol = base.protocol
methods = base.bootstrap.offline_module('methods')
compatibility = base.bootstrap.offline_module('compatibility')
EXTENDED = ('vtp_weighted_concat', 'vtp_noalpha', 'vtp_nogru', 'privileged_state',
            'grouped_tactile_gate', 'vtp_per_sensor_3frame', 'vtt_qknorm',
            'vtt_qknorm_dim256', 'visuotactile_rl_nogate')


class ObjectMatrixTests(unittest.TestCase):
    def test_every_method_retains_vision_profiles_and_supports_all_objects(self):
        self.assertEqual((len(protocol.CURRENT_TASKS), len(protocol.ALL_TASKS)), (132, 186))
        for variant in methods._METHODS:
            specs=[s for s in protocol.METHOD_TASKS.values() if s.policy_variant==variant]
            self.assertEqual({s.object_name for s in specs}, set(protocol.OBJECTS), variant)
            for spec in specs:
                reference=protocol.TaskSpec('Cuboid',spec.modality,spec.vision,4,variant)
                self.assertEqual(spec.actor_keys,reference.actor_keys)
                self.assertEqual(protocol.episode_steps(spec.reward_version),150)
                self.assertEqual(len(protocol.evaluation_grid(spec.reward_version)),1300)
            if variant in EXTENDED:
                self.assertEqual(len(specs),3)
                self.assertEqual({s.vision for s in specs}, {'Full'} if variant=='privileged_state' else {'Downsample32'})
        self.assertEqual(sum(s.object_name!='Cuboid' and s.policy_variant in EXTENDED
                             for s in protocol.METHOD_TASKS.values()),18)

    def test_actual_registrations_have_unique_pickleable_configs_and_no_physics_override(self):
        captured={}
        def register(**entry):
            self.assertNotIn(entry['id'],captured)
            captured[entry['id']]=entry
        stubs={'gymnasium':types.SimpleNamespace(register=register),
               'isaaclab.utils':types.SimpleNamespace(configclass=lambda cls:cls),
               'paper_grasping_offline.scene':types.SimpleNamespace(PaperGraspCfg=type('Cfg',(),{}))}
        with patch.dict(sys.modules,stubs):
            for spec in protocol.METHOD_TASKS.values():
                methods.get_method(spec.policy_variant).register_task(spec)
            classes=[v['kwargs']['env_cfg_entry_point'] for v in captured.values()]
            self.assertEqual(len(classes),len(set(classes)))
            for spec in protocol.METHOD_TASKS.values():
                if spec.policy_variant not in EXTENDED:continue
                cfg=captured[spec.task_id]['kwargs']['env_cfg_entry_point']
                restored=pickle.loads(pickle.dumps(cfg()))
                self.assertEqual((restored.task_id,restored.object_name,restored.policy_variant),
                                 (spec.task_id,spec.object_name,spec.policy_variant))
                reference=protocol.TaskSpec('Cuboid',spec.modality,spec.vision,4,spec.policy_variant)
                old_cfg=captured[reference.task_id]['kwargs']['env_cfg_entry_point']
                self.assertEqual(cfg.__name__,old_cfg.__name__.replace('Cuboid',spec.object_name))
                fields=lambda cls:{k:v for k,v in vars(cls).items() if not k.startswith('__') and k not in {'task_id','object_name'}}
                self.assertEqual(fields(cfg),fields(old_cfg))
                self.assertFalse({'action_space','scene','reach_weight','lift_weight','success_height'} & vars(cfg).keys())
                agent=captured[spec.task_id]['kwargs']['skrl_cfg_entry_point']
                self.assertEqual(agent,captured[reference.task_id]['kwargs']['skrl_cfg_entry_point'])

    def test_exact_provenance_transition_rejects_unrelated_changes(self):
        current=base.artifacts.code_identity()['files']
        before=compatibility.BEFORE_MULTI_OBJECT_REGISTRATION
        self.assertTrue(compatibility.equivalent_p_optimization(before,current))
        for field in ['source/tacex_tasks/tacex_tasks/paper_grasping/scene.py',
                      'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_weighted_concat/actor.py']:
            tampered=dict(before);tampered[field]='0'*64
            self.assertFalse(compatibility.equivalent_p_optimization(tampered,current))
            future=dict(current);future[field]='0'*64
            self.assertFalse(compatibility.equivalent_p_optimization(before,future))

    def test_checkpoint_task_identity_stays_object_specific(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'params').mkdir();(root/'checkpoints').mkdir()
            checkpoint=root/'checkpoints/agent_200000.pt'
            for variant in EXTENDED:
                method=methods.get_method(variant)
                spec=next(s for s in protocol.METHOD_TASKS.values() if s.policy_variant==variant and s.object_name=='Cuboid')
                manifest=dict(version=4,task_id=spec.task_id,spec=spec.to_dict(),
                              reward_protocol=protocol.REWARD_PROTOCOLS[4],code=base.artifacts.code_identity(),files={})
                base.artifacts.write_json(root/'params/manifest.json',manifest)
                torch.save({'paper_manifest':{'digest':torch.tensor(list(bytes.fromhex(base.artifacts.json_hash(manifest))),dtype=torch.uint8)}},checkpoint)
                self.assertEqual(base.artifacts.load_run(checkpoint,spec.task_id)[1],manifest)
                for obj in ['Cube','Cylinder']:
                    other=protocol.TaskSpec(obj,spec.modality,spec.vision,4,variant)
                    with self.assertRaisesRegex(ValueError,'task/version mismatch'):
                        base.artifacts.load_run(checkpoint,other.task_id)

    def test_dashboard_lists_objects_and_resolves_object_predictors(self):
        from training_dashboard.catalog import Catalog
        catalog=Catalog(base.REPO)
        for method in {entry['method'] for entry in catalog.task_options}:
            self.assertEqual({entry['object'] for entry in catalog.task_options if entry['method']==method},set(protocol.OBJECTS))
        for obj in ['Cube','Cylinder']:
            task=protocol.TaskSpec(obj,'VTP','Downsample32',4,'vtp_weighted_concat').task_id
            defaults=catalog.defaults(task)
            self.assertTrue(defaults['artifacts_ready'])
            metadata=base.artifacts.serializable(__import__('json').loads(Path(defaults['occlusion_predictor']).with_suffix('.json').read_text()))
            self.assertEqual(metadata['object_name'],obj)
            base.artifacts.verify_code(metadata['code'])


if __name__=='__main__':unittest.main()
