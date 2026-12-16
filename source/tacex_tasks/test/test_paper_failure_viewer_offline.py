"""Offline checks of cohort selection and decision/action/terminal alignment."""

import ast
import csv
import hashlib
import importlib.util
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

REPO=Path(__file__).resolve().parents[3]
SCRIPTS=REPO/'scripts/diagnostics'
sys.path.insert(0,str(SCRIPTS))
spec=importlib.util.spec_from_file_location('failure_viewer',SCRIPTS/'view_paper_failure_cases.py')
viewer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)
import paper_replay_catalog as catalog_module


class FailurePlaylistChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.analysis=self.root/'analysis.json'
        self.sources=[]
        for i,successes in enumerate(([0,0,1],[0,1,1],[0,0,1]),1):
            run=self.root/f'run{i}'
            run.mkdir()
            summary=dict(complete=True,task_id='test',action_source='policy',trials=3,successes=sum(successes))
            (run/'summary.json').write_text(json.dumps(summary))
            (run/'schedule.json').write_text('[]')
            with (run/'trials.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['grid_index','round_index','success','x','y','episode_steps'])
                writer.writeheader()
                for k,success in enumerate(successes):
                    writer.writerow(dict(grid_index=k,round_index=0,success=success,x=.5+k*.01,y=.1,episode_steps=2))
            if i<3:
                (run/'trajectories').mkdir()
                (run/'trajectories/manifest.json').write_text(json.dumps(dict(complete=True)))
            source=dict(id=f'E{i}',run=run.name,checkpoint_sha256='checkpoint',scene_hash='scene')
            for name in ['summary.json','schedule.json','trials.csv']:
                source[name+'_sha256']=hashlib.sha256((run/name).read_bytes()).hexdigest()
            self.sources.append(source)
        self.document=dict(task_id='test',n_evaluations=3,sources=self.sources,all_fail_ids=[0])
        self.save()

    def save(self):
        self.analysis.write_text(json.dumps(self.document))

    def test_selects_all_sources_intersection_and_only_recorded_runs(self):
        result=viewer.build_playlist(self.analysis,repo=self.root)
        self.assertEqual([(v['evaluation'],v['grid_index']) for v in result],[('E1',0),('E2',0)])
        self.assertTrue(all(v['source_count']==3 for v in result))

    def test_subset_cannot_include_a_position_that_sometimes_succeeded(self):
        with self.assertRaisesRegex(ValueError,'failed in every'):
            viewer.build_playlist(self.analysis,[1],repo=self.root)
        with self.assertRaisesRegex(ValueError,'unique'):
            viewer.build_playlist(self.analysis,[0,0],repo=self.root)

    def test_rejects_source_without_recording_and_allows_one_recorded_run(self):
        with self.assertRaisesRegex(ValueError,'no complete trajectory'):
            viewer.build_playlist(self.analysis,evaluation_ids=['E3'],repo=self.root)
        result=viewer.build_playlist(self.analysis,evaluation_ids=['E2'],repo=self.root)
        self.assertEqual([v['evaluation'] for v in result],['E2'])

    def test_source_csv_hash_and_declared_failure_set_are_verified(self):
        self.document['all_fail_ids']=[0,1]
        self.save()
        with self.assertRaisesRegex(ValueError,'Declared'):
            viewer.build_playlist(self.analysis,repo=self.root)
        self.document['all_fail_ids']=[0]
        self.save()
        with (self.root/'run1/trials.csv').open('a') as f:f.write('\n')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            viewer.build_playlist(self.analysis,repo=self.root)

    def test_incomplete_evaluation_is_rejected_even_with_valid_hash(self):
        path=self.root/'run1/summary.json'
        d=json.loads(path.read_text());d['complete']=False
        path.write_text(json.dumps(d))
        self.sources[0]['summary.json_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        self.save()
        with self.assertRaisesRegex(ValueError,'complete'):
            viewer.build_playlist(self.analysis,repo=self.root)

    def test_additional_success_does_not_change_the_base_failure_intersection(self):
        run=self.root/'reference'
        shutil.copytree(self.root/'run2',run)
        summary=json.loads((run/'summary.json').read_text())
        summary.update(task_id='reference',scene_hash='scene',checkpoint_sha256='reference-checkpoint',successes=3)
        (run/'summary.json').write_text(json.dumps(summary))
        with (run/'trials.csv').open() as stream:rows=list(csv.DictReader(stream))
        rows[0]['success']='1'
        with (run/'trials.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        source=dict(label='Reference',run='reference',task_id='reference',grid_index=0,round_index=0,
                    scene_hash='scene',checkpoint_sha256='reference-checkpoint')
        for name in ('summary.json','trials.csv','schedule.json'):
            source[name+'_sha256']=hashlib.sha256((run/name).read_bytes()).hexdigest()
        extra=self.root/'extras.json'
        extra.write_text(json.dumps(dict(target_task_id='test',target_checkpoint_sha256='checkpoint',recordings=[source])))
        with patch.object(viewer,'EXTRA_RECORDINGS',extra):
            selected=viewer.build_playlist(self.analysis,repo=self.root)
            self.assertEqual(len(selected),3)
            self.assertEqual(selected[-1]['expected_success'],1)
            self.assertTrue(selected[-1]['additional_recording'])
            self.assertEqual(json.loads(self.analysis.read_text())['all_fail_ids'],[0])
            # Explicit original source selection keeps its existing meaning.
            original_only=viewer.build_playlist(self.analysis,evaluation_ids=['E1'],repo=self.root)
            self.assertEqual(len(original_only),1)

    def test_additional_recording_does_not_bypass_scene_or_reward_checks(self):
        meta=dict(task_id='base',scene_hash='scene',joint_names=['a'],action_scales=[1]*5,reward_protocol='reward')
        first=dict(dt=.1,metadata=meta)
        reference=dict(dt=.1,metadata=dict(meta,task_id='reference'),item={'additional_recording':True})
        viewer.check_compatible([first,reference])
        for field in ('scene_hash','reward_protocol'):
            changed=dict(reference,metadata=dict(reference['metadata'],**{field:'different'}))
            with self.assertRaisesRegex(ValueError,'cannot share'):
                viewer.check_compatible([first,changed])
        unlisted=dict(reference,item={})
        with self.assertRaisesRegex(ValueError,'cannot share'):
            viewer.check_compatible([first,unlisted])


class RecordingBrowserChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a = self.make_run('A', 'default', [0, 1], 'aaa')
        self.b = self.make_run('B', 'vtp_weighted_concat', [1, 0], 'bbb')

    def make_run(self, task, variant, outcomes, checkpoint):
        run = self.root / task / 'batch_seed42_r1'
        directory = run / 'trajectories'
        directory.mkdir(parents=True)
        schedule = [dict(trial_index=i, grid_index=i+100, round_index=0,
                         reset_seed=42+i, x=.6+i*.005, y=.1) for i in range(len(outcomes))]
        (run/'schedule.json').write_text(json.dumps(schedule))
        rows, entries = [], []
        for i, success in enumerate(outcomes):
            row = dict(schedule[i], success=success, terminated=success, truncated=1-success,
                       episode_steps=2, termination_reason='success' if success else 'timeout')
            rows.append(row)
            entry = {k:v for k,v in row.items() if k not in ('reset_seed','episode_steps')}
            entry.update(steps=2, file=f'trial_{i:06d}.npz', sha256='npz-hash')
            entries.append(entry)
        for path, content in ((run/'trials.csv',rows),(directory/'index.csv',entries)):
            with path.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(content[0]))
                writer.writeheader();writer.writerows(content)
        (directory/'schema.json').write_text('{}')
        summary=dict(task_id=task, spec=dict(policy_variant=variant,modality='VTP'),
            training_seed=42, action_source='policy', complete=True,
            checkpoint_sha256=checkpoint,scene_hash='scene',joint_names=['joint'],action_scales=[1]*5,
            control_dt_s=.1,reward_protocol='reward',success_definition={'hold_steps':5},
            trials=len(outcomes),successes=sum(outcomes),success_rate=sum(outcomes)/len(outcomes),
            schedule_sha256=hashlib.sha256(json.dumps(schedule,sort_keys=True,allow_nan=False).encode()).hexdigest())
        manifest=dict(version=1,complete=True,expected_trials=len(outcomes),completed_trials=len(outcomes),
            frames=2*len(outcomes),metadata=dict(summary),
            index_sha256=catalog_module.file_hash(directory/'index.csv'),
            schema_sha256=catalog_module.file_hash(directory/'schema.json'))
        (directory/'manifest.json').write_text(json.dumps(manifest))
        summary['trajectories']={'manifest_sha256':catalog_module.file_hash(directory/'manifest.json')}
        (run/'summary.json').write_text(json.dumps(summary))
        return run

    def items(self):
        return catalog_module.build_catalog(self.root, runs=[self.a,self.b],
            policies=['VTP','VTP-WeightedConcat'])[0]

    def test_browser_includes_success_and_failure_at_arbitrary_positions(self):
        items=self.items()
        self.assertEqual(len(items),4)
        self.assertEqual({v['expected_success'] for v in items},{0,1})
        self.assertEqual({v['grid_index'] for v in items},{100,101})
        self.assertTrue(all(v['browser_recording'] for v in items))
        selected,_=catalog_module.build_catalog(self.root,grid_indices=[101],policies=['VTP'])
        self.assertEqual([(v['grid_index'],v['expected_success']) for v in selected],[(101,1)])

    def test_selection_keeps_same_grid_across_policies_and_validates_missing_grid(self):
        catalog=catalog_module.RecordingCatalog(self.items())
        old=catalog.select(0,grid=101)
        new=catalog.select(old,policy=catalog.policies[1])
        self.assertEqual(catalog.items[new]['grid_index'],101)
        self.assertEqual(catalog.items[new]['method'],'VTP-WeightedConcat')
        self.assertEqual(catalog.items[catalog.adjacent_position(new,1)]['grid_index'],100)
        self.assertEqual(catalog.items[catalog.adjacent_position(new,-1)]['grid_index'],100)
        with self.assertRaisesRegex(ValueError,'unavailable'):
            catalog.select(new,grid=999)
        with self.assertRaisesRegex(ValueError,'does not belong'):
            catalog.select(new,run=self.a)

    def test_missing_filters_do_not_silently_choose_another_recording(self):
        for kwargs in (dict(grid_indices=[999]),dict(training_seeds=[43]),dict(policies=['missing'])):
            with self.assertRaises(ValueError):
                catalog_module.build_catalog(self.root,**kwargs)
        with self.assertRaisesRegex(ValueError,'unique'):
            catalog_module.build_catalog(self.root,grid_indices=[100,100])

    def test_corrupt_index_is_rejected_before_reading_any_npz(self):
        with (self.a/'trajectories/index.csv').open('a') as stream:stream.write('\n')
        with self.assertRaisesRegex(ValueError,'index hash mismatch'):
            catalog_module.build_catalog(self.root,runs=[self.a])

    def test_cross_policy_scene_and_reward_checks_remain_required(self):
        items=self.items()
        def trace(item):
            meta={**item['scene_signature'],'task_id':item['task_id']}
            return dict(dt=.1,metadata=meta,item=item)
        one,two=trace(items[0]),trace(items[-1])
        viewer.check_compatible([one,two])
        bad=dict(items[-1],scene_signature=dict(items[-1]['scene_signature'],reward_protocol='other'))
        with self.assertRaisesRegex(ValueError,'cannot share'):
            viewer.check_compatible([one,trace(bad)])

    def test_lazy_cache_loads_only_selected_npzs_and_bounds_memory(self):
        catalog=catalog_module.RecordingCatalog(self.items())
        loaded=[]
        def loader(item):
            loaded.append((item['method'],item['grid_index']))
            return dict(dt=.1,metadata={'task_id':item['task_id']},item=item)
        lazy=catalog_module.LazyRecordings(catalog,loader,lambda _:None,capacity=2)
        self.assertEqual(loaded,[])
        self.assertEqual(len(lazy),4)
        lazy[0];lazy[1];lazy[0]
        self.assertEqual(len(loaded),2)
        lazy[2]
        self.assertEqual(list(lazy.cache),[0,2])
        lazy[1]
        self.assertEqual(len(loaded),4)
        self.assertEqual(len(lazy.cache),2)

    def test_list_mode_never_loads_npz_or_imports_isaac(self):
        with patch.object(sys,'argv',['viewer','--runs',str(self.a),str(self.b),'--list']), \
                patch.object(viewer,'load_recording',side_effect=AssertionError('NPZ loaded')), \
                redirect_stdout(io.StringIO()) as output:
            viewer.main()
        self.assertIn('2 policies/checkpoints',output.getvalue())


class DecisionAlignmentChecks(unittest.TestCase):
    def setUp(self):
        arrays={}
        for key,dim in dict(joint_pos=9,joint_vel=9,object_pos=3,object_quat=4,
                            object_lin_vel=3,object_ang_vel=3,tcp_pos=3).items():
            arrays[key+'_before']=np.full((2,dim),10.)
            arrays[key+'_after']=np.full((2,dim),20.)
        # Deliberately distinguish before[1] from after[0]: the viewer must use
        # the recorded decision state, not infer it from the preceding outcome.
        arrays['object_pos_before'][1]=[11,12,13]
        arrays['object_pos_after'][-1]=[21,22,23]
        arrays['policy_mean_actions']=np.array([[4,5,6,7,8],[9,10,11,12,13]],float)
        arrays['processed_actions']=arrays['policy_mean_actions']*.01
        self.trace=dict(arrays=arrays,steps=2,dt=.1)

    def test_decision_uses_its_before_state_and_distinguishes_raw_executed(self):
        row=viewer.sample_recording(self.trace,1)
        np.testing.assert_array_equal(row['state']['object_pos'],[11,12,13])
        np.testing.assert_array_equal(row['mean'],[9,10,11,12,13])
        np.testing.assert_array_equal(row['command'],self.trace['arrays']['processed_actions'][1])
        self.assertEqual(row['time_s'],.1)
        self.assertEqual(row['phase'],'before')

    def test_after_state_keeps_the_same_decision_action(self):
        before=viewer.sample_recording(self.trace,1)
        after=viewer.sample_recording(self.trace,1,after=True)
        np.testing.assert_array_equal(after['state']['object_pos'],[21,22,23])
        np.testing.assert_array_equal(after['command'],before['command'])
        self.assertEqual(after['time_s'],.2)
        self.assertEqual(after['phase'],'after')

    def test_terminal_is_pre_reset_last_outcome_with_no_new_action(self):
        final=viewer.sample_recording(self.trace,2)
        np.testing.assert_array_equal(final['state']['object_pos'],[21,22,23])
        self.assertIsNone(final['decision'])
        self.assertIsNone(final['command'])
        self.assertEqual(final['phase'],'terminal')
        with self.assertRaises(ValueError):viewer.sample_recording(self.trace,3)

    def test_incompatible_joint_mapping_is_rejected(self):
        first=dict(dt=.1,metadata=dict(task_id='test',scene_hash='scene',joint_names=['a'],action_scales=[1]*5))
        second=dict(dt=.1,metadata=dict(first['metadata'],joint_names=['b']))
        with self.assertRaisesRegex(ValueError,'cannot share'):
            viewer.check_compatible([first,second])

    def test_runtime_cannot_advance_physics_or_run_policy(self):
        tree=ast.parse((SCRIPTS/'view_paper_failure_cases.py').read_text())
        called=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertNotIn('step',called)
        self.assertNotIn('act',called)
        self.assertIn('forward',called)
        self.assertIn('render',called)

    def test_camera_uses_saved_intrinsics_offset_and_a_separate_viewport(self):
        from unittest.mock import Mock
        spawn=SimpleNamespace(vertical_aperture=None,horizontal_aperture=40.,lock_camera=False,func=Mock())
        camera=SimpleNamespace(prim_path='/World/envs/env_.*/third_person_camera',
            spawn=spawn,width=224,height=224,
            offset=SimpleNamespace(pos=(-.2,-.35,1.2),rot=(1.,0.,0.,0.),convention='opengl'))
        window=SimpleNamespace(viewport_api=SimpleNamespace())
        create=Mock(return_value=window)
        convert=Mock(side_effect=lambda q,**kw:q)
        # Mock only Kit bindings; no simulator is imported or started.
        modules={'pxr':SimpleNamespace(Sdf=SimpleNamespace(Path=lambda x:x)),
            'isaaclab.utils.math':SimpleNamespace(convert_camera_frame_orientation_convention=convert),
            'omni.kit.viewport.utility':SimpleNamespace(create_viewport_window=create)}
        scene=SimpleNamespace(env_regex_ns='/World/envs/env_.*',env_prim_paths=['/World/envs/env_0'])
        with patch.dict(sys.modules,modules):
            result=viewer.spawn_third_person_view(SimpleNamespace(third_person_camera=camera),scene)
        self.assertIs(result,window)
        self.assertEqual(window.viewport_api.resolution,(224,224))
        self.assertFalse(window.viewport_api.fill_frame)
        self.assertEqual(create.call_args.kwargs['camera_path'],'/World/envs/env_0/third_person_camera')
        self.assertEqual(convert.call_args.kwargs,dict(origin='opengl',target='opengl'))
        # Deep-copying the camera config must not modify original checkpoint settings.
        self.assertIsNone(spawn.vertical_aperture)
        self.assertFalse(spawn.lock_camera)

    def test_initialization_error_unsubscribes_stop_callback_before_app_close(self):
        order=[]
        context=SimpleNamespace(clear_all_callbacks=lambda:order.append('clear'))

        def close():
            # Isaac Lab2.1.1's active STOP callback would wait indefinitely.
            self.assertIn('unsubscribe',order)
            order.append('close')

        app=SimpleNamespace(close=close)
        launcher=SimpleNamespace(add_app_launcher_args=lambda p:None)

        class Launcher:
            add_app_launcher_args=staticmethod(launcher.add_app_launcher_args)

            def __init__(self,args):self.app=app

        simulation=SimpleNamespace(instance=lambda:context,
                                   clear_instance=lambda:order.append('unsubscribe'))
        modules={'isaaclab.app':SimpleNamespace(AppLauncher=Launcher),
                 'isaaclab.sim':SimpleNamespace(SimulationContext=simulation)}
        output=io.StringIO()
        with patch.dict(sys.modules,modules), patch.object(sys,'argv',['viewer','--analysis','unused']), \
                patch.object(viewer,'build_playlist',return_value=[]), \
                patch.object(viewer,'check_compatible'), \
                patch.object(viewer,'view',side_effect=RuntimeError('camera initialization failed')), \
                redirect_stdout(io.StringIO()),redirect_stderr(output):
            with self.assertRaisesRegex(RuntimeError,'camera initialization failed'):
                viewer.main()
        self.assertEqual(order,['clear','unsubscribe','close'])
        self.assertIn('camera initialization failed',output.getvalue())


if __name__=='__main__':
    unittest.main()
