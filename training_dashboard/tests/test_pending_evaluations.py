"""CPU inventory checks: final-step evidence, checkpoint identity and real grid results."""
import hashlib
import json
import shlex
from types import SimpleNamespace

import pytest

from training_dashboard.catalog import Catalog
from training_dashboard.leaderboard import Leaderboard, digest
from training_dashboard.pending_evaluations import PendingEvaluations
from training_dashboard.tests.test_leaderboard import TASK, GRID, evaluation, write_json


def inventory(repo, **kwargs):
    catalog = SimpleNamespace(repo=repo, tasks={TASK: None}, python='/env with spaces/python',
        protocol=SimpleNamespace(evaluation_grid=lambda version: GRID), _sha256=Catalog._sha256)
    def inspect(path):
        manifest = json.loads((path.parent.parent / 'params/manifest.json').read_text())
        return 200000, digest(manifest)
    return PendingEvaluations(catalog, Leaderboard(repo, grid_provider=lambda version: GRID),
                              inspector=kwargs.get('inspector', inspect),
                              source_verifier=kwargs.get('source_verifier', lambda identity: None))


def training(repo, name='train', content=b'final'):
    run = repo / 'logs/paper_grasping/training' / TASK / name
    write_json(run / 'params/manifest.json', dict(task_id=TASK, timesteps=200000, seed=43,
        spec=dict(modality='VTP', object_name='Cuboid', reward_version=4), scene_hash='scene', code={}))
    weight = run / 'checkpoints/agent_200000.pt'
    weight.parent.mkdir(parents=True, exist_ok=True)
    weight.write_bytes(content)
    return run, weight


def test_completed_run_command_quoting_and_missing_optional_labels(tmp_path):
    run, weight = training(tmp_path, 'run with spaces')
    result = inventory(tmp_path).snapshot()
    row, = result['items']
    tokens = shlex.split(row['command'])
    assert tokens[:3] == ['cd', str(tmp_path), '&&']
    assert tokens[3:11] == ['for', 'paper_eval_repeat', 'in', '1', '2', '3', '4', '5;']
    assert '/env with spaces/python' in tokens
    assert tokens[tokens.index('--rounds') + 1] == '1'
    import subprocess
    assert subprocess.run(['bash', '-n'], input=row['command'], text=True, capture_output=True).returncode == 0
    assert tokens[tokens.index('--checkpoint') + 1] == str(weight.relative_to(tmp_path))
    assert tokens[tokens.index('--seed') + 1] == '42'
    assert row['training_seed'] == 43
    assert '--occlusion_grid' not in tokens and '--enable_cameras' in tokens
    assert '未找到' in row['note']


def test_old_evaluated_model_does_not_hide_new_run(tmp_path):
    evaluation(tmp_path, 'old', checkpoint_hash=hashlib.sha256(b'old').hexdigest())
    old_weight = tmp_path / 'logs/paper_grasping/training' / TASK / 'train/checkpoints/agent_200000.pt'
    old_weight.parent.mkdir(parents=True); old_weight.write_bytes(b'old')
    new_run, _ = training(tmp_path, 'new', b'new')
    result = inventory(tmp_path).snapshot()
    assert [r['run_dir'] for r in result['items']] == [str(new_run)]


@pytest.mark.parametrize('complete,source', [(False, 'policy'), (True, 'recorded_sequence')])
def test_incomplete_and_replay_do_not_remove_pending(tmp_path, complete, source):
    evaluation(tmp_path, 'result', complete=complete, action_source=source)
    training(tmp_path)
    assert len(inventory(tmp_path).snapshot()['items']) == 1


def test_filename_alone_does_not_prove_completion(tmp_path):
    training(tmp_path)
    result = inventory(tmp_path, inspector=lambda p: (10000, 'wrong')).snapshot()
    assert result['items'] == [] and len(result['errors']) == 1


def test_source_rejection_blocks_candidate_before_weight_inspection(tmp_path):
    training(tmp_path)
    def rejected(identity):
        raise ValueError('Paper experiment source changed since the artifact was created')
    def forbidden(path):
        pytest.fail('Source-incompatible weights must not be offered for evaluation')
    pending=inventory(tmp_path,source_verifier=rejected,inspector=forbidden)
    result=pending.snapshot()
    assert not result['items'] and len(result['errors'])==1
    assert '训练源码来源校验失败' in result['errors'][0]['reason']


def test_force_refresh_rechecks_source_even_when_weight_identity_is_cached(tmp_path):
    training(tmp_path)
    accepted=[True]
    def verify(identity):
        if not accepted[0]:raise ValueError('unregistered source change')
    pending=inventory(tmp_path,source_verifier=verify)
    assert len(pending.snapshot()['items'])==1
    accepted[0]=False
    assert not pending.snapshot(force=True)['items']
    assert not pending.snapshot(force=True,include_evaluated=True)['items']


def test_active_run_and_missing_final_weight_are_excluded(tmp_path):
    run, weight = training(tmp_path)
    pending = inventory(tmp_path)
    assert pending.snapshot([dict(run_dir=str(run), status='running')])['items'] == []
    weight.rename(weight.with_name('agent_10000.pt'))
    assert pending.snapshot(force=True)['items'] == []


def test_grid_matches_scene_object_and_digest_and_refresh_detects_results(tmp_path):
    run, weight = training(tmp_path)
    grid = tmp_path / 'logs/paper_grasping/occlusion/Cuboid/grid4.csv'
    grid.parent.mkdir(parents=True); grid.write_text('grid fixture')
    write_json(grid.with_suffix('.json'), dict(scene_hash='scene', object_name='Cuboid',
               kind='grid4', csv_sha256=Catalog._sha256(grid)))
    pending = inventory(tmp_path)
    assert '--occlusion_grid' in pending.snapshot()['items'][0]['command']
    evaluation(tmp_path, 'completed', seed=43, checkpoint_hash=Catalog._sha256(weight))
    assert pending.snapshot(force=True)['items'] == []


def test_include_evaluated_revalidates_weight_without_polluting_pending_cache(tmp_path):
    path, run = evaluation(tmp_path, 'done', checkpoint_hash=hashlib.sha256(b'final').hexdigest())
    weight=run/'checkpoints/agent_200000.pt';weight.parent.mkdir(parents=True);weight.write_bytes(b'final')
    manifest=json.loads((run/'params/manifest.json').read_text());manifest.update(scene_hash='same-scene',code={})
    write_json(run/'params/manifest.json',manifest)
    pending=inventory(tmp_path)
    assert pending.snapshot()['items']==[]
    assert len(pending.snapshot(include_evaluated=True)['items'])==1
    assert pending.snapshot()['items']==[]


def test_copied_command_starts_five_distinct_cpu_processes(tmp_path):
    import subprocess
    import sys
    training(tmp_path)
    entry=tmp_path/'scripts/paper_grasping/evaluate_grid.py';entry.parent.mkdir(parents=True)
    entry.write_text("import os,sys,json\nfrom pathlib import Path\nwith Path('launches.jsonl').open('a') as f:f.write(json.dumps({'pid':os.getpid(),'argv':sys.argv[1:]})+'\\n')\n")
    pending=inventory(tmp_path);pending.catalog.python=sys.executable
    command=pending.snapshot()['items'][0]['command']
    subprocess.run(['bash','-c',command],check=True,timeout=5)
    launches=[json.loads(line) for line in (tmp_path/'launches.jsonl').read_text().splitlines()]
    assert len(launches)==5 and len({row['pid'] for row in launches})==5
    assert all(row['argv'][row['argv'].index('--rounds')+1]=='1' for row in launches)
