"""Quick CPU process/queue tests; never execute the Isaac evaluation entrypoint."""
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from training_dashboard.manager import Manager
from training_dashboard.evaluation_queue import EvaluationQueue
from training_dashboard.tests.test_dashboard import FakeCatalog


class Board:
    cached = {'old': True}
    def _evaluation(self, path):
        result = json.loads(path.read_text())
        if not result['complete']:
            return None, 'incomplete'
        return result, None


@pytest.fixture
def setup(tmp_path):
    manager = Manager(FakeCatalog(tmp_path), tmp_path/'data', discover=lambda: [])
    rows = [dict(id=str(i), task_id='test-task', checkpoint=f'/model{i}.pt', checkpoint_sha256=str(i)*64,
                 training_seed=43, grid_points=4, timesteps=200000, argv=[sys.executable, 'fixed-evaluate.py'])
            for i in range(3)]
    launches = []
    def launch(job):
        launches.append(job['candidate_id'])
        output = Path(job['output']); output.mkdir(parents=True)
        result = dict(complete=True, checkpoint_sha256=job['checkpoint_sha256'], task_id=job['task_id'],
                      successes=3, trials=4, success_rate=.75)
        code = "import json,time;from pathlib import Path;time.sleep(.05);print('[PAPER] completed=4/4',flush=True);"
        if job['candidate_id'] != '1':
            code += f"Path({str(output/'summary.json')!r}).write_text({json.dumps(result)!r})"
        with open(job['log_path'], 'ab') as log:
            return subprocess.Popen([sys.executable,'-c',code], stdout=log, stderr=log, start_new_session=True)
    q = EvaluationQueue(manager, lambda force, **kwargs: dict(items=rows), Board(), launcher=launch, external=lambda:False)
    manager.evaluations = q
    yield manager, q, rows, launches
    for child in q.children.values():
        if child.poll() is None: child.terminate()
        child.wait(timeout=2)
    manager.close()


def settle(q):
    end=time.monotonic()+3
    while any(j['status'] in ('queued','running','starting') for j in q.jobs()):
        q.tick()
        if time.monotonic()>end:pytest.fail('queue failed to finish')
        time.sleep(.015)


def test_batch_is_atomic_and_duplicate_ids_are_idempotent(setup):
    m,q,rows,launches=setup
    with pytest.raises(ValueError):q.add(['0','missing'])
    assert q.jobs()==[]
    first=q.add(['0','0','2']); second=q.add(['0'])
    assert len(first)==10 and len(q.jobs())==10 and len(second)==5 and first[0]['id']==second[0]['id']
    assert launches==[]


def test_batch_runs_serially_failure_does_not_stop_following_job(setup):
    m,q,rows,launches=setup
    q.add(['0','1','2']);q.tick();q.tick()
    assert launches==['0']
    settle(q)
    assert launches==['0']*5+['1']*5+['2']*5
    assert [j['status'] for j in q.jobs()]==['succeeded']*5+['failed']*5+['succeeded']*5
    assert q.snapshot()['jobs'][0]['success_rate']==.75
    assert 'completed=4/4' in q.log(q.jobs()[0]['id'])['text']


def test_double_training_and_external_evaluation_block_launch(setup):
    m,q,rows,launches=setup
    q.add(['0']);m.discover=lambda:[dict(pid=123,process_created=1),dict(pid=456,process_created=2)]
    q.tick();assert launches==[]
    assert '降至1项' in q.snapshot()['jobs'][0]['waiting_reason']
    m.discover=lambda:[];q.external=lambda:True
    q.tick();assert launches==[]
    q.external=lambda:False;settle(q)
    assert launches==['0']*5


def test_cylinder_training_and_evaluation_cannot_overlap(setup):
    from types import SimpleNamespace
    m,q,rows,launches=setup
    m.catalog.tasks={'cylinder':SimpleNamespace(object_name='Cylinder'),
                     'test-task':SimpleNamespace(object_name='Cuboid')}
    rows[0]['task_id']='cylinder'
    q.add(['0'])
    process=dict(pid=123,process_created=1,argv=['--task','test-task'])
    m.discover=lambda:[process]
    q.tick()
    assert not launches and q.exclusive_gpu_reserved()
    assert '独占GPU' in q.snapshot()['jobs'][0]['waiting_reason']
    assert not m.can_launch_training(dict(config=dict(task='test-task')), [])
    m.discover=lambda:[]
    q.tick()
    assert launches==['0']
    assert not m.can_launch_training(dict(config=dict(task='test-task')), [])


def test_running_cylinder_blocks_even_non_cylinder_evaluation(setup):
    from types import SimpleNamespace
    m,q,rows,launches=setup
    m.catalog.tasks={'cylinder':SimpleNamespace(object_name='Cylinder')}
    q.add(['0'])
    m.discover=lambda:[dict(pid=123,process_created=1,argv=['--task','cylinder'])]
    q.tick()
    assert not launches
    assert '独占GPU' in q.snapshot()['jobs'][0]['waiting_reason']
    m.discover=lambda:[]
    q.tick()
    assert launches==['0']


def test_pending_evaluation_allows_one_training_but_reserves_second_slot(setup):
    m,q,rows,launches=setup
    training=[]
    def launch(job):
        child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(10)'],start_new_session=True)
        training.append(child)
        return child,str(m.data/'logs/training.log')
    m.launcher=launch
    m.add(dict(name='training'));m.add(dict(name='waiting'));m.set_parallelism(2);m.queue(True)
    q.add(['0']);m.tick()
    try:
        assert len(training)==1 and training[0].poll() is None
        assert {j['status'] for j in m.jobs()}=={'running','queued'}
        assert launches==['0']
        assert m.state()['effective_max_parallel']==1 and m.state()['evaluation_reserved']
        m.tick();assert len(training)==1
        settle(q)
        assert not m.state()['evaluation_reserved'] and m.state()['effective_max_parallel']==2
        m.tick();assert len(training)==2
    finally:
        for child in training:
            child.terminate();child.wait(timeout=2)


def test_service_restart_reattaches_running_process_without_relaunch(setup):
    m,q,rows,launches=setup
    q.add(['0']);q.tick()
    restored=EvaluationQueue(m,q.candidates,q.board,launcher=q.launcher,external=lambda:False)
    restored.tick();assert launches==['0']
    settle(restored)
    assert all(j['status']=='succeeded' for j in restored.jobs()) and launches==['0']*5
    for child in q.children.values():child.wait(timeout=2)


def test_cancel_and_changed_candidate_never_launch(setup):
    m,q,rows,launches=setup
    jobs=q.add(['0']);job=jobs[0]
    for queued in jobs:q.cancel(queued['id'])
    assert not q.reserves_slot()
    with pytest.raises(ValueError):q.cancel(job['id'])
    q.add(['2']);rows.pop();q.tick()
    assert launches==[] and next(j for j in q.jobs() if j['candidate_id']=='2')['status']=='failed'


def test_single_training_runs_alongside_evaluation_without_waiting_for_training_queue(setup):
    m,q,rows,launches=setup
    m.discover=lambda:[dict(pid=123,process_created=1)]
    m.add(dict(name='queued training'))
    q.add(['0']);q.tick()
    assert launches==['0'] and q.jobs()[0]['status']=='running'
    assert m.jobs()[0]['status']=='queued'
    assert '1个评测与1个训练并行' in q.snapshot()['policy']
    settle(q)


def test_external_evaluation_limits_training_and_does_not_launch_second_evaluation(setup):
    m,q,rows,launches=setup
    m.set_parallelism(2);q.external=lambda:True
    assert m.training_capacity()==1
    assert m.state()['evaluation_reserved']
    q.add(['0']);q.tick();assert launches==[]
    q.external=lambda:False
    for job in q.jobs():q.cancel(job['id'])
    assert m.training_capacity()==2


def test_existing_double_training_drains_without_signals_before_evaluation(setup):
    m,q,rows,launches=setup
    m.set_parallelism(2)
    m.discover=lambda:[dict(pid=123,process_created=1),dict(pid=456,process_created=2)]
    q.add(['0']);q.tick();assert launches==[]
    m.discover=lambda:[dict(pid=456,process_created=2)]
    q.tick();assert launches==['0']


def test_restarted_queue_reserves_only_one_training_slot(setup):
    m,q,rows,launches=setup
    m.set_parallelism(2);q.add(['0']);q.tick()
    restored=EvaluationQueue(m,q.candidates,q.board,launcher=q.launcher,external=lambda:False)
    m.evaluations=restored
    m.discover=lambda:[dict(pid=123,process_created=1)]
    restored.tick()
    assert launches==['0'] and m.training_capacity()==1
    settle(restored)
    assert m.training_capacity()==2
    for child in q.children.values():child.wait(timeout=2)


def test_budget_filter_enforced_by_server(setup):
    m,q,rows,launches=setup
    rows[0]['timesteps']=199999
    with pytest.raises(ValueError):q.add(['0'])
    assert q.jobs()==[]


def test_http_start_batch_authentication_cancel_and_log(setup):
    from http.server import ThreadingHTTPServer
    import threading
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError
    from training_dashboard.app import handler_for
    m,q,rows,launches=setup
    server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(m))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        token=json.load(urlopen(base+'/api/state'))['token']
        def post(route,data,auth=token):
            return json.load(urlopen(Request(base+route,data=json.dumps(data).encode(),method='POST',
                headers={'Content-Type':'application/json','X-Dashboard-Token':auth})))
        with pytest.raises(HTTPError) as error:post('/api/evaluations',{'ids':['0']},'invalid')
        assert error.value.code==403 and q.jobs()==[]
        jobs=post('/api/evaluations',{'ids':['0','2']})['jobs']
        assert len(jobs)==10 and launches==[]
        assert len(json.load(urlopen(base+'/api/evaluations'))['jobs'])==10
        assert json.load(urlopen(base+f"/api/evaluations/{jobs[0]['id']}/log"))['text']
        post(f"/api/evaluations/{jobs[0]['id']}/cancel",{})
        assert q.jobs()[0]['status']=='cancelled'
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)


def test_nonzero_exit_or_wrong_weight_cannot_be_success(setup):
    m,q,rows,launches=setup
    job=q.add(['0'])[0];output=Path(job['output']);output.mkdir(parents=True)
    (output/'summary.json').write_text(json.dumps(dict(complete=True,task_id=job['task_id'],
        checkpoint_sha256='wrong',successes=4,trials=4,success_rate=1.)))
    q._finish(job,0)
    assert q.jobs()[0]['status']=='failed'
    q._finish(job,1)
    assert q.jobs()[0]['status']=='failed' and '退出码 1' in q.jobs()[0]['error']


def test_source_traceback_overrides_missing_summary_even_with_zero_exit(setup):
    m,q,rows,launches=setup
    job=q.add(['0'])[0]
    Path(job['log_path']).write_text('Traceback (most recent call last):\n'
        'ValueError: Paper experiment source changed since the artifact was created\n')
    q._finish(job,0)
    saved=q.jobs()[0]
    assert saved['status']=='failed' and '来源校验未通过' in saved['error']
    assert 'No such file' not in saved['error']
    # Historical database errors stay intact, but GET supplies the root cause.
    saved['error']='No such file or directory: summary.json';q.save(saved)
    shown=q.snapshot()['jobs'][0]
    assert '来源校验未通过' in shown['failure_detail']
    assert q.jobs()[0]['error']=='No such file or directory: summary.json'


def test_other_traceback_keeps_actual_cause_and_missing_log_keeps_fallback(setup):
    m,q,rows,launches=setup
    job=q.add(['0'])[0]
    Path(job['log_path']).write_text('Traceback (most recent call last):\nRuntimeError: CUDA out of memory.\n')
    q._finish(job,1)
    assert q.jobs()[0]['error']=='RuntimeError: CUDA out of memory.'
    Path(job['log_path']).unlink()
    q._finish(job,1)
    assert '退出码 1' in q.jobs()[0]['error']


def test_delete_failed_group_preserves_files_and_other_model_batches(setup):
    m,q,rows,launches=setup
    first=q.add(['0']);second=q.add(['2'])
    paths=[]
    weight=m.data/'model.pt';weight.write_bytes(b'preserved checkpoint')
    for job in first:
        job.update(status='failed',finished_at=time.time(),error='original failure',checkpoint=str(weight));q.save(job)
        log=Path(job['log_path']);log.write_text('original log');paths.append(log)
        output=Path(job['output']);output.mkdir(parents=True)
        artifact=output/'partial.json';artifact.write_text('retained output');paths.append(artifact)
    result=q.delete_failed_group(first[0]['batch_id'])
    assert result==dict(group_id=first[0]['batch_id'],deleted_count=5)
    assert {j['id'] for j in q.jobs()}=={j['id'] for j in second}
    assert len(q.snapshot()['jobs'])==5 and launches==[]
    archived=[j for j in q.jobs(include_deleted=True) if j.get('deleted_at')]
    assert len(archived)==5 and all(j['error']=='original failure' for j in archived)
    assert all(path.is_file() for path in paths) and weight.read_bytes()==b'preserved checkpoint'
    assert q.delete_failed_group(first[0]['batch_id'])['deleted_count']==0
    restored=EvaluationQueue(m,q.candidates,q.board,external=lambda:False)
    assert {j['id'] for j in restored.jobs()}=={j['id'] for j in second}


@pytest.mark.parametrize('state',['queued','starting','running','succeeded','cancelled'])
def test_delete_failed_group_rejects_mixed_or_active_group_atomically(setup,state):
    m,q,rows,launches=setup
    jobs=q.add(['0'])
    for job in jobs:job.update(status='failed');q.save(job)
    job=jobs[-1];job['status']=state;q.save(job)
    with pytest.raises(ValueError,match='整组均已失败'):q.delete_failed_group(jobs[0]['batch_id'])
    assert len(q.jobs())==5 and not any(j.get('deleted_at') for j in q.jobs(include_deleted=True))


def test_delete_failed_group_rejects_live_pid_and_handles_legacy_record(setup):
    import os
    import psutil
    m,q,rows,launches=setup
    job=q.add(['0'])[0]
    # A failed status is insufficient when the recorded process is still alive.
    for key in ['batch_id','repeat_index','repeat_count']:job.pop(key)
    job.update(status='failed',pid=os.getpid(),process_created=psutil.Process().create_time());q.save(job)
    with pytest.raises(ValueError,match='尚未退出'):q.delete_failed_group(job['id'])
    job.update(pid=None,process_created=None);q.save(job)
    assert q.delete_failed_group(job['id'])['deleted_count']==1
    assert len(q.jobs())==4
    with pytest.raises(ValueError,match='不存在'):q.delete_failed_group('unknown-group')


def test_http_delete_failed_group_requires_token_and_hides_archived_group(setup):
    from http.server import ThreadingHTTPServer
    import threading
    from urllib.request import Request,urlopen
    from urllib.error import HTTPError
    from training_dashboard.app import handler_for
    m,q,rows,launches=setup
    jobs=q.add(['0'])
    for job in jobs:job['status']='failed';q.save(job)
    server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(m))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    def remove(token):
        request=Request(base+f"/api/evaluations/{jobs[0]['batch_id']}/delete",data=b'{}',method='POST',
            headers={'Content-Type':'application/json','X-Dashboard-Token':token})
        return json.load(urlopen(request))
    try:
        token=json.load(urlopen(base+'/api/state'))['token']
        with pytest.raises(HTTPError) as error:remove('invalid')
        assert error.value.code==403 and len(q.jobs())==5
        assert remove(token)['deleted_count']==5
        assert json.load(urlopen(base+'/api/evaluations'))['jobs']==[]
        assert len(q.jobs(include_deleted=True))==5
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)


def test_four_models_create_twenty_unique_independent_launches(setup):
    m,q,rows,launches=setup
    rows.append(dict(rows[0],id='3',checkpoint='/model3.pt',checkpoint_sha256='3'*64))
    jobs=q.add(['0','1','2','3'])
    assert len(jobs)==20 and len({j['output'] for j in jobs})==20
    assert len({j['log_path'] for j in jobs})==20
    for candidate in ['0','1','2','3']:
        group=[j for j in jobs if j['candidate_id']==candidate]
        assert [j['repeat_index'] for j in group]==[1,2,3,4,5]
        assert {j['repeat_count'] for j in group}=={5}
        assert len({j['batch_id'] for j in group})==1
        assert all('--rounds' not in j['argv'] or j['argv'][j['argv'].index('--rounds')+1]=='1' for j in group)
    settle(q)
    assert launches==['0']*5+['1']*5+['2']*5+['3']*5


def test_later_repeats_survive_first_result_and_repeat_submit_is_idempotent(setup):
    m,q,rows,launches=setup
    def candidates(force,include_evaluated=False):
        completed=any(j['status']=='succeeded' for j in q.jobs())
        return dict(items=rows if include_evaluated or not completed else [])
    q.candidates=candidates
    jobs=q.add(['0']);q.tick()
    child=q.children[jobs[0]['id']];child.wait(timeout=2)
    q.tick()  # verifies repeat 1, launches repeat 2 despite pending inventory removal
    again=q.add(['0'])
    assert [j['id'] for j in again]==[j['id'] for j in jobs]
    assert len(q.jobs())==5
    settle(q)
    assert launches==['0']*5 and all(j['status']=='succeeded' for j in q.jobs())


def test_progress_eta_uses_advancing_samples_not_repeated_polls(setup, monkeypatch):
    import training_dashboard.evaluation_queue as module
    m,q,rows,launches=setup
    job=q.add(['0'])[0]
    job.update(status='running',started_at=1000,grid_points=1000);q.save(job)
    log=Path(job['log_path'])
    log.write_text('[PAPER] completed=100/1000\n')
    monkeypatch.setattr(module.time,'time',lambda:1010.)
    first=q.snapshot()['jobs'][0]
    assert first['progress_fraction']==.1 and first['eta_seconds'] is None
    assert first['elapsed_seconds']==10
    log.write_text('[PAPER] completed=100/1000\n[PAPER] completed=200/1000\n')
    monkeypatch.setattr(module.time,'time',lambda:1020.)
    second=q.snapshot()['jobs'][0]
    assert second['eta_seconds']==80 and second['estimated_finish_at']==1100
    monkeypatch.setattr(module.time,'time',lambda:1025.)
    repeated=q.snapshot()['jobs'][0]
    assert repeated['estimated_finish_at']==1100 and repeated['eta_seconds']==75
    assert len(q.progress_samples[job['id']])==2
    monkeypatch.setattr(module.time,'time',lambda:1081.)
    stalled=q.snapshot()['jobs'][0]
    assert stalled['progress_stale'] and stalled['eta_seconds'] is None
    assert stalled['estimated_finish_at'] is None


def test_progress_initialization_completion_and_terminal_states(setup, monkeypatch):
    import training_dashboard.evaluation_queue as module
    m,q,rows,launches=setup
    jobs=q.add(['0']);job=jobs[0]
    assert q.snapshot()['jobs'][0]['eta_note']=='等待启动'
    job.update(status='running',started_at=1000);q.save(job)
    monkeypatch.setattr(module.time,'time',lambda:1010.)
    initial=q.snapshot()['jobs'][0]
    assert initial['completed_trials']==0 and initial['eta_seconds'] is None
    Path(job['log_path']).write_text('[PAPER] completed=4/4\n')
    finishing=q.snapshot()['jobs'][0]
    assert finishing['progress_fraction']==1 and '收尾' in finishing['eta_note']
    job.update(status='succeeded',trials=4,finished_at=1020);q.save(job)
    done=q.snapshot()['jobs'][0]
    assert done['progress_fraction']==1 and done['elapsed_seconds']==20
    assert done['eta_seconds'] is None and done['eta_note']=='已完成'
    job.update(status='failed');q.save(job)
    failed=q.snapshot()['jobs'][0]
    assert failed['eta_note']=='已结束' and failed['estimated_finish_at'] is None


def test_eta_restarts_with_fresh_samples_and_ignores_short_windows(setup, monkeypatch):
    import training_dashboard.evaluation_queue as module
    m,q,rows,launches=setup
    job=q.add(['0'])[0];job.update(status='running',started_at=1000,grid_points=100);q.save(job)
    log=Path(job['log_path']);log.write_text('[PAPER] completed=10/100\n')
    monkeypatch.setattr(module.time,'time',lambda:1010.);q.snapshot()
    log.write_text('[PAPER] completed=20/100\n')
    monkeypatch.setattr(module.time,'time',lambda:1012.)
    assert q.snapshot()['jobs'][0]['eta_seconds'] is None
    restored=EvaluationQueue(m,q.candidates,q.board,launcher=q.launcher,external=lambda:False)
    monkeypatch.setattr(module.time,'time',lambda:1030.)
    assert restored.snapshot()['jobs'][0]['eta_seconds'] is None
    assert len(restored.progress_samples[job['id']])==1


def test_bursty_completions_use_cumulative_rate_instead_of_tiny_delta(setup, monkeypatch):
    import training_dashboard.evaluation_queue as module
    m,q,rows,launches=setup
    job=q.add(['0'])[0];job.update(status='running',started_at=1000,grid_points=1300);q.save(job)
    log=Path(job['log_path']);log.write_text('[PAPER] completed=768/1300\n')
    monkeypatch.setattr(module.time,'time',lambda:1250.);q.snapshot()
    log.write_text('[PAPER] completed=771/1300\n')
    monkeypatch.setattr(module.time,'time',lambda:1262.)
    result=q.snapshot()['jobs'][0]
    assert result['eta_seconds']==pytest.approx(529*262/771)
    assert 0 < result['eta_seconds'] < 300
