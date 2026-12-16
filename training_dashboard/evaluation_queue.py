"""Persistent serial launcher for explicit dashboard grid-evaluation requests."""
from __future__ import annotations

import json
from collections import deque
import os
from pathlib import Path
import re
import subprocess
import statistics
import time
import uuid

import psutil

from .manager import identity_alive
from .metrics import tail

DEFAULT_REPEATS = 5
LIVE = {'queued', 'starting', 'running'}
PROGRESS = re.compile(r'\[PAPER\] completed=(\d+)/(\d+)')
EXCEPTION_LINE = re.compile(r'^[\w.]+(?:Error|Exception|Interrupt|Exit)(?::[^\n]*)?$', re.MULTILINE)


def evaluation_processes(repo):
    expected = {(Path(repo) / 'scripts/paper_grasping' / name).resolve()
                for name in ('evaluate_grid.py', 'evaluate_800.py')}
    for p in psutil.process_iter(['cmdline', 'status']):
        try:
            argv = p.info['cmdline'] or []
            if not argv or 'python' not in Path(argv[0]).name.lower() or p.info['status'] == psutil.STATUS_ZOMBIE:
                continue
            args = argv[1:]
            while args and args[0] in ('-u', '-B', '-E', '-s', '-S'):
                args = args[1:]
            if not args or args[0].startswith('-'):
                continue
            script = Path(args[0])
            if not script.is_absolute():
                script = Path(p.cwd()) / script
            if script.resolve() in expected:
                return True
        except (psutil.Error, OSError):
            continue
    return False


class EvaluationQueue:
    def __init__(self, manager, candidates, board, *, launcher=None, external=None):
        self.manager, self.candidates, self.board = manager, candidates, board
        self.children = {}
        self.progress_samples = {}
        self.launcher = launcher or self._launch
        self.external = external or (lambda: evaluation_processes(manager.repo))
        with manager.lock:
            manager.db.execute('CREATE TABLE IF NOT EXISTS evaluations (id TEXT PRIMARY KEY, body TEXT NOT NULL)')
            manager.db.commit()

    def jobs(self, *, include_deleted=False):
        rows = [json.loads(r[0]) for r in self.manager.db.execute('SELECT body FROM evaluations ORDER BY rowid')]
        return rows if include_deleted else [job for job in rows if not job.get('deleted_at')]

    def save(self, job):
        self.manager.db.execute('INSERT INTO evaluations VALUES (?, ?) '
                                'ON CONFLICT(id) DO UPDATE SET body=excluded.body',
                                (job['id'], json.dumps(job, ensure_ascii=False, allow_nan=False)))
        self.manager.db.commit()

    def reserves_slot(self):
        """Reserve one of the workstation's two process slots for evaluation."""
        return any(j['status'] in LIVE for j in self.jobs()) or self.external()

    def exclusive_gpu_reserved(self):
        jobs = [j for j in self.jobs() if j['status'] in LIVE]
        active = next((j for j in jobs if j['status'] != 'queued'), None)
        first = active or next(iter(jobs), None)
        return bool(first and self.manager.exclusive_gpu_task(first['task_id']))

    def add(self, ids):
        if not isinstance(ids, list) or not ids or len(ids) > 100 or any(not isinstance(i, str) for i in ids):
            raise ValueError('请选择1至100个待评测模型')
        available = {r['id']: r for r in self.candidates(True)['items'] if r['timesteps'] >= 200000}
        # Validate the whole batch before recording any request. Existing active
        # requests are idempotent even if a result has just appeared on disk.
        with self.manager.lock:
            jobs = self.jobs()
            active = {j['candidate_id'] for j in jobs if j['status'] in LIVE}
            if any(i not in available and i not in active for i in ids):
                raise ValueError('部分模型已评测、源码不兼容、未完成200000步或产物已变化，请刷新列表')
            result, new_jobs = [], []
            for candidate_id in dict.fromkeys(ids):
                if candidate_id in active:
                    latest = next(j for j in reversed(jobs) if j['candidate_id'] == candidate_id and j['status'] in LIVE)
                    # Return this request's complete group on a double-click;
                    # never add another five launches to an in-flight group.
                    result.extend(j for j in jobs if j['candidate_id'] == candidate_id and
                                  j.get('batch_id', j['id']) == latest.get('batch_id', latest['id']))
                    continue
                row = available[candidate_id]
                batch_id = uuid.uuid4().hex
                for repeat in range(1, DEFAULT_REPEATS + 1):
                    key = uuid.uuid4().hex
                    output = self.manager.repo / 'logs/paper_grasping/evaluation' / row['task_id'] / ('dashboard_' + key)
                    job = dict(id=key, batch_id=batch_id, repeat_index=repeat, repeat_count=DEFAULT_REPEATS,
                        candidate_id=candidate_id, task_id=row['task_id'],
                        checkpoint=row['checkpoint'], checkpoint_sha256=row['checkpoint_sha256'],
                        training_seed=row['training_seed'], grid_points=row['grid_points'],
                        argv=[*row['argv'], '--output', str(output)], output=str(output),
                        log_path=str(self.manager.data / 'logs' / (key + '.evaluation.log')),
                        status='queued', pid=None, process_created=None, requested_at=time.time(),
                        started_at=None, finished_at=None, error=None)
                    new_jobs.append(job); result.append(job)
            # Keep all five launches durable together, including a whole batch
            # of selected models. No process can launch until the lock is released.
            with self.manager.db:
                for job in new_jobs:
                    self.manager.db.execute('INSERT INTO evaluations VALUES (?, ?)',
                        (job['id'], json.dumps(job, ensure_ascii=False, allow_nan=False)))
            return result

    def cancel(self, key):
        with self.manager.lock:
            job = next((j for j in self.jobs() if j['id'] == key), None)
            if job is None or job['status'] != 'queued':
                raise ValueError('只能取消尚未开始的评测')
            job.update(status='cancelled', finished_at=time.time())
            self.save(job)
            return job

    def delete_failed_group(self, key):
        """Hide an entirely failed batch atomically; retain its records and files."""
        with self.manager.lock:
            group = [job for job in self.jobs(include_deleted=True)
                     if (job.get('batch_id') or job['id']) == key]
            if not group:
                raise ValueError('评测组不存在')
            if any(job['status'] != 'failed' for job in group):
                raise ValueError('只能删除整组均已失败的评测记录')
            if any(identity_alive(job.get('pid'), job.get('process_created'))
                   or (job['id'] in self.children and self.children[job['id']].poll() is None)
                   for job in group):
                raise ValueError('评测进程尚未退出，请稍后删除')
            pending = [job for job in group if not job.get('deleted_at')]
            now = time.time()
            with self.manager.db:
                for job in pending:
                    job['deleted_at'] = now
                    self.manager.db.execute('UPDATE evaluations SET body=? WHERE id=?',
                        (json.dumps(job, ensure_ascii=False, allow_nan=False), job['id']))
            for job in pending:
                self.progress_samples.pop(job['id'], None)
                self.children.pop(job['id'], None)
            return dict(group_id=key, deleted_count=len(pending))

    def _launch(self, job):
        with Path(job['log_path']).open('ab', buffering=0) as stream:
            return subprocess.Popen(job['argv'], cwd=self.manager.repo, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                env=dict(os.environ, PYTHONUNBUFFERED='1', TERM=os.environ.get('TERM') or 'xterm'))

    def failure_reason(self, job, fallback):
        """Kit can exit with code 0 after an exception; prefer its real traceback."""
        log = tail(job['log_path'], 96000)
        exceptions = EXCEPTION_LINE.findall(log)
        if exceptions:
            reason = exceptions[-1]
            if 'Paper experiment source changed since the artifact was created' in reason:
                return '该次评测加载时源码来源校验未通过：' + reason
            return reason
        return fallback

    def _finish(self, job, code):
        try:
            if code not in (None, 0):
                raise ValueError(f'评测进程退出码 {code}；请查看日志')
            result, reason = self.board._evaluation(Path(job['output']) / 'summary.json')
            if (result is None or result['checkpoint_sha256'] != job['checkpoint_sha256']
                    or result['task_id'] != job['task_id']):
                raise ValueError(reason or '完整评测结果与请求的checkpoint不一致')
            job.update(status='succeeded', successes=result['successes'], trials=result['trials'],
                       success_rate=result['success_rate'])
            self.board.cached = None
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            job.update(status='failed', error=self.failure_reason(job, str(exc)))
        job.update(finished_at=time.time(), exit_code=code)
        self.save(job)

    def tick(self):
        # Called under the shared scheduling lock. Allow one training alongside
        # serial evaluation; existing double training must drain without signals.
        for job in self.jobs():
            if job['status'] not in ('running', 'starting'):
                continue
            child = self.children.get(job['id'])
            code = child.poll() if child else None
            if identity_alive(job.get('pid'), job.get('process_created')):
                return
            if child and code is None:
                return
            self.children.pop(job['id'], None)
            self._finish(job, code)
        processes = self.manager.discover()
        occupied = self.manager.occupied_slots(processes)
        if occupied > 1 or self.manager.exclusive_training_active(processes) or self.external():
            return
        for job in self.jobs():
            if job['status'] != 'queued':
                continue
            if occupied and self.manager.exclusive_gpu_task(job['task_id']):
                return
            try:
                # Revalidate after a potentially long wait; never run a replaced
                # checkpoint. Later repeats remain eligible after this batch's first
                # result has removed the model from the pending-only inventory.
                available = {r['id']: r for r in self.candidates(True,
                    include_evaluated=job.get('repeat_index', 1) > 1)['items'] if r['timesteps'] >= 200000}
                if job['candidate_id'] not in available:
                    raise ValueError('模型已评测、源码不兼容或权重已变化，请刷新待评测列表')
                row = available[job['candidate_id']]
                if row['checkpoint_sha256'] != job['checkpoint_sha256'] or row['checkpoint'] != job['checkpoint']:
                    raise ValueError('模型权重身份已变化')
                job.update(status='starting', started_at=time.time())
                self.save(job)
                child = self.launcher(job)
                self.children[job['id']] = child
                created = psutil.Process(child.pid).create_time()
                job.update(status='running', pid=child.pid, process_created=created)
                self.save(job)
            except Exception as exc:
                job.update(status='failed', error=f'启动失败：{exc}', finished_at=time.time())
                self.save(job)
            break

    def snapshot(self):
        with self.manager.lock:
            jobs = self.jobs()
            now = time.time()
            processes = self.manager.discover()
            waiting = self.manager.occupied_slots(processes) > 1
            exclusive_training = self.manager.exclusive_training_active(processes)
            for job in jobs:
                if job['status'] == 'failed':
                    # Keep persisted historical errors while showing the actual
                    # cause for old missing-summary failures after an upgrade.
                    job['failure_detail'] = self.failure_reason(job, job.get('error'))
                text = tail(job['log_path'], 24000)
                progress = list(PROGRESS.finditer(text))
                job['completed_trials'] = int(progress[-1][1]) if progress else 0
                if job['status'] == 'succeeded':
                    job['completed_trials'] = job['trials']
                target = job.get('trials') if job['status'] == 'succeeded' else job['grid_points']
                completed = max(0, min(target, job['completed_trials']))
                job.update(completed_trials=completed, progress_fraction=completed / target if target else 0,
                           elapsed_seconds=max(0, (job.get('finished_at') or now) - job['started_at'])
                           if job.get('started_at') else None,
                           eta_seconds=None, estimated_finish_at=None, progress_stale=False,
                           eta_note='等待启动' if job['status'] == 'queued' else '待估计')
                if job['status'] in ('running', 'starting'):
                    samples = self.progress_samples.setdefault(job['id'], deque(maxlen=24))
                    # Polling or shutdown log writes cannot create fake progress.
                    # After a server restart, collect fresh observations rather
                    # than infer timestamps from a potentially stale file mtime.
                    if completed > 0 and (not samples or completed > samples[-1][1]):
                        samples.append((now, completed))
                    if completed >= target and target:
                        job['eta_note'] = '网格已完成，等待收尾校验'
                    elif len(samples) >= 2:
                        intervals = [b[0] - a[0] for a, b in zip(samples, list(samples)[1:]) if b[0] > a[0]]
                        stale_after = max(60., 3 * statistics.median(intervals)) if intervals else 60.
                        job['progress_stale'] = now - samples[-1][0] > stale_after
                        span = samples[-1][0] - samples[0][0]
                        if job['progress_stale']:
                            job['eta_note'] = '进度暂未更新，等待新采样'
                        elif span >= 10 and job.get('started_at') and samples[-1][0] > job['started_at']:
                            # Point completions arrive in bursts. Estimate from
                            # total progress since process start (including init)
                            # instead of extrapolating a nearly empty short burst.
                            rate = completed / (samples[-1][0] - job['started_at'])
                            remaining = (target - completed) / rate
                            finish = samples[-1][0] + remaining
                            if finish >= now:
                                job.update(eta_seconds=finish - now, estimated_finish_at=finish,
                                           eta_note='按累计完成点数与已用时间估算，尾段可能变慢')
                            else:
                                job['eta_note'] = '预计时间已到，等待进度更新'
                elif job['status'] == 'succeeded':
                    job['eta_note'] = '已完成'
                elif job['status'] in ('failed', 'cancelled'):
                    job['eta_note'] = '已结束'
                if job['status'] == 'queued':
                    job['waiting_reason'] = ('Cylinder任务需独占GPU，等待已有训练和前序评测结束'
                        if exclusive_training or self.manager.exclusive_gpu_task(job['task_id']) else
                        '等待训练占用降至1项，已有训练继续运行' if waiting
                        else '等待前面的评测完成或调度启动，可与1个训练并行')
            return dict(jobs=jobs, now=now, default_repeats=DEFAULT_REPEATS,
                        policy='每个模型独立评测5次、合并展示；最多1个评测与1个训练并行，评测之间串行；Cylinder任务独占GPU')

    def log(self, key):
        with self.manager.lock:
            job = next((j for j in self.jobs() if j['id'] == key), None)
            if job is None:
                raise ValueError('评测任务不存在')
            return dict(text=tail(job['log_path'], 48000) or '等待启动或初始化日志…')
