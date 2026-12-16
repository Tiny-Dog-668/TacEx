"""Offline catalog and bounded loading for the recorded-trajectory viewer."""

from bisect import bisect_left
from collections import OrderedDict
import csv
import hashlib
import json
from pathlib import Path


METHODS = {'default': 'VTP', 'vtp_concat': 'VTPConcat',
           'vtp_weighted_concat': 'VTP-WeightedConcat', 'vt_legacy': 'VTLegacy'}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def scene_signature(metadata):
    """Policy/checkpoint can differ; physical scene, camera and units must match."""
    return {k: metadata[k] for k in ('scene_hash', 'joint_names', 'action_scales',
        'control_dt_s', 'reward_protocol', 'success_definition')}


def run_items(run):
    """Validate the run index without loading any per-step NPZ arrays."""
    run = Path(run).expanduser().resolve()
    summary = read_json(run / 'summary.json')
    manifest = read_json(run / 'trajectories/manifest.json')
    if not summary.get('complete') or not manifest.get('complete'):
        raise ValueError(f'Incomplete recording: {run}')
    if summary.get('action_source') != 'policy' or summary.get('replay'):
        raise ValueError(f'Expected an original policy evaluation: {run}')
    if manifest.get('version') != 1:
        raise ValueError(f'Unsupported trajectory version: {run}')
    if file_hash(run / 'trajectories/manifest.json') != summary['trajectories']['manifest_sha256']:
        raise ValueError(f'Trajectory manifest hash mismatch: {run}')
    for name, extension in (('index', 'csv'), ('schema', 'json')):
        if file_hash(run / f'trajectories/{name}.{extension}') != manifest[f'{name}_sha256']:
            raise ValueError(f'Trajectory {name} hash mismatch: {run}')
    for key in ('task_id', 'checkpoint_sha256', 'scene_hash', 'reward_protocol'):
        if summary[key] != manifest['metadata'][key]:
            raise ValueError(f'Trajectory identity mismatch ({key}): {run}')
    signature = scene_signature(manifest['metadata'])
    if scene_signature(summary) != signature:
        raise ValueError(f'Trajectory control/scene metadata mismatch: {run}')
    schedule = read_json(run / 'schedule.json')
    schedule_hash = hashlib.sha256(json.dumps(schedule, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if schedule_hash != summary['schedule_sha256']:
        raise ValueError(f'Schedule hash mismatch: {run}')
    with (run / 'trials.csv').open(newline='') as stream:
        trials = list(csv.DictReader(stream))
    with (run / 'trajectories/index.csv').open(newline='') as stream:
        entries = list(csv.DictReader(stream))
    plan = {int(r['trial_index']): r for r in schedule}
    rows = {int(r['trial_index']): r for r in trials}
    index = {int(r['trial_index']): r for r in entries}
    if (len(plan) != len(schedule) or len(rows) != len(trials) or len(index) != len(entries)
            or set(plan) != set(rows) or set(plan) != set(index)
            or len(plan) != summary['trials'] or len(plan) != manifest['completed_trials']
            or len(plan) != manifest['expected_trials']):
        raise ValueError(f'Incomplete or duplicate trial coverage: {run}')
    if (sum(int(r['success']) for r in trials) != summary['successes']
            or abs(summary['success_rate'] - summary['successes'] / len(trials)) > 1e-10):
        raise ValueError(f'Summary/trial success counts differ: {run}')
    spec = summary.get('spec', {})
    method = METHODS.get(spec.get('policy_variant'), summary['task_id'])
    if spec.get('modality') != 'VTP':
        method = summary['task_id']
    seed = summary.get('training_seed')
    policy_label = f"{method} | seed {seed} | {summary['checkpoint_sha256'][:8]}"
    names = ('summary.json', 'trials.csv', 'schedule.json',
             'trajectories/manifest.json', 'trajectories/index.csv', 'trajectories/schema.json')
    hashes = {name: file_hash(run / name) for name in names}
    result, seen = [], set()
    for trial_id in sorted(plan):
        trial, entry, expected = rows[trial_id], index[trial_id], plan[trial_id]
        pair = (int(trial['grid_index']), int(trial['round_index']))
        if pair in seen or trial['success'] not in ('0', '1'):
            raise ValueError(f'Duplicate position/round or invalid outcome: {run}')
        seen.add(pair)
        for key in ('grid_index', 'round_index'):
            if int(trial[key]) != expected[key] or int(entry[key]) != expected[key]:
                raise ValueError(f'Trial/index schedule mismatch: {run}')
        if int(trial['reset_seed']) != expected['reset_seed']:
            raise ValueError(f'Trial seed differs from schedule: {run}')
        for key in ('x', 'y'):
            if abs(float(trial[key]) - expected[key]) > 1e-6 or abs(float(entry[key]) - expected[key]) > 1e-6:
                raise ValueError(f'Trial/index coordinates differ from schedule: {run}')
        if (int(trial['episode_steps']) != int(entry['steps'])
                or any(trial[key] != entry[key] for key in ('success', 'terminated', 'truncated', 'termination_reason'))):
            raise ValueError(f'Trial/index outcome mismatch: {run}')
        result.append(dict(run=run, evaluation=run.name, policy_label=policy_label,
            method=method, training_seed=seed, task_id=summary['task_id'],
            grid_index=pair[0], round_index=pair[1], x=expected['x'], y=expected['y'],
            checkpoint_sha256=summary['checkpoint_sha256'], scene_hash=summary['scene_hash'],
            scene_signature=signature, expected_steps=int(entry['steps']),
            expected_success=int(entry['success']), trajectory_sha256=entry['sha256'],
            source_hashes=hashes, browser_recording=True,
            selection_note='recorded ' + ('SUCCESS' if entry['success'] == '1' else 'FAILURE')))
    if sum(int(e['steps']) for e in entries) != manifest['frames']:
        raise ValueError(f'Trajectory total frame count mismatch: {run}')
    return result


def build_catalog(root, *, runs=None, batch=None, policies=None, training_seeds=None,
                  grid_indices=None):
    """Discover complete recordings; a catalog shares one validated scene family."""
    if grid_indices is not None and (not grid_indices or len(set(grid_indices)) != len(grid_indices)):
        raise ValueError('Select unique grid indices')
    candidates = ([Path(p).expanduser().resolve() for p in runs] if runs else
                  [p.parent for p in Path(root).expanduser().glob('*/*/summary.json')])
    candidates = sorted(set(candidates), key=lambda p: (-(p / 'summary.json').stat().st_mtime, str(p)))
    selected, skipped, matched_policies, matched_seeds = [], [], set(), set()
    for run in candidates:
        if batch is not None and not run.name.startswith(batch):
            continue
        try:
            s = read_json(run / 'summary.json')
            method = METHODS.get(s.get('spec', {}).get('policy_variant'), s['task_id'])
            if s.get('spec', {}).get('modality') != 'VTP':
                method = s['task_id']
            if policies is not None and method not in policies and s['task_id'] not in policies:
                continue
            if training_seeds is not None and s.get('training_seed') not in training_seeds:
                continue
            if not (run / 'trajectories/manifest.json').exists():
                raise ValueError('No trajectory recording')
            items = run_items(run)
            if grid_indices is not None:
                items = [v for v in items if v['grid_index'] in grid_indices]
            if not items:
                raise ValueError('No requested positions in this recording')
            selected.append(items)
            matched_policies.update(p for p in policies or [] if p in (method, s['task_id']))
            matched_seeds.add(s.get('training_seed'))
        except (KeyError, OSError, ValueError, TypeError) as exc:
            if runs:
                raise ValueError(f'Cannot use requested recording {run}: {exc}') from exc
            skipped.append(f'{run.name}: {exc}')
    if not selected:
        raise ValueError('No complete matching recorded evaluations; check root/batch/policy/seed/grid filters')
    if policies is not None and set(policies) - matched_policies:
        raise ValueError(f'Policies without matching recordings: {sorted(set(policies)-matched_policies)}')
    if training_seeds is not None and set(training_seeds) - matched_seeds:
        raise ValueError(f'Training seeds without matching recordings: {sorted(set(training_seeds)-matched_seeds)}')
    if policies:
        def policy_order(items):
            return min(i for i, p in enumerate(policies) if p in (items[0]['method'], items[0]['task_id']))
        selected.sort(key=policy_order)
    signature = selected[0][0]['scene_signature']
    playlist = []
    for items in selected:
        if items[0]['scene_signature'] != signature:
            if runs:
                raise ValueError('Requested recordings cannot share one scene/camera/control timeline')
            skipped.append(f"{items[0]['run'].name}: incompatible scene/control protocol; open separately with --runs")
            continue
        playlist.extend(items)
    if grid_indices is not None and set(grid_indices) - {v['grid_index'] for v in playlist}:
        raise ValueError('Some requested grid indices have no compatible recordings')
    if policies is not None and any(not any(p in (v['method'], v['task_id']) for v in playlist) for p in policies):
        raise ValueError('Some requested policies have no compatible scene; open them separately with --runs')
    if training_seeds is not None and set(training_seeds) - {v['training_seed'] for v in playlist}:
        raise ValueError('Some requested seeds have no compatible scene; open them separately with --runs')
    # No outcome filtering: successes and failures are both browsable.
    return playlist, skipped


class RecordingCatalog:
    """Pure selection model; GUI switches preserve the requested grid when available."""
    def __init__(self, items):
        if not items:
            raise ValueError('Empty recording catalog')
        self.items = items
        self.policies = list(dict.fromkeys(v['policy_label'] for v in items))
        self._runs, self._indices = {}, {}
        for i, item in enumerate(items):
            policy, run = item['policy_label'], item['run']
            if run not in self._runs.setdefault(policy, []):
                self._runs[policy].append(run)
            self._indices.setdefault(run, []).append(i)

    def runs(self, policy):
        return self._runs[policy]

    def positions(self, index):
        return sorted({self.items[i]['grid_index'] for i in self._indices[self.items[index]['run']]})

    def recording_count(self, run):
        return len(self._indices[run])

    def select(self, current, *, policy=None, run=None, grid=None):
        item = self.items[current]
        policy = policy or item['policy_label']
        runs = self.runs(policy)
        if run is not None and run not in runs:
            raise ValueError('Evaluation does not belong to the selected policy')
        run = run or (item['run'] if item['run'] in runs else runs[0])
        target = item['grid_index'] if grid is None else grid
        choices = [i for i in self._indices[run] if self.items[i]['grid_index'] == target]
        if not choices:
            raise ValueError(f'grid {target} is unavailable in {run.name}; choose an available position')
        return next((i for i in choices if self.items[i]['round_index'] == item['round_index']), choices[0])

    def adjacent_position(self, current, delta):
        positions = self.positions(current)
        old = self.items[current]['grid_index']
        return self.select(current, grid=positions[(bisect_left(positions, old) + delta) % len(positions)])


class LazyRecordings:
    """Only a few selected NPZs in RAM, even for tens of thousands of trials."""
    def __init__(self, catalog, loader, compatible, capacity=4):
        if capacity < 1:
            raise ValueError('Cache capacity must be positive')
        self.catalog, self.loader, self.compatible = catalog, loader, compatible
        self.capacity, self.cache, self.reference = capacity, OrderedDict(), None

    def __len__(self):
        return len(self.catalog.items)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        trace = self.loader(self.catalog.items[index])
        if self.reference is None:
            self.reference = {k: trace[k] for k in ('dt', 'metadata', 'item')}
        else:
            self.compatible([self.reference, trace])
        self.cache[index] = trace
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return trace
