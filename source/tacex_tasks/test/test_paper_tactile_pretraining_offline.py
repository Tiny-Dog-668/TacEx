"""CPU integration tests for paired spatial pretraining. No Isaac or downloads."""

from argparse import Namespace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from skrl.utils.spaces.torch import flatten_tensorized_space

import test_paper_visual_pretraining_offline as visual
from training_dashboard.catalog import Catalog

base = visual.base
runtime = visual.runtime
data = base.bootstrap.offline_module('tactile_pretraining.data')
model = base.bootstrap.offline_module('tactile_pretraining.model')
artifact = base.bootstrap.offline_module('tactile_pretraining.artifact')
training = base.bootstrap.offline_module('tactile_pretraining.training')
art = base.artifacts
VARIANTS = ('vtp_visual_pretrained_spatial', 'vtp_dual_pretrained_spatial', 'vtp_dual_pretrained')


def test_exact_schedule_and_spatial_groups():
    trials = data.schedule(1000, list(data.OBJECT_WEIGHTS), 42)
    assert trials == data.schedule(1000, list(data.OBJECT_WEIGHTS), 42)
    for obj, n in zip(data.OBJECT_WEIGHTS, [300, 300, 400]):
        rows = [r for r in trials if r['object_name'] == obj]
        assert len(rows) == n
        assert [sum(r['strategy'] == k for r in rows) for k in data.STRATEGIES] == [
            n*p//100 for p in (15, 25, 40, 20)]
    grid = {(round(x, 8), round(y, 8)) for _, x, y in base.protocol.evaluation_grid()}
    assert not grid.intersection((round(r['x'], 8), round(r['y'], 8)) for r in trials)


def test_events_geometry_and_masked_center():
    rng = np.random.default_rng(42)
    area = np.r_[np.zeros(8), np.ones(10), np.zeros(5)]
    ids = data.selected_steps(area, area, rng, .01)
    assert set(range(5, 12)) | set(range(15, 22)) <= set(ids)
    assert len(set(ids)) == len(ids)
    assert len(data.selected_steps(np.zeros(20), np.zeros(20), rng, .01)) == 2
    masks = np.zeros((3, 96, 128), bool)
    masks[0, 0, -1] = True
    masks[1, :8, :8] = True
    a, c, m = data.targets(masks)
    np.testing.assert_allclose(c[[0, 2]], [[1, -1], [0, 0]])
    assert m[1, 0] == 1 and m[1].sum() == 1 and a[1] == 1/192
    outputs = model.TouchModel()(torch.zeros(2, 3, 96, 128))
    batch = {k: torch.zeros_like(tensor) for k, tensor in outputs.items()}
    batch['height_mm'] = torch.ones(2, 1)
    loss, _ = model.loss_and_metrics(outputs, batch, [1]*4)
    batch['center'].fill_(1)
    other, _ = model.loss_and_metrics(outputs, batch, [1]*4)
    assert torch.isfinite(loss) and loss.item() == other.item()


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('touch')
    root = tmp/'logs/paper_grasping'
    vision = root/'visual_pretraining/Cuboid/training/test'
    vision.parent.mkdir(parents=True)
    scene = visual.dataset_fixture(tmp/'original')
    visual.training.train(visual.train_args(tmp/'original', vision))
    rgb = np.zeros((4, 3, 96, 128), np.float32)
    mask = np.zeros((4, 96, 128), bool)
    mask[0, 4:20, 15:47] = True
    rgb[0, 0] = mask[0]
    frame = (rgb, np.packbits(mask.reshape(4, -1), axis=1),
             np.array([1., 0., 0., 0.]), mask.mean((1, 2)))
    samples = tmp/'data'
    samples.mkdir()
    trials = data.schedule(10, ['Cuboid'], 42)
    episodes = []
    with (samples/'Cuboid.bin').open('wb') as stream:
        for trial in trials:
            rows = data.episode_rows([frame]*3, trial, [2]*4, 42, .01, 40)
            episodes.append(dict(trial, offset=stream.tell()//data.ROW.itemsize,
                sensor_contacts=np.bincount(rows['sensor'][rows['area'] > 0], minlength=4).tolist(),
                contacts=int((rows['area'] > 0).sum()), sensor_counts=np.bincount(rows['sensor']).tolist()))
            rows.tofile(stream)
    source = dict(visual=str(vision/'encoders.pt'), scene_hash=scene['scene_hash'],
                  vision_hash=json.loads((vision/'encoders.json').read_text())['vision_state_hash'],
                  sha256=art.file_hash(samples/'Cuboid.bin'))
    meta = dict(kind=data.DATASET, sources={'Cuboid': source}, test_only=True, schedule=trials,
                code=art.code_identity(), seed=42)
    data.finalize(samples, meta, episodes)
    args = Namespace(output=tmp/'train', dataset=samples, epochs=2, batch_size=8, seed=42, threads=2,
                     lr=.0003, weight_decay=.0001, patience=10, weights=[.5, 2., 1., 2.], device='cpu', resume=None)
    run = training.train(args)
    args.resume = run/'last.pt'
    training.train(args)
    exported = training.export(run, root/'tactile_pretraining/exports/test')
    args.output, args.pool, args.resume = tmp/'train_1x1', '1x1', None
    global_run = training.train(args)
    args.resume, args.pool = global_run/'last.pt', None
    training.train(args)
    args.pool = '4x4'
    with pytest.raises(ValueError, match='pooling mismatch'):
        training.train(args)
    with pytest.raises(ValueError, match='pooling mismatch'):
        training.export(global_run, tmp/'bad_export', pool='4x4')
    pooled = training.export(global_run, root/'tactile_pretraining/exports_1x1/test')
    return tmp, scene, [vision/'encoders.pt', exported/'Cuboid/encoders.pt', pooled/'Cuboid/encoders.pt']


def test_dashboard_excludes_smoke_and_requires_paired_visual(trained):
    tmp, scene, paths = trained
    cat = Catalog(base.REPO)
    cat.repo = tmp
    predictor = tmp/'predictor.pt'
    predictor.touch()
    cat._predictor = lambda _: str(predictor)
    tasks = [next(k for k, spec in cat.tasks.items() if spec.policy_variant == v and spec.object_name == 'Cuboid')
             for v in VARIANTS]
    assert cat.defaults(tasks[0])['encoder_artifact'] == str(paths[0])
    assert not cat.defaults(tasks[1])['artifacts_ready']
    assert not cat.defaults(tasks[2])['artifacts_ready']
    with pytest.raises(ValueError):
        cat.validate(cat.defaults(tasks[1]))
    # Simulate a complete production sidecar in an isolated catalog.
    sidecar = paths[1].with_suffix('.json')
    marker = paths[1].parents[1]/'complete.json'
    art.write_json(marker, dict(objects=list(data.OBJECT_WEIGHTS), test_only=False))
    meta = json.loads(sidecar.read_text())
    art.write_json(sidecar, dict(meta, test_only=False))
    assert cat.defaults(tasks[1])['encoder_artifact'] == str(paths[1])
    assert not cat.defaults(tasks[2])['artifacts_ready']
    global_meta = json.loads(paths[2].with_suffix('.json').read_text())
    art.write_json(paths[2].parents[1]/'complete.json',
                   dict(objects=list(data.OBJECT_WEIGHTS), pool_size=1, test_only=False))
    art.write_json(paths[2].with_suffix('.json'), dict(global_meta, test_only=False))
    assert cat.defaults(tasks[2])['encoder_artifact'] == str(paths[2])
    assert cat.validate(cat.defaults(tasks[2]))['encoder_artifact'] == str(paths[2])
    with pytest.raises(ValueError):
        cat.validate(dict(cat.defaults(tasks[2]), artifact_mode='explicit', encoder_artifact=str(paths[1])))
    art.write_json(sidecar, dict(meta, test_only=False, vision_state_hash='wrong'))
    assert not cat.defaults(tasks[1])['artifacts_ready']


def test_b1_b2_same_initialization_different_frozen_features(trained):
    _, scene, paths = trained
    branch = lambda p, mode: artifact.spatial_encoders(p, 'Cuboid', scene['scene_hash'], mode)
    a, b = branch(paths[0], 'visual'), branch(paths[1], 'dual')
    assert art.state_hash(a.vision.state_dict()) == art.state_hash(b.vision.state_dict())
    assert a.spatial_tactile['state_hash'] == b.spatial_tactile['initial_hash'] != b.spatial_tactile['state_hash']
    for enc in (a, b):
        assert not any(p.requires_grad for p in enc.parameters())
        assert enc.tactile[-2].in_features == 2048
        assert enc.tactile(torch.zeros(4, 3, 96, 128)).shape == (4, 256)
        values = torch.zeros(2, 128, 12, 16)
        values[0, :, :, :4] = values[1, :, :, -4:] = 1
        assert not torch.equal(*enc.tactile[6](values).unbind())
    with pytest.raises(ValueError):
        branch(paths[1], 'visual')
    with pytest.raises(ValueError):
        branch(paths[0], 'dual')
    with pytest.raises(ValueError):
        visual.artifact.load_pretrained_metadata(paths[1], 'Cuboid')
    with pytest.raises(ValueError):
        artifact.spatial_encoders(paths[1], 'Cube', scene['scene_hash'], 'dual')


def test_global_pair_and_pool_isolation(trained):
    _, scene, paths = trained
    a1 = visual.visual.encoders.SelectiveEncoders('VTP', artifact=paths[0])
    a2 = artifact.spatial_encoders(paths[2], 'Cuboid', scene['scene_hash'], 'dual', pool_size=1)
    b2 = artifact.spatial_encoders(paths[1], 'Cuboid', scene['scene_hash'], 'dual')
    assert a2.spatial_tactile['dataset_sha256'] == b2.spatial_tactile['dataset_sha256']
    assert art.state_hash(a1.vision.state_dict()) == art.state_hash(a2.vision.state_dict())
    assert art.state_hash(a1.tactile.state_dict()) == a2.spatial_tactile['initial_hash']
    assert a2.spatial_tactile['initial_hash'] != a2.spatial_tactile['state_hash']
    assert repr(a1.tactile) == repr(a2.tactile)
    assert a2.tactile[-2].in_features == 128 and a2.tactile[6].output_size == (1, 1)
    assert not a2.training and not any(p.requires_grad for p in a2.parameters())
    assert a2.tactile(torch.zeros(4, 3, 96, 128)).shape == (4, 256)
    for path, size in [(paths[0], 1), (paths[2], 4), (paths[1], 1)]:
        with pytest.raises(ValueError):
            artifact.spatial_encoders(path, 'Cuboid', scene['scene_hash'], 'dual', pool_size=size)
    with pytest.raises(ValueError):
        visual.artifact.load_pretrained_metadata(paths[2], 'Cuboid')
    with pytest.raises(ValueError):
        visual.visual.encoders.SelectiveEncoders('VTP', artifact=paths[2])
    with pytest.raises(ValueError):
        model.spatial_cnn(2)
    assert training.resolve_pool(None, {}) == 4
    assert training.resolve_pool(None, {'pool_size': 1}) == 1


@pytest.mark.parametrize('index', [0, 1, 2])
def test_ppo_and_restore(trained, index, tmp_path):
    _, scene, paths = trained
    variant = VARIANTS[index]
    mode = ('visual', 'dual', 'dual')[index]
    pool = getattr(visual.visual.methods.get_method(variant), 'TACTILE_POOL', 4)
    spec = base.protocol.TaskSpec('Cuboid', 'VTP', 'Downsample32', 4, variant)
    dims = base.protocol.observation_dims('VTP', 4, variant)
    assert sum(dims.values()) == 10549
    enc = artifact.spatial_encoders(paths[index], 'Cuboid', scene['scene_hash'], mode, pool_size=pool)
    before = art.state_hash(enc.state_dict())
    cfg = runtime.agent_configuration('VTP', variant)
    assert cfg['agent'] == runtime.agent_configuration('VTP', 'vtp_visual_pretrained')['agent']
    cfg['agent'].update(rollouts=4, mini_batches=1, learning_epochs=1)
    cfg['agent']['experiment'].update(write_interval=0, checkpoint_interval=0)
    predictor = tmp_path/'predictor.pt'
    predictor.touch()
    env_cfg = visual.visual.SavedConfig(task_id=spec.task_id, policy_variant=variant, modality='VTP',
        reward_version=4, seed=42, scene=SimpleNamespace(num_envs=2), sim=SimpleNamespace(device='cpu'),
        encoder_artifact=str(paths[index]), occlusion_predictor=str(predictor), evaluation=False)
    env = SimpleNamespace(cfg=env_cfg, encoders=enc, scene_hash=scene['scene_hash'],
                          scene_identity=scene['scene'], perception_execution={})
    manifest = runtime.save_run(env, cfg, tmp_path, ['test'], 4)
    space, action = base.spaces(dims)
    wrapped = SimpleNamespace(observation_space=space, action_space=action, device='cpu',
                              num_agents=1, num_envs=2, unwrapped=env)
    agent = runtime.build_agent(wrapped, cfg, training=True, manifest=manifest)
    agent.init(trainer_cfg={'timesteps': 4})
    assert agent.policy.mlp[0].in_features == 274
    for step in range(4):
        states = flatten_tensorized_space(base.sample_obs())
        with torch.no_grad():
            actions, _, _ = agent.act(states, step, 4)
            agent.record_transition(states, actions, torch.ones(2, 1), states,
                torch.zeros(2, 1, dtype=torch.bool), torch.zeros(2, 1, dtype=torch.bool), {}, step, 4)
    agent.set_mode('train')
    agent._update(3, 4)
    assert agent.optimizer.state and art.state_hash(enc.state_dict()) == before
    path = tmp_path/'checkpoints/agent_4.pt'
    path.parent.mkdir()
    agent.save(str(path))
    restored, _, saved = runtime.restored_cfg(spec.task_id, path, evaluation=True)
    assert saved['spatial_tactile'] == enc.spatial_tactile
    copy = artifact.spatial_encoders(restored.encoder_artifact, 'Cuboid', scene['scene_hash'], mode, pool_size=pool)
    assert art.state_hash(copy.state_dict()) == before
    with pytest.raises(ValueError):
        runtime.restored_cfg(spec.task_id.replace('Dual' if index else 'Visual', 'Visual' if index else 'Dual'), path)


def test_taxim_cpu_capture_is_aligned_and_does_not_change_rgb():
    import importlib
    import sys
    import types
    from unittest.mock import patch
    sim = types.ModuleType('paper_cpu_taxim')
    sim.__path__ = [str(base.REPO/'source/tacex/tacex/simulation_approaches/gpu_taxim/sim')]
    with patch.dict(sys.modules, {'paper_cpu_taxim': sim}):
        taxim = importlib.import_module('paper_cpu_taxim.taxim_torch')
        calib = base.REPO/'source/tacex_assets/tacex_assets/data/Sensors/GelSight_Mini/calibs/640x480'
        renderer = taxim.TaximTorch(calib, device='cpu')
        height = torch.full((2, 96, 128), 34.)
        height[1, 34:58, 66:90] = 25.
        depth = torch.tensor([0., 1.])
        original = renderer.render_direct(height, with_shadow=False, press_depth=depth)
        assert not hasattr(renderer, 'contact_mask')
        renderer.capture_contact_mask = True
        after = renderer.render_direct(height, with_shadow=False, press_depth=depth)
        torch.testing.assert_close(after, original, atol=0, rtol=0)
        mask = renderer.contact_mask
        assert mask.shape == (2, 96, 128) and not mask[0].any() and mask[1].any()
        assert not mask[1, :, :66].any() and not mask[1, :34].any()
        renderer.render_direct(height, with_shadow=False, press_depth=torch.zeros_like(depth))
        assert not renderer.contact_mask.any()
