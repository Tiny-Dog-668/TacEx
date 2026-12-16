"""Audit the exact in-progress evaluation source saved by the NoGRU run; CPU only."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import torch
import yaml

import test_paper_grasping_offline as base
from test_paper_evaluation_performance_offline import BACKEND, load_taxim

compatibility = base.bootstrap.offline_module('compatibility')
FIXTURE = Path(__file__).parent / 'fixtures/paper_nogru_source_audit.json'
TASK = 'TacEx-Paper-VTP-NoGRU-Downsample32-Drawer-Occlusion-Cuboid-v3'
RUN = base.REPO / 'logs/paper_grasping/training' / TASK / '2026-11-30_10-16-27_874622'


def historical_sources():
    restored = {}
    for file, audit in json.loads(FIXTURE.read_text()).items():
        source = (base.REPO / file).read_text()
        assert hashlib.sha256(source.encode()).hexdigest() == audit['current_sha256']
        for hunk in audit['reverse_hunks']:
            assert source.count(hunk['current']) == 1
            source = source.replace(hunk['current'], hunk['historical'], 1)
        assert hashlib.sha256(source.encode()).hexdigest() == audit['historical_sha256']
        assert compatibility.DURING_EVALUATION_PERFORMANCE[file] == audit['historical_sha256']
        restored[file] = source
    return restored


class NoGRUSourceTests(unittest.TestCase):
    def test_reconstructed_source_hashes_and_environment_training_methods(self):
        restored = historical_sources()
        path = 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py'
        methods = lambda source: {n.name: ast.dump(n, include_attributes=False)
                                 for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)}
        old, current = methods(restored[path]), methods((base.REPO / path).read_text())
        self.assertEqual(set(old), set(current))
        self.assertEqual({k:v for k,v in old.items() if k != '_rgb'},
                         {k:v for k,v in current.items() if k != '_rgb'})
        # No runtime changes accompany this compatibility-only registry fix.
        self.assertEqual({k:v for k,v in base.artifacts.code_identity()['files'].items()
                          if k != compatibility.SELF_PATH}, compatibility.AFTER_MULTI_OBJECT_REGISTRATION)

    def test_rgb_and_disabled_taxim_cache_preserve_training_values(self):
        restored = historical_sources()
        path = 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py'
        functions = []
        for source in [restored[path], (base.REPO / path).read_text()]:
            fn = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == '_rgb')
            namespace = dict(torch=torch, F=torch.nn.functional)
            exec(compile(ast.Module(body=[fn], type_ignores=[]), 'audited_rgb', 'exec'), namespace)
            functions.append(namespace['_rgb'])
        owner = types.SimpleNamespace(device='cpu')
        for dtype in [torch.uint8, torch.float32]:
            image = torch.randint(0, 255, (2, 12, 16, 4)).to(dtype)
            if dtype == torch.float32:
                image /= 255.
            for size in [(12, 16), (8, 8)]:
                self.assertTrue(torch.equal(functions[0](owner, image, *size), functions[1](owner, image, *size)))
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'taxim_torch.py'
            file.write_text(restored['source/tacex/tacex/simulation_approaches/gpu_taxim/sim/taxim_torch.py'])
            package = types.ModuleType('nogru_historical_taxim'); package.__path__ = [str(BACKEND / 'sim')]
            sys.modules[package.__name__] = package
            spec = importlib.util.spec_from_file_location(package.__name__ + '.taxim_torch', file)
            old = importlib.util.module_from_spec(spec); sys.modules[spec.name] = old; spec.loader.exec_module(old)
            backends = []
            for module in [old, load_taxim()]:
                backend = module.TaximTorch.__new__(module.TaximTorch)
                torch.nn.Module.__init__(backend); backend.enable_invariant_cache(False); backends.append(backend)
            image = torch.rand(1, 3, 32, 48)
            for sigma in [(0.8, 1.3), (1., 1.)]:
                results = [backend._TaximTorch__gaussian_blur(image, sigma) for backend in backends]
                self.assertTrue(torch.equal(*results))

    def test_exact_history_and_previous_registry_accepted_but_drift_rejected(self):
        current = base.artifacts.code_identity()['files']
        for previous in [compatibility.DURING_EVALUATION_PERFORMANCE, compatibility.BEFORE_NOGRU_SOURCE_FIX]:
            self.assertTrue(compatibility.equivalent_p_optimization(previous, current))
            for file in [compatibility.SELF_PATH,
                         'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py',
                         'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_nogru/actor.py',
                         'source/tacex/tacex/simulation_approaches/gpu_taxim/sim/taxim_torch.py']:
                changed = dict(previous); changed[file] = 'unregistered'
                self.assertFalse(compatibility.equivalent_p_optimization(changed, current))
            changed = dict(previous); changed['unknown.py'] = 'unregistered'
            self.assertFalse(compatibility.equivalent_p_optimization(changed, current))
            future = dict(current); future['source/tacex_tasks/tacex_tasks/paper_grasping/scene.py'] = 'unregistered'
            self.assertFalse(compatibility.equivalent_p_optimization(previous, future))

    @unittest.skipUnless((RUN / 'checkpoints/agent_200000.pt').is_file(), 'Local saved NoGRU run is not available')
    def test_real_nogru_checkpoint_artifacts_and_actor_load_strictly(self):
        checkpoint = RUN / 'checkpoints/agent_200000.pt'
        _, manifest = base.artifacts.load_run(checkpoint, TASK)
        self.assertEqual(manifest['code']['files'], compatibility.DURING_EVALUATION_PERFORMANCE)
        dims = base.protocol.observation_dims('VTP', 4, 'vtp_nogru')
        saved = json.loads((RUN / 'params/env.json').read_text())
        self.assertEqual(saved['observation_space'], dims)
        self.assertEqual((sum(dims.values()), saved['action_space']), (1333, 5))
        settings = yaml.safe_load((RUN / 'params/agent.yaml').read_text())
        actor = base.models.make_actor(*base.spaces(dims), 'cpu', settings['models']['policy'])
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
        self.assertEqual(int(payload['paper_manifest']['completed_steps']), 200000)
        actor.load_state_dict(payload['policy'], strict=True)
        actor.eval()
        with torch.inference_mode():
            mean, _, _ = actor.compute({'states': base.sample_obs(dims=dims)})
        self.assertEqual(mean.shape, (2, 5)); self.assertTrue(torch.isfinite(mean).all())
        with self.assertRaisesRegex(ValueError, 'task/version mismatch'):
            base.artifacts.load_run(checkpoint, TASK.replace('Cuboid', 'Cube'))


if __name__ == '__main__':
    unittest.main()
