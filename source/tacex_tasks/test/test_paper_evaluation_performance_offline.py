"""CPU-only equivalence checks; no Isaac imports, GPU or simulator startup."""

import ast
from copy import deepcopy
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
PACKAGE = REPO / "source/tacex_tasks/tacex_tasks/paper_grasping"
BACKEND = REPO / "source/tacex/tacex/simulation_approaches/gpu_taxim"
spec = importlib.util.spec_from_file_location("eval_performance_bootstrap", REPO / "scripts/paper_grasping/_bootstrap.py")
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)
performance = bootstrap.offline_module("evaluation_performance")
artifacts = bootstrap.offline_module("artifacts")
torch.set_num_threads(2)


def load_taxim():
    # Import the actual pure numerical backend without tacex/Isaac package init.
    namespace = "evaluation_test_taxim"
    module = types.ModuleType(namespace)
    module.__path__ = [str(BACKEND / "sim")]
    sys.modules[namespace] = module
    return importlib.import_module(namespace + ".taxim_torch")


def simulator_class():
    tree = ast.parse((BACKEND / "taxim_sim.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    cls.bases = []
    namespace = {"torch": torch}
    # Other methods' imports/annotations are irrelevant to these real methods.
    chosen = {"enable_evaluation_cache", "reset_optical_simulation", "reset", "optical_simulation"}
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in chosen]
    namespace["F"] = types.SimpleNamespace(resize=None)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "taxim_reset_methods", "exec"), namespace)
    return namespace["TaximSimulator"]


class EvaluationPerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.taxim = load_taxim()

    def test_cached_fft_is_bitwise_equal_for_rectangular_kernels_and_batches(self):
        backend = self.taxim.TaximTorch.__new__(self.taxim.TaximTorch)
        torch.nn.Module.__init__(backend)
        blur = backend._TaximTorch__gaussian_blur
        generator = torch.Generator().manual_seed(9)
        for dtype in (torch.float32, torch.float64):
            for shape, sigma in (((1, 3, 32, 48), (0.8, 1.3)), ((1, 1, 40, 36), (1., 1.))):
                image = torch.rand(shape, generator=generator, dtype=dtype)
                backend.enable_invariant_cache(False)
                expected = blur(image, sigma)
                backend.enable_invariant_cache()
                self.assertTrue(torch.equal(expected, blur(image, sigma)))
                with patch.object(backend, "_TaximTorch__get_gaussian_kernel2d", side_effect=AssertionError("cache miss")):
                    self.assertTrue(torch.equal(expected, blur(image, sigma)))
                self.assertEqual(len(backend._evaluation_blur_cache), 1)
                # Batch count is not part of a 2-D kernel FFT's shape.
                tiled = image.repeat(1, 2, 1, 1)
                self.assertTrue(torch.equal(expected.repeat(1, 2, 1, 1), blur(tiled, sigma)))

    def test_fft_cache_is_bounded_and_disable_releases_it(self):
        backend = self.taxim.TaximTorch.__new__(self.taxim.TaximTorch)
        torch.nn.Module.__init__(backend)
        backend.enable_invariant_cache()
        for width in range(24, 59):
            backend._TaximTorch__gaussian_blur(torch.ones(1, 1, 24, width), (0.8, 1.))
        self.assertEqual(len(backend._evaluation_blur_cache), 32)
        backend.enable_invariant_cache(False)
        self.assertIsNone(backend._evaluation_blur_cache)

    def test_real_taxim_images_and_partial_reset_cache_match(self):
        self.check_real_taxim_images("cpu")

    @unittest.skipUnless(os.environ.get("TACEX_TEST_TAXIM_DEVICE"), "GPU comparison is explicitly user-run")
    def test_selected_device_taxim_images_and_partial_reset_cache_match(self):
        self.check_real_taxim_images(os.environ["TACEX_TEST_TAXIM_DEVICE"])

    def check_real_taxim_images(self, device):
        calib = REPO / "source/tacex_assets/tacex_assets/data/Sensors/GelSight_Mini/calibs/640x480"
        backend = self.taxim.TaximTorch(calib_folder=calib, device=device)
        simulator = simulator_class()()
        simulator.cfg = types.SimpleNamespace(tactile_img_res=(128, 96), with_shadow=False)
        simulator._device, simulator._num_envs = device, 3
        simulator._taxim = backend
        simulator.background_img = torch.zeros(96, 128, 3, device=device)
        simulator.tactile_rgb_img = torch.zeros(3, 96, 128, 3, device=device)
        simulator._indentation_depth = torch.tensor([0., 0.2, 0.4], device=device)
        heights = (torch.rand(3, 96, 128, generator=torch.Generator().manual_seed(2)) * .3).to(device)
        simulator.sensor = types.SimpleNamespace(_data=types.SimpleNamespace(output={"height_map": heights}))
        expected = simulator.optical_simulation().clone()
        simulator.enable_evaluation_cache()
        self.assertTrue(torch.equal(expected, simulator.optical_simulation()))
        # First reset populates from the actual full batch. A different lane
        # then reuses it, including the exact zero-map image (not raw background).
        for ids in (torch.tensor([0]), torch.tensor([1, 2]), torch.tensor([0, 2])):
            heights[ids] = 0
            simulator.reset(ids)
            simulator.reset_optical_simulation(ids)
            cached = simulator.tactile_rgb_img.clone()
            self.assertTrue(torch.equal(cached, simulator.optical_simulation()))
        with patch.object(simulator, "optical_simulation", side_effect=AssertionError("full reset render")):
            simulator.reset(torch.tensor([1]))
            simulator.reset_optical_simulation(torch.tensor([1]))
        simulator.enable_evaluation_cache(False)
        with patch.object(simulator, "optical_simulation", return_value=expected) as render:
            self.assertIs(simulator.reset_optical_simulation(torch.tensor([0])), expected)
            render.assert_called_once()

    def test_terminal_snapshots_match_original_scalar_collection(self):
        base = types.SimpleNamespace(
            reset_buf=torch.tensor([True, True, False, True]),
            reset_terminated=torch.tensor([True, True, False, False]),
            reset_time_outs=torch.tensor([False, False, False, True]),
            episode_length_buf=torch.tensor([9, 150, 1, 150]),
            episode=types.SimpleNamespace(success=torch.tensor([True, False, False, False]),
                                          max_height=torch.tensor([.0948, .08, .06, .06])),
            _first_contact_step=torch.tensor([-1, 3, -1, -1]),
            _path_length=torch.tensor([.124123, 2.345678, .1, 0.], dtype=torch.float64),
            _last_collision=torch.tensor([False, True, False, False]),
            _trials=[{"trial_index": 0}, {"trial_index": 1}, None, None], terminal_success=True)
        # Read the original loop from the explicit reference branch, rather
        # than duplicating the optimized packing algorithm as its own oracle.
        tree = ast.parse((PACKAGE / "env.py").read_text())
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_get_rewards")
        branch = next(n for n in fn.body if isinstance(n, ast.If) and "_batch_evaluation_results" in ast.unparse(n.test))
        reference = deepcopy(base)
        reference._episode_count = reference._success_count = 0
        reference._completed = []
        exec(compile(ast.Module(body=branch.orelse, type_ignores=[]), "original_terminal_loop", "exec"), {"self": reference})
        count, successes, rows = performance.collect_evaluation_completions(base)
        self.assertEqual((count, successes, rows), (reference._episode_count, reference._success_count, reference._completed))
        base.reset_buf.zero_()
        self.assertEqual(performance.collect_evaluation_completions(base), (0, 0, []))

    def test_optimized_real_reward_loop_preserves_terminal_contract(self):
        spec = importlib.util.spec_from_file_location("eval_original_contract_tests", REPO / "source/tacex_tasks/test/test_paper_grasping_offline.py")
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        factory = original.environment_class_without_isaac

        def optimized_class():
            cls = factory()
            cls._batch_evaluation_results = True
            return cls

        selected = [original.TerminalRewardTests("test_actual_reward_four_modalities_same_frame_success_collision_and_timeout"),
                    original.TerminalRewardTests("test_actual_reward_no_early_success_then_one_thousand_on_fifth_step"),
                    original.TensorStateTests("test_terminal_frame_success_is_saved_before_reset"),
                    original.Wide150Tests("test_four_modalities_150th_frame_success_collision_and_timeout")]
        with patch.object(original, "environment_class_without_isaac", optimized_class):
            result = unittest.TestResult()
            unittest.TestSuite(selected).run(result)
        self.assertEqual(result.errors + result.failures, [])

    def test_identity_rgb_resize_preserves_values_validation_and_resampling(self):
        tree = ast.parse((PACKAGE / "env.py").read_text())
        fn = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_rgb")
        namespace = {"torch": torch, "F": torch.nn.functional}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "actual_rgb_method", "exec"), namespace)
        rgb = namespace["_rgb"]
        base = types.SimpleNamespace(device="cpu", _evaluation_optimizations=False)
        for dtype in (torch.uint8, torch.float32):
            image = torch.randint(0, 255, (2, 12, 16, 4), dtype=torch.uint8).to(dtype)
            for size in ((12, 16), (8, 8)):
                base._evaluation_optimizations = False
                expected = rgb(base, image, *size)
                base._evaluation_optimizations = True
                self.assertTrue(torch.equal(expected, rgb(base, image, *size)))
        with self.assertRaises(ValueError):
            rgb(base, torch.full((2, 12, 16, 3), float("nan")), 12, 16)
        with self.assertRaises(RuntimeError):
            rgb(base, None, 12, 16)

    def test_caches_are_evaluation_only_and_reference_can_disable_them(self):
        simulator = Mock()
        base = types.SimpleNamespace(cfg=types.SimpleNamespace(evaluation=False),
                                     gsmini_left=types.SimpleNamespace(optical_simulator=simulator))
        with self.assertRaises(ValueError):
            performance.configure_evaluation_performance(base)
        base.cfg.evaluation = True
        self.assertEqual(performance.configure_evaluation_performance(base)["taxim_cached_sensors"], ["left"])
        performance.configure_evaluation_performance(base, enabled=False)
        self.assertFalse(base._batch_evaluation_results)
        simulator.enable_evaluation_cache.assert_called_with(False)

    def test_ordinary_timer_never_synchronizes_cuda(self):
        with patch.object(torch.cuda, "synchronize", side_effect=AssertionError("extra CUDA sync")):
            timer = performance.EvaluationTimer("cuda", detailed=False)
            with timer.stage("policy"):
                pass
            report = timer.finish(10, [{"episode_steps": 12}], 2)
        self.assertEqual(report["useful_lane_fraction"], .6)
        self.assertFalse(report["synchronized_stage_timing"])

    def test_diagnostic_timers_restore_methods_and_preserve_results(self):
        class Simulation:
            def step(self, value):
                return value + 1
        sim = Simulation()
        base = types.SimpleNamespace(sim=sim, encoders=types.SimpleNamespace())
        timer = performance.EvaluationTimer("cpu", detailed=True)
        timer.instrument(base)
        self.assertEqual(sim.step(4), 5)
        self.assertEqual(timer.stages["simulation/step"]["calls"], 1)
        timer.close()
        self.assertNotIn("step", sim.__dict__)
        self.assertEqual(sim.step(4), 5)

    def test_exact_legacy_sources_load_but_backend_drift_is_rejected(self):
        base = REPO / "logs/paper_grasping/training/TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3"
        for directory in ("2026-11-14_17-06-22_123185", "2026-11-26_14-26-46_283235", "2026-11-30_01-25-23_086156"):
            manifest = base / directory / "params/manifest.json"
            if manifest.exists():
                artifacts.verify_code(json.loads(manifest.read_text())["code"])
        compatibility = bootstrap.offline_module("compatibility")
        previous = {"files": compatibility.BEFORE_EVALUATION_PERFORMANCE}
        artifacts.verify_code(previous)
        current = artifacts.code_identity()
        for path in ("source/tacex_tasks/tacex_tasks/paper_grasping/scene.py",
                     "source/tacex/tacex/gelsight_sensor.py"):
            changed = deepcopy(current)
            changed["files"][path] = "unregistered"
            with patch.object(artifacts, "code_identity", return_value=changed), self.assertRaises(ValueError):
                artifacts.verify_code(previous)


if __name__ == "__main__":
    unittest.main()
