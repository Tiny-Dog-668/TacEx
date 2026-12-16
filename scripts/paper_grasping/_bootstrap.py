"""Local extension path setup; safe to import before starting Isaac Sim."""

from pathlib import Path
import sys
import importlib
import types

REPO = Path(__file__).resolve().parents[2]
for name in ("tacex_tasks", "tacex", "tacex_assets", "tacex_uipc"):
    sys.path.insert(0, str(REPO / "source" / name))


def offline_module(name):
    """Load pure paper utilities without executing the Isaac-dependent parent package."""
    namespace = "paper_grasping_offline"
    if namespace not in sys.modules:
        package = types.ModuleType(namespace)
        package.__path__ = [str(REPO / "source/tacex_tasks/tacex_tasks/paper_grasping")]
        sys.modules[namespace] = package
    return importlib.import_module(f"{namespace}.{name}")


def configure_launcher(args):
    """Resolve actual sensor requirements before Isaac starts; default to no GUI."""
    protocol = offline_module("protocol")
    spec = protocol.ALL_TASKS.get(args.task)
    if spec is None:
        raise ValueError(f"Unknown paper task: {args.task}")
    if args.gui and args.headless:
        raise ValueError("--gui and --headless cannot be combined")
    args.headless = not args.gui
    execution = protocol.sensor_execution(spec.modality, spec.reward_version)
    args.enable_cameras = execution["vision"] or execution["touch"]
    # AppLauncher also reads environment variables; make explicit CLI choices win.
    import os
    os.environ["HEADLESS"] = str(int(args.headless))
    os.environ["ENABLE_CAMERAS"] = str(int(args.enable_cameras))
    if spec.reward_version == 1:
        print("[PAPER] Legacy v0 retains optical contact rewards; current wide/150-step tasks use v3.", flush=True)
    elif spec.reward_version == 2:
        print("[PAPER] Legacy v1 retains nonterminal height rewards; current wide/150-step tasks use v3.", flush=True)
    elif spec.reward_version == 3:
        print("[PAPER] Legacy v2 retains the original reset range and 200-step horizon; wide/150 uses v3.", flush=True)
