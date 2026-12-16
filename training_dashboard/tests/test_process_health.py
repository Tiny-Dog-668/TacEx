"""CPU-only regressions for failed simulators and Cylinder GPU reservations."""
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from training_dashboard.metrics import fatal_gpu_error
from training_dashboard.tests.test_dashboard import manager, TASK

CYLINDER = TASK.replace("Cuboid", "Cylinder")
FAULT = "[Error] [omni.physx.plugin] PhysX error: Synchronizing GPU Narrowphase failed! 700"


@pytest.mark.parametrize("message", [
    FAULT,
    "PhysX error: GPU convexCoreConvexNphase_Kernel fail to launch!!",
    "PhysX error: GPU prepareLostFoundPairs_Stage1 fail to launch kernel!!",
    "Cuda context manager error, simulation will be stopped",
    "CUDA error 700: cudaErrorIllegalAddress - an illegal memory access was encountered",
    "torch.OutOfMemoryError: CUDA out of memory.",
])
def test_fatal_gpu_diagnostics(message):
    assert fatal_gpu_error("progress\r" + message + "\n")


@pytest.mark.parametrize("message", [
    "[Warning] DLSS increasing input dimensions",
    "[Warning] invalid inertia tensor, small sphere approximated inertia was used",
    "[PAPER] step=700/200000 success=0.0000",
    "[Error] unrelated optional UI extension",
    "",
])
def test_normal_logs_do_not_kill_training(message):
    assert fatal_gpu_error(message) is None


def ignored_signal_child():
    child = subprocess.Popen([sys.executable, "-u", "-c",
        "import signal,time;signal.signal(signal.SIGINT,signal.SIG_IGN);"
        "signal.signal(signal.SIGTERM,signal.SIG_IGN);print('ready',flush=True);time.sleep(30)"],
        start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert child.stdout.readline() == b"ready\n"
    return child


def test_fatal_process_is_failed_after_kill_and_blocks_next_job(manager, tmp_path):
    child = ignored_signal_child()
    log = tmp_path / "crashed.log"
    log.write_text(FAULT)
    manager.launcher = lambda j: (child, str(log))
    first, second = manager.add({}), manager.add({})
    manager.queue(True)
    try:
        manager.tick()
        manager.tick()
        job = manager.get(first["id"])
        assert job["status"] == "stop_requested" and job["gpu_failure"]
        assert manager.setting("paused") and child.poll() is None
        job["stop_requested_at"] = time.time() - 6
        manager.save(job)
        manager.tick()
        child.wait(timeout=2)
        manager.tick()
        assert manager.get(first["id"])["status"] == "failed"
        assert "700" in manager.get(first["id"])["error"]
        assert manager.get(second["id"])["status"] == "queued"
        assert not manager.futures  # Never verify or accept a checkpoint after a GPU fault.
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=2)


@pytest.mark.parametrize("force", [False, True])
def test_user_stop_can_end_an_unresponsive_owned_process(manager, tmp_path, force):
    child = ignored_signal_child()
    manager.launcher = lambda j: (child, str(tmp_path / "normal.log"))
    first = manager.add({})
    manager.queue(True)
    try:
        manager.tick()
        manager.action(first["id"], "terminate" if force else "stop")
        if not force:
            assert child.poll() is None
            job = manager.get(first["id"])
            job["stop_requested_at"] = time.time() - 31
            manager.save(job)
            manager.tick()
        child.wait(timeout=2)
        manager.tick()
        assert manager.get(first["id"])["status"] == "stopped"
        assert manager.setting("paused")
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=2)


def test_monitor_only_fault_does_not_signal_external_process(manager, tmp_path, monkeypatch):
    log = tmp_path / "external.log"
    log.write_text(FAULT)
    job = manager.add({})
    job.update(managed=False, status="running", log_path=str(log), metrics={})
    monkeypatch.setattr(os, "killpg", lambda *args: pytest.fail("external process signaled"))
    manager._process_health(job, True)
    assert job["status"] == "running" and "700" in job["error"]
    assert manager.setting("paused")


def test_owned_signals_reject_reused_pid_and_shared_group(manager, monkeypatch):
    import training_dashboard.manager as module
    job = dict(pid=123, process_created=1)
    monkeypatch.setattr(os, "killpg", lambda *args: pytest.fail("unrelated process signaled"))
    monkeypatch.setattr(module, "identity_alive", lambda *args: False)
    manager._signal_owned(job, signal.SIGKILL)
    monkeypatch.setattr(module, "identity_alive", lambda *args: True)
    monkeypatch.setattr(os, "getpgid", lambda pid: 456)
    manager._signal_owned(job, signal.SIGKILL)


def register_objects(manager):
    manager.catalog.tasks = {TASK: SimpleNamespace(object_name="Cuboid"),
                             CYLINDER: SimpleNamespace(object_name="Cylinder")}


def test_cylinder_waits_for_gpu_and_blocks_other_training(manager):
    register_objects(manager)
    manager.set_parallelism(2)
    cylinder = dict(config=dict(task=CYLINDER))
    cube = dict(config=dict(task=TASK))
    assert manager.can_launch_training(cylinder, [])
    external_cube = dict(pid=123, process_created=1, argv=["--task", TASK])
    external_cylinder = dict(pid=456, process_created=2, argv=["--task", CYLINDER])
    assert not manager.can_launch_training(cylinder, [external_cube])
    assert not manager.can_launch_training(cube, [external_cylinder])
    assert not manager.can_launch_training(cylinder, [external_cylinder])
    assert manager.can_launch_training(cube, [external_cube])
    saved = manager.add({})
    saved.update(status="verifying", config=dict(task=CYLINDER))
    manager.save(saved)
    assert not manager.can_launch_training(cube, [])
    assert manager.state()["effective_max_parallel"] == 1


def test_fatal_log_never_accepted_even_if_process_exited_successfully(manager, tmp_path):
    log = tmp_path / "false-success.log"
    log.write_text(FAULT)
    child = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    child.wait(timeout=2)
    manager.launcher = lambda j: (child, str(log))
    first = manager.add({})
    manager.queue(True)
    manager.tick()
    manager.tick()
    assert manager.get(first["id"])["status"] == "failed"
    assert not manager.futures
