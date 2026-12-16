"""Fast telemetry tests use command fixtures; no CUDA or simulation startup."""
import json
from http.server import ThreadingHTTPServer
import subprocess
import threading
from types import SimpleNamespace
from urllib.request import urlopen

import pytest

from training_dashboard.app import handler_for
from training_dashboard.gpu import GpuMonitor, parse_gpus, parse_processes

DEVICE = "0, Test GPU, GPU-a, 580.1, P2, 12000, 24576, 12000, 87, 47, 84, 266.35, 350, 70\n"
PROCESSES = "GPU-a, 123, /env/bin/python3.10, 11000\nGPU-b, 456, python, N/A\n"


def result(output="", code=0, error=""):
    return SimpleNamespace(stdout=output, returncode=code, stderr=error)


def test_multiple_devices_unknown_fields_and_csv_names():
    devices = parse_gpus(DEVICE + '1, "GPU, Second", GPU-b, 580.1, P8, N/A, 10000, 9999, [Not Supported], nan, -1, inf, N/A, N/A\n')
    assert devices[0]["memory_free_mib"] == 12000  # Driver-reported free, not total minus used.
    assert devices[0]["power_w"] == 266.35
    assert devices[1]["name"] == "GPU, Second"
    for key in ("memory_used_mib", "gpu_util_percent", "memory_util_percent", "temperature_c", "power_w"):
        assert devices[1][key] is None
    assert parse_processes(PROCESSES)[0]["name"] == "python3.10"
    assert parse_processes(PROCESSES)[1]["memory_used_mib"] is None
    json.dumps(devices, allow_nan=False)
    with pytest.raises(ValueError):
        parse_gpus("wrong, columns")


def test_sampling_joins_processes_by_uuid_and_snapshot_is_detached():
    calls = []

    def runner(argv, **kwargs):
        calls.append((argv, kwargs))
        return result(PROCESSES if "compute-apps" in argv[1] else DEVICE)

    monitor = GpuMonitor(runner=runner)
    assert monitor.snapshot()["status"] == "loading"
    monitor.sample()
    snapshot = monitor.snapshot()
    assert snapshot["status"] == "ok" and snapshot["updated_at"]
    assert [p["pid"] for p in snapshot["gpus"][0]["processes"]] == [123]
    snapshot["gpus"][0]["name"] = "changed"
    assert monitor.snapshot()["gpus"][0]["name"] == "Test GPU"
    for argv, kwargs in calls:
        assert argv[0] == "nvidia-smi" and "--format=csv,noheader,nounits" in argv
        assert kwargs["timeout"] == 2 and kwargs["env"]["LC_ALL"] == "C"
        assert "shell" not in kwargs


@pytest.mark.parametrize("failure,expected", [
    (FileNotFoundError(), "未找到"),
    (subprocess.TimeoutExpired("nvidia-smi", 2), "超时"),
    (RuntimeError("driver failure"), "driver failure"),
])
def test_error_preserves_last_valid_reading(failure, expected):
    monitor = GpuMonitor(runner=lambda argv, **kw: result("" if "compute-apps" in argv[1] else DEVICE))
    monitor.sample()
    before = monitor.snapshot()

    def broken(*args, **kwargs):
        raise failure

    monitor.runner = broken
    monitor.sample()
    after = monitor.snapshot()
    assert after["status"] == "error" and expected in after["error"]
    assert after["gpus"] == before["gpus"] and after["updated_at"] == before["updated_at"]
    assert after["checked_at"] >= before["checked_at"]


def test_process_failure_does_not_hide_device_metrics():
    monitor = GpuMonitor(runner=lambda argv, **kw: result(code=1, error="denied")
                         if "compute-apps" in argv[1] else result(DEVICE))
    monitor.sample()
    snapshot = monitor.snapshot()
    assert snapshot["status"] == "ok" and snapshot["process_error"] == "denied"
    assert snapshot["gpus"][0]["memory_used_mib"] == 12000
    assert snapshot["gpus"][0]["processes"] == []


def test_no_devices_does_not_run_process_query():
    calls = []
    monitor = GpuMonitor(runner=lambda argv, **kw: (calls.append(argv) or result()))
    monitor.sample()
    assert monitor.snapshot()["status"] == "ok" and monitor.snapshot()["gpus"] == []
    assert len(calls) == 1


def test_background_sampling_does_not_block_snapshot():
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()

    def runner(argv, **kwargs):
        entered.set()
        release.wait(2)
        return result()

    monitor = GpuMonitor(runner=runner)
    monitor.start()
    reader = None
    try:
        assert entered.wait(1)
        reader = threading.Thread(target=lambda: (monitor.snapshot(), returned.set()))
        reader.start()
        assert returned.wait(.5)
    finally:
        release.set()
        monitor.close()
        if reader:
            reader.join(timeout=1)
    assert not monitor.thread.is_alive()


def test_gpu_http_endpoint_serves_cache_without_queue_or_command(tmp_path):
    monitor = GpuMonitor(runner=lambda *args, **kw: pytest.fail("HTTP must only read cached data"))
    manager = SimpleNamespace(repo=tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(manager, gpu=monitor))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/gpu") as response:
            snapshot = json.load(response)
        assert snapshot["status"] == "loading"
        assert snapshot["gpus"] == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
