"""Read-only NVIDIA telemetry; cached independently of queue scheduling."""
from __future__ import annotations

from copy import deepcopy
import csv
import io
import math
import os
from pathlib import Path
import subprocess
import threading
import time

GPU_FIELDS = ("index,name,uuid,driver_version,pstate,memory.used,memory.total,memory.free,"
              "utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit,fan.speed")
PROCESS_FIELDS = "gpu_uuid,pid,process_name,used_gpu_memory"
METRICS = ("memory_used_mib", "memory_total_mib", "memory_free_mib", "gpu_util_percent",
           "memory_util_percent", "temperature_c", "power_w", "power_limit_w", "fan_percent")


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) and result >= 0 else None
    except ValueError:
        return None


def rows(output, columns):
    for row in csv.reader(io.StringIO(output), skipinitialspace=True):
        if not row or not any(cell.strip() for cell in row):
            continue
        if len(row) != columns:
            raise ValueError("nvidia-smi 返回的列数不符")
        yield [cell.strip() for cell in row]


def parse_gpus(output):
    result = []
    for row in rows(output, 14):
        result.append(dict(index=int(row[0]), name=row[1], uuid=row[2], driver=row[3],
                           pstate=row[4], **dict(zip(METRICS, map(number, row[5:]))), processes=[]))
    return result


def parse_processes(output):
    return [dict(gpu_uuid=row[0], pid=int(row[1]), name=Path(row[2]).name,
                 memory_used_mib=number(row[3])) for row in rows(output, 4)]


class GpuMonitor:
    def __init__(self, *, runner=None, interval=3, timeout=2):
        self.runner = runner or subprocess.run
        self.interval, self.timeout = interval, timeout
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.thread = None
        self.value = dict(status="loading", gpus=[], updated_at=None, checked_at=None,
                          error=None, process_error=None)

    def query(self, kind, fields):
        result = self.runner(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             timeout=self.timeout, env=dict(os.environ, LC_ALL="C", LANG="C"))
        if result.returncode:
            raise RuntimeError(result.stderr.strip()[:300] or "nvidia-smi 查询失败")
        return result.stdout

    def sample(self):
        try:
            devices = parse_gpus(self.query("gpu", GPU_FIELDS))
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            # Preserve the last valid device readings, with their original time.
            with self.lock:
                self.value.update(status="error", checked_at=time.time(), error=self.error_text(exc))
            return
        process_error = None
        try:
            processes = parse_processes(self.query("compute-apps", PROCESS_FIELDS)) if devices else []
            by_uuid = {device["uuid"]: device for device in devices}
            for process in processes:
                if process["gpu_uuid"] in by_uuid:
                    by_uuid[process["gpu_uuid"]]["processes"].append(process)
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            process_error = self.error_text(exc)
        now = time.time()
        with self.lock:
            self.value = dict(status="ok", gpus=devices, updated_at=now, checked_at=now,
                              error=None, process_error=process_error)

    @staticmethod
    def error_text(exc):
        if isinstance(exc, FileNotFoundError):
            return "未找到 nvidia-smi，无法读取 NVIDIA GPU 状态"
        if isinstance(exc, subprocess.TimeoutExpired):
            return "nvidia-smi 查询超时"
        return str(exc)[:300]

    def snapshot(self):
        with self.lock:
            return deepcopy(self.value)

    def start(self):
        def work():
            while not self.closed.is_set():
                self.sample()
                self.closed.wait(self.interval)
        self.thread = threading.Thread(target=work, daemon=True, name="gpu-monitor")
        self.thread.start()

    def close(self):
        self.closed.set()
        if self.thread:
            self.thread.join(timeout=2 * self.timeout + 1)
