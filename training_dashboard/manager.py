"""Persistent queue with selectable capacity and process-identity checks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import threading
import time
import uuid

import psutil

from .metrics import Metrics, RUN, tail, fatal_gpu_error

ACTIVE = {"starting", "running", "stop_requested", "verifying"}
TERMINAL = {"succeeded", "failed", "cancelled", "stopped"}
STOP_GRACE_SECONDS = 30
GPU_FAILURE_GRACE_SECONDS = 5


def option(argv, key, default=None):
    try:
        return argv[argv.index("--" + key) + 1]
    except (ValueError, IndexError):
        return default


def training_processes(repo):
    """Match the Python script argument, never a shell's command text."""
    expected = (Path(repo) / "scripts/paper_grasping/train.py").resolve()
    found = []
    for process in psutil.process_iter(["pid", "create_time", "cmdline", "status"]):
        try:
            info = process.info
            argv = info["cmdline"] or []
            if len(argv) < 2 or "python" not in Path(argv[0]).name.lower() or info["status"] == psutil.STATUS_ZOMBIE:
                continue
            # Python interpreter flags precede the script. Do not search option
            # values or code passed to -c, which could contain train.py text.
            args = argv[1:]
            while args and args[0] in ("-u", "-B", "-E", "-s", "-S"):
                args = args[1:]
            if not args or args[0].startswith("-"):
                continue
            path = Path(args[0])
            if not path.is_absolute():
                path = Path(process.cwd()) / path
            if path.resolve() == expected:
                found.append(dict(pid=info["pid"], process_created=info["create_time"], argv=args))
        except (psutil.Error, OSError):
            continue
    return found


def identity_alive(pid, created):
    if not pid or not created:
        return False
    try:
        p = psutil.Process(pid)
        return abs(p.create_time() - created) < 0.01 and p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


class Manager:
    def __init__(self, catalog, data_dir, *, discover=None, launcher=None, verifier=None):
        self.catalog = catalog
        self.repo = catalog.repo
        self.data = Path(data_dir).resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "logs").mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.data / "queue.sqlite3", check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, body TEXT NOT NULL);"
                              "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
        self.db.execute("INSERT OR IGNORE INTO settings VALUES ('paused', 'true')")
        self.db.execute("INSERT OR IGNORE INTO settings VALUES ('max_parallel', '1')")
        self.db.commit()
        # Every server restart requires an explicit resume. Training children
        # continue independently and are reconciled by PID plus birth time.
        self.set_setting("paused", True)
        self.set_setting("notice", "队列已暂停；已有训练继续运行。添加任务后点击自动接续。")
        self.discover = discover or (lambda: training_processes(self.repo))
        self.launcher = launcher or self._launch
        self.verifier = verifier or self._verify
        self.metrics = Metrics()
        self.children = {}
        self.futures = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-check")
        self.closed = threading.Event()
        self.thread = None
        self.worker_error = None
        self.evaluations = None
        self.last_tick = None

    def setting(self, key, default=None):
        row = self.db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_setting(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, json.dumps(value, ensure_ascii=False)))
        self.db.commit()

    def jobs(self):
        return [json.loads(row[0]) for row in self.db.execute("SELECT body FROM jobs")]

    def get(self, key):
        row = self.db.execute("SELECT body FROM jobs WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError("任务不存在")
        return json.loads(row[0])

    def save(self, job):
        self.db.execute("INSERT OR REPLACE INTO jobs VALUES (?, ?)", (job["id"], json.dumps(job, ensure_ascii=False, allow_nan=False)))
        self.db.commit()

    def add(self, data):
        config = self.catalog.validate(data)
        with self.lock:
            position = max((j["position"] for j in self.jobs()), default=0) + 1
            job = dict(id=uuid.uuid4().hex, config=config, status="queued", managed=True,
                       pid=None, process_created=None, run_dir=None, log_path=None,
                       created_at=time.time(), started_at=None, finished_at=None,
                       position=position, error=None, exit_code=None, metrics={})
            self.save(job)
            return job

    def edit(self, key, data):
        config = self.catalog.validate(data)
        with self.lock:
            job = self.get(key)
            if job["status"] != "queued":
                raise ValueError("只能编辑排队中的任务")
            job["config"] = config
            self.save(job)
            return job

    def action(self, key, action):
        with self.lock:
            job = self.get(key)
            if action == "retry":
                if job["status"] not in TERMINAL:
                    raise ValueError("只能将已结束的任务重新排队")
                # Always a fresh run; no implicit resume or checkpoint changes.
                return self.add(job["config"])
            if action == "cancel":
                if job["status"] != "queued":
                    raise ValueError("只能移除尚未启动的任务")
                job.update(status="cancelled", finished_at=time.time())
            elif action in ("up", "down"):
                if job["status"] != "queued":
                    raise ValueError("只能调整排队任务")
                queue = sorted((j for j in self.jobs() if j["status"] == "queued"), key=lambda j: j["position"])
                index = next(i for i, j in enumerate(queue) if j["id"] == key)
                other = index + (-1 if action == "up" else 1)
                if 0 <= other < len(queue):
                    peer = queue[other]
                    peer["position"], job["position"] = job["position"], peer["position"]
                    self.save(peer)
            elif action in ("stop", "terminate"):
                if not job["managed"] or job["status"] not in ("running", "stop_requested"):
                    raise ValueError("已有外部训练仅监控；只能停止面板启动的运行任务")
                if not identity_alive(job["pid"], job["process_created"]):
                    raise ValueError("原训练进程已结束，请等待刷新")
                if os.getpgid(job["pid"]) != job["pid"]:
                    raise ValueError("进程组身份不符，未发送信号")
                # Save intention before signaling, so a fast exit cannot be
                # mistaken for normal completion or automatically advance.
                job["status"] = "stop_requested"
                job.setdefault("stop_requested_at", time.time())
                self.set_setting("paused", True)
                self.save(job)
                # CUDA 700 can leave Kit unable to handle SIGINT/SIGTERM.
                os.killpg(job["pid"], signal.SIGINT if action == "stop" else signal.SIGKILL)
            else:
                raise ValueError("未知操作")
            self.save(job)
            return job

    def queue(self, enabled):
        with self.lock:
            self.set_setting("paused", not enabled)
            self.set_setting("notice", "自动接续已开启；按并行上限补充空位，任务结束后校验最终权重。" if enabled else "队列已暂停，当前训练继续运行。")

    def set_parallelism(self, value):
        if type(value) is not int or value not in (1, 2):
            raise ValueError("请选择单开（1）或双开（2）")
        with self.lock:
            self.set_setting("max_parallel", value)
            mode = "双开" if value == 2 else "单开"
            self.set_setting("notice", f"已切换{mode}；正在运行的任务继续，自动接续开启时按上限补充空位。")

    def occupied_slots(self, processes):
        # Discovery and persisted jobs can describe the same process. Count it
        # once; verifying jobs still reserve a slot until their result is known.
        slots = {(p["pid"], p["process_created"]) for p in processes}
        for job in self.jobs():
            if job["status"] in ACTIVE:
                slots.add((job["pid"], job["process_created"]) if job.get("pid")
                          else ("job", job["id"]))
        return len(slots)

    def training_capacity(self):
        if self.evaluations is not None and self.evaluations.reserves_slot():
            return 1
        return self.setting("max_parallel", 1)

    def exclusive_gpu_task(self, task):
        """Cylinder jobs share the launcher's GPU and require its full process slot."""
        spec = getattr(self.catalog, "tasks", {}).get(task)
        return spec is not None and spec.object_name == "Cylinder"

    def exclusive_training_active(self, processes):
        return any(self.exclusive_gpu_task(j["config"]["task"])
                   for j in self.jobs() if j["status"] in ACTIVE) or any(
            self.exclusive_gpu_task(option(p.get("argv", []), "task")) for p in processes)

    def can_launch_training(self, job, processes):
        occupied = self.occupied_slots(processes)
        if self.exclusive_training_active(processes):
            return False
        if self.exclusive_gpu_task(job["config"]["task"]):
            return occupied == 0 and not (self.evaluations and self.evaluations.reserves_slot())
        if self.evaluations and self.evaluations.exclusive_gpu_reserved():
            return False
        return occupied < self.training_capacity()

    def _process_health(self, job, alive):
        """Reap broken managed simulators; external processes remain monitor-only."""
        failure = job.get("gpu_failure") or fatal_gpu_error(tail(job.get("log_path")))
        if failure:
            job["gpu_failure"] = job["error"] = failure
            job["metrics"]["metrics_note"] = failure
            self.set_setting("paused", True)
            self.set_setting("notice", failure + "；队列已暂停，请查看日志。")
            if alive and job["managed"] and job["status"] != "stop_requested":
                job.update(status="stop_requested", stop_requested_at=time.time())
                self.save(job)  # Persist intent before any signal, including across restart.
                self._signal_owned(job, signal.SIGTERM)
        if alive and job["managed"] and job["status"] == "stop_requested":
            # Old stop_requested records acquire a grace period on first observation.
            started = job.setdefault("stop_requested_at", time.time())
            grace = GPU_FAILURE_GRACE_SECONDS if failure else STOP_GRACE_SECONDS
            if time.time() - started >= grace:
                self._signal_owned(job, signal.SIGKILL)

    @staticmethod
    def _signal_owned(job, sig):
        # Never trust a saved PID alone or signal a shared process group.
        if not identity_alive(job.get("pid"), job.get("process_created")):
            return
        try:
            if os.getpgid(job["pid"]) == job["pid"]:
                os.killpg(job["pid"], sig)
        except ProcessLookupError:
            pass

    def _launch(self, job):
        path = self.data / "logs" / (job["id"] + ".log")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        with path.open("ab", buffering=0) as stream:
            child = subprocess.Popen(self.catalog.command(job["config"]), cwd=self.repo,
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
        return child, str(path)

    def _verify(self, job):
        if not job.get("run_dir"):
            return {"ok": False, "error": "未找到唯一对应的训练目录，请检查日志"}
        args = [self.catalog.python, str(Path(__file__).with_name("verify_checkpoint.py")),
                "--repo", str(self.repo), "--run", job["run_dir"], "--task", job["config"]["task"]]
        for field in ("seed", "num_envs", "timesteps"):
            args.extend(["--" + field, str(job["config"][field])])
        try:
            result = subprocess.run(args, cwd=self.repo, capture_output=True, text=True, timeout=90,
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"))
            payload = json.loads(result.stdout.strip().splitlines()[-1])
            if result.returncode != 0:
                return {"ok": False, "error": payload.get("error", result.stderr[-2000:])}
            return payload
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "error": f"最终权重校验失败：{exc}"}

    def _bind_run(self, job):
        if job.get("run_dir"):
            return
        match = RUN.search(tail(job.get("log_path")))
        if match and match[1] == job["config"]["task"]:
            path = Path(match[2])
            path = (self.repo / path).resolve() if not path.is_absolute() else path.resolve()
            if path.is_dir():
                job["run_dir"] = str(path)
                return
        # External processes have no console file. Bind only an unambiguous,
        # newly-created manifest with matching task/budget/seed/envs.
        if time.time() - job.get("last_bind_scan", 0) < 15:
            return
        job["last_bind_scan"] = time.time()
        root = self.repo / "logs/paper_grasping/training" / job["config"]["task"]
        candidates = []
        for path in root.glob("*/params/manifest.json"):
            try:
                if path.stat().st_mtime < job["started_at"] - 3:
                    continue
                m = json.loads(path.read_text())
                if m.get("task_id") != job["config"]["task"]:
                    continue
                if all(m.get(k) == job["config"][k] for k in ("seed", "num_envs", "timesteps")):
                    candidates.append(path.parent.parent)
            except (OSError, ValueError):
                continue
        if len(candidates) == 1:
            job["run_dir"] = str(candidates[0])

    def _adopt(self, process):
        argv = process["argv"]
        task = option(argv, "task", "未知任务")
        try:
            config = dict(task=task, name=task.removeprefix("TacEx-Paper-"),
                          seed=int(option(argv, "seed", 42)), num_envs=int(option(argv, "num_envs", 128)),
                          timesteps=int(option(argv, "timesteps", 200000)), estimate_minutes=0,
                          encoder_artifact=option(argv, "encoder_artifact", ""),
                          occlusion_predictor=option(argv, "occlusion_predictor", ""))
        except ValueError:
            config = dict(task=task, name=task, seed=42, num_envs=128, timesteps=200000, estimate_minutes=0)
        job = dict(id=uuid.uuid4().hex, config=config, managed=False, status="running",
                   pid=process["pid"], process_created=process["process_created"], run_dir=None,
                   log_path=None, position=0, created_at=time.time(), started_at=process["process_created"],
                   finished_at=None, error=None, exit_code=None, metrics={})
        self._bind_run(job)
        self.save(job)

    def _fail(self, job, error):
        job.update(status="failed", error=error, finished_at=time.time())
        self.save(job)
        self.set_setting("paused", True)
        self.set_setting("notice", "任务失败，队列已自动暂停。请查看详情后手动恢复。")

    def tick(self):
        with self.lock:
            processes = self.discover()
            jobs = self.jobs()
            if self.evaluations is not None:
                self.evaluations.tick()
            known = {(j.get("pid"), j.get("process_created")) for j in jobs}
            for process in processes:
                if (process["pid"], process["process_created"]) not in known:
                    self._adopt(process)
            for job in self.jobs():
                if job["status"] not in ACTIVE:
                    continue
                if job["status"] == "verifying":
                    if job["id"] not in self.futures:
                        self.futures[job["id"]] = self.pool.submit(self.verifier, job)
                    future = self.futures[job["id"]]
                    if future.done():
                        try:
                            result = future.result()
                        except Exception as exc:
                            result = {"ok": False, "error": str(exc)}
                        del self.futures[job["id"]]
                        if result.get("ok") and job.get("exit_code") in (None, 0):
                            job.update(status="succeeded", finished_at=time.time(), checkpoint=result.get("checkpoint"))
                            job["metrics"]["step"] = job["config"]["timesteps"]
                            self.save(job)
                        else:
                            self._fail(job, result.get("error") or f"训练进程退出码 {job.get('exit_code')}")
                    continue
                self._bind_run(job)
                job["metrics"] = self.metrics.read(job)
                child = self.children.get(job["id"])
                code = child.poll() if child else None
                alive = identity_alive(job.get("pid"), job.get("process_created"))
                self._process_health(job, alive)
                if not alive:
                    if child:
                        # It can exit between the first poll and the identity
                        # probe; collect that return code before verification.
                        code = child.poll()
                    job["exit_code"] = code
                    if job.get("gpu_failure"):
                        self.children.pop(job["id"], None)
                        self._fail(job, job["gpu_failure"])
                        continue
                    if job["status"] == "stop_requested":
                        job.update(status="stopped", finished_at=time.time())
                    elif job["status"] == "starting":
                        self._fail(job, "服务在启动训练时中断；未自动重启，请检查是否已有外部训练")
                        continue
                    else:
                        job["status"] = "verifying"
                    self.children.pop(job["id"], None)
                self.save(job)
            jobs = self.jobs()
            # Re-scan before launch, including external/warm-up processes. Start
            # at most one child per tick to stagger simulator initialization.
            if not self.setting("paused"):
                queue = sorted((j for j in jobs if j["status"] == "queued"), key=lambda j: j["position"])
                if queue and self.can_launch_training(queue[0], self.discover()):
                    job = queue[0]
                    try:
                        job["config"] = self.catalog.validate(job["config"])
                        job.update(status="starting", started_at=time.time())
                        self.save(job)
                        child, log_path = self.launcher(job)
                        self.children[job["id"]] = child
                        # create_time may be unavailable for a very fast failed
                        # child; its Popen return code will still be collected.
                        try:
                            created = psutil.Process(child.pid).create_time()
                        except psutil.Error:
                            created = time.time()
                        job.update(status="running", pid=child.pid, process_created=created, log_path=log_path)
                        self.save(job)
                    except Exception as exc:
                        self._fail(job, f"启动失败：{exc}")
            self.last_tick = time.time()
            self.worker_error = None

    def start(self, interval=3):
        def work():
            while not self.closed.is_set():
                try:
                    self.tick()
                except Exception as exc:
                    with self.lock:
                        self.worker_error = str(exc)
                        self.set_setting("paused", True)
                        self.set_setting("notice", f"调度异常，队列已暂停：{exc}")
                self.closed.wait(interval)
        self.thread = threading.Thread(target=work, daemon=True, name="training-queue")
        self.thread.start()

    def state(self):
        with self.lock:
            jobs = self.jobs()
            evaluation_reserved = self.evaluations is not None and self.evaluations.reserves_slot()
            exclusive = self.exclusive_training_active(self.discover()) or bool(
                self.evaluations and self.evaluations.exclusive_gpu_reserved())
            for job in jobs:
                job["command"] = self.catalog.display_command(job["config"])
                job["elapsed_seconds"] = max(0, (job["finished_at"] or time.time()) - (job["started_at"] or time.time()))
                job["metrics_age_seconds"] = (max(0, time.time() - job["metrics"]["updated_at"])
                                               if job["metrics"].get("updated_at") else None)
                job["estimated_duration_seconds"] = (job["config"].get("estimate_minutes", 0) * 60 or None)
            return dict(paused=self.setting("paused"), max_parallel=self.setting("max_parallel", 1),
                        effective_max_parallel=1 if evaluation_reserved or exclusive else self.setting("max_parallel", 1),
                        exclusive_gpu=exclusive,
                        evaluation_reserved=evaluation_reserved,
                        notice=("Cylinder任务独占GPU：训练与评测互不重叠；其他任务等待其结束。"
                                if exclusive and not self.setting("paused") else
                                "评测已预留一个名额：最多1个评测与1个训练并行；已有双训练继续，空出名额后开始评测。"
                                if evaluation_reserved
                                else self.setting("notice")), jobs=jobs,
                        now=time.time(), last_tick=self.last_tick, worker_error=self.worker_error,
                        catalog=self.catalog.public())

    def close(self):
        self.closed.set()
        if self.thread:
            self.thread.join(timeout=5)
        self.pool.shutdown(wait=False, cancel_futures=True)
        # Never signal training children on dashboard shutdown.
