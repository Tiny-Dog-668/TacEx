"""Run with: python -m training_dashboard.app (inside the Isaac Lab environment)."""
from __future__ import annotations

import argparse
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import secrets
import signal
import sys
import threading
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_dashboard.catalog import Catalog
from training_dashboard.manager import Manager
from training_dashboard.metrics import tail
from training_dashboard.leaderboard import Leaderboard
from training_dashboard.gpu import GpuMonitor
from training_dashboard.pending_evaluations import PendingEvaluations
from training_dashboard.evaluation_queue import EvaluationQueue


def handler_for(manager, leaderboard=None, gpu=None):
    token = secrets.token_urlsafe(32)
    static = Path(__file__).with_name("static")
    leaderboard = leaderboard or Leaderboard(manager.repo)
    gpu = gpu or GpuMonitor()
    pending = None
    pending_lock = threading.Lock()

    def pending_snapshot(force, *, include_evaluated=False):
        nonlocal pending
        with pending_lock:
            if pending is None:
                pending = PendingEvaluations(manager.catalog, leaderboard)
        return pending.snapshot(manager.state()["jobs"], force=force, include_evaluated=include_evaluated)

    if hasattr(manager, "db") and manager.evaluations is None:
        manager.evaluations = EvaluationQueue(manager, pending_snapshot, leaderboard)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if args and str(args[1] if len(args) > 1 else "").startswith("5"):
                super().log_message(fmt, *args)

        def respond(self, status, value, mime="application/json; charset=utf-8"):
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() if isinstance(value, (dict, list)) else value
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(raw)

        def route(self):
            url = urlsplit(self.path)
            if self.headers.get("Host") not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
                self.respond(403, {"error": "仅允许本机访问"})
                return
            if self.command == "GET":
                if url.path == "/api/state":
                    self.respond(200, dict(manager.state(), token=token))
                elif url.path == "/api/gpu":
                    self.respond(200, gpu.snapshot())
                elif url.path == "/api/pending-evaluations":
                    self.respond(200, pending_snapshot(parse_qs(url.query).get("refresh") == ["1"]))
                elif url.path == "/api/evaluations":
                    self.respond(200, manager.evaluations.snapshot())
                elif url.path.startswith("/api/evaluations/") and url.path.endswith("/log"):
                    self.respond(200, manager.evaluations.log(url.path.split("/")[3]))
                elif url.path == "/api/leaderboard":
                    jobs = manager.state()["jobs"]
                    self.respond(200, leaderboard.snapshot(jobs, force=parse_qs(url.query).get("refresh") == ["1"]))
                elif url.path == "/api/defaults":
                    task = parse_qs(url.query).get("task", [""])[0]
                    self.respond(200, manager.catalog.defaults(task))
                elif url.path.startswith("/api/log/"):
                    with manager.lock:
                        job = manager.get(url.path.rsplit("/", 1)[-1])
                    text = tail(job.get("log_path"), 48000)
                    if not text:
                        text = "已有外部训练的终端日志无法接管；进度从训练目录的 TensorBoard 事件读取。" if not job["managed"] else "任务启动后，训练日志会显示在这里。"
                    self.respond(200, {"text": text})
                elif url.path in ("/", "/leaderboard", "/leaderboard/", "/evaluations", "/evaluations/",
                                  "/history", "/history/", "/app.js", "/shared.js", "/leaderboard.js",
                                  "/evaluations.js", "/history.js", "/styles.css"):
                    name = {"": "index.html", "/leaderboard": "leaderboard.html",
                            "/evaluations": "evaluations.html", "/history": "history.html"}.get(
                                url.path.rstrip("/"), url.path[1:])
                    mime = mimetypes.guess_type(name)[0] or "text/plain"
                    self.respond(200, (static / name).read_bytes(), mime + "; charset=utf-8")
                else:
                    self.respond(404, {"error": "地址不存在"})
                return
            if self.headers.get("X-Dashboard-Token") != token:
                self.respond(403, {"error": "页面已过期，请刷新后重试"})
                return
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise ValueError("请求必须使用 JSON")
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 65536:
                raise ValueError("请求长度不合法")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("请求格式不合法")
            if self.command == "POST" and url.path == "/api/jobs":
                self.respond(201, manager.add(data))
            elif self.command == "POST" and url.path == "/api/evaluations":
                self.respond(201, {"jobs": manager.evaluations.add(data.get("ids"))})
            elif self.command == "POST" and url.path.startswith("/api/evaluations/") and url.path.endswith("/cancel"):
                self.respond(200, manager.evaluations.cancel(url.path.split("/")[3]))
            elif self.command == "POST" and url.path.startswith("/api/evaluations/") and url.path.endswith("/delete"):
                self.respond(200, manager.evaluations.delete_failed_group(url.path.split("/")[3]))
            elif self.command == "POST" and url.path in ("/api/queue/start", "/api/queue/pause"):
                manager.queue(url.path.endswith("start"))
                self.respond(200, {"ok": True})
            elif self.command == "PUT" and url.path == "/api/queue/settings":
                manager.set_parallelism(data["max_parallel"])
                self.respond(200, {"max_parallel": manager.setting("max_parallel")})
            elif url.path.startswith("/api/jobs/"):
                parts = url.path.strip("/").split("/")
                if self.command == "PUT" and len(parts) == 3:
                    self.respond(200, manager.edit(parts[2], data))
                elif self.command == "POST" and len(parts) == 4:
                    self.respond(200, manager.action(parts[2], parts[3]))
                else:
                    self.respond(404, {"error": "操作不存在"})
            else:
                self.respond(404, {"error": "操作不存在"})

        def dispatch(self):
            try:
                self.route()
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                self.respond(400, {"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self.respond(500, {"error": f"服务异常：{exc}"})

        do_GET = dispatch
        do_POST = dispatch
        do_PUT = dispatch

    return Handler


def main():
    parser = argparse.ArgumentParser(description="TacEx 本机训练队列面板")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--python", default=sys.executable, help="训练使用的 Isaac Lab Python，默认当前解释器")
    parser.add_argument("--poll-interval", type=float, default=3)
    args = parser.parse_args()
    if not 0.5 <= args.poll_interval <= 60:
        parser.error("poll-interval 必须在 0.5–60 秒之间")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    with (args.data_dir / "server.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "此数据目录已有面板服务，请直接打开原页面。\n")
        manager = Manager(Catalog(args.repo_root, args.python), args.data_dir)
        gpu = GpuMonitor()
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(manager, gpu=gpu))
        server.daemon_threads = True
        manager.start(args.poll_interval)
        gpu.start()

        def stop(*_):
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        print(f"TacEx 训练面板：http://127.0.0.1:{server.server_port}（队列默认暂停）", flush=True)
        try:
            server.serve_forever(poll_interval=0.5)
        finally:
            manager.close()
            gpu.close()
            server.server_close()


if __name__ == "__main__":
    main()
