"""Fast CPU tests with tiny mock children; never start Isaac or training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

import pytest

from training_dashboard.app import handler_for
from training_dashboard.catalog import Catalog
from training_dashboard.manager import Manager, identity_alive, training_processes
from training_dashboard.metrics import Metrics, rate_eta

TASK = "TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3"
REPO = Path(__file__).resolve().parents[2]


class FakeCatalog:
    def __init__(self, repo):
        self.repo = repo
        self.python = sys.executable

    def validate(self, data):
        return dict(task=TASK, name=data.get("name", "mock"), seed=43,
                    num_envs=2, timesteps=10, estimate_minutes=0)

    def command(self, data):
        return [sys.executable, "-c", "pass"]

    def display_command(self, data):
        return "python mock"

    def public(self):
        return {"tasks": [TASK]}


@pytest.fixture
def manager(tmp_path):
    m = Manager(FakeCatalog(tmp_path), tmp_path / "data", discover=lambda: [])
    yield m
    for child in m.children.values():
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=2)
    m.close()


def advance(m, condition, timeout=3):
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= end:
            pytest.fail("mock scheduler did not settle")
        m.tick()
        time.sleep(0.015)


def test_real_catalog_commands_and_paths():
    c = Catalog(REPO)
    for name in ("VTP", "VTP-NoAlpha", "VTP-NoGRU"):
        task = f"TacEx-Paper-{name}-Downsample32-Drawer-Occlusion-Cuboid-v3"
        cfg = c.validate(c.defaults(task))
        argv = c.command(cfg)
        assert argv[2] == "scripts/paper_grasping/train.py"
        assert "--checkpoint" not in argv and "--headless" in argv
        assert argv[argv.index("--seed") + 1] == "42"
        custom = c.command(c.validate(dict(cfg, seed=43)))
        assert custom[custom.index("--seed") + 1] == "43"
        assert cfg["encoder_artifact"] == ""
        assert "--encoder_artifact" not in argv
        assert Path(cfg["occlusion_predictor"]).is_file()
    with pytest.raises(ValueError):
        c.validate(dict(c.defaults(TASK), task="unknown"))
    with pytest.raises(ValueError):
        c.validate(dict(c.defaults(TASK), artifact_mode="explicit", encoder_artifact="missing.pt"))
    with pytest.raises(ValueError):
        c.validate(dict(c.defaults(TASK), num_envs="2; echo injected"))


@pytest.fixture
def isolated_catalog(tmp_path):
    catalog = Catalog(REPO)
    catalog.repo = tmp_path
    return catalog


def predictor_fixture(catalog, obj, folder=None, version=4):
    """Small metadata fixtures; never load tensors or launch simulation."""
    import hashlib
    directory = catalog.repo / "logs/paper_grasping/occlusion" / (folder or f"{obj}_v3")
    directory.mkdir(parents=True, exist_ok=True)
    dataset = directory / "random_positions.csv"
    dataset.write_text("grid_index,x,y,occlusion_ratio\n0,.55,0,.5\n")
    scene = dict(train_xy_bounds=list(catalog.protocol.training_bounds(version)),
                 max_episode_steps=catalog.protocol.episode_steps(version))
    scene_hash = hashlib.sha256(json.dumps(scene, sort_keys=True).encode()).hexdigest()
    metadata = dict(object_name=obj, reward_version=version, scene=scene, scene_hash=scene_hash,
                    kind="random_positions", csv_sha256=catalog._sha256(dataset))
    dataset.with_suffix(".json").write_text(json.dumps(metadata))
    weight = directory / "predictor.pt"
    weight.write_bytes(b"test-only predictor")
    weight.with_suffix(".json").write_text(json.dumps(dict(version=1, object_name=obj,
        scene_hash=scene_hash, dataset_path=str(dataset), dataset_sha256=metadata["csv_sha256"],
        state_hash="fixture", code={"files": {"fixture": "fixture"}})))
    return weight


def test_auto_artifacts_discover_new_predictor_without_restart(isolated_catalog):
    c = isolated_catalog
    task = TASK.replace("Cuboid", "Cube")
    assert not c.defaults(task)["artifacts_ready"]
    with pytest.raises(ValueError, match="Cube"):
        c.validate(c.defaults(task))
    path = predictor_fixture(c, "Cube")
    for vision in ("Downsample32", "Full"):
        cfg = c.validate(c.defaults(task.replace("Downsample32", vision)))
        assert cfg["occlusion_predictor"] == str(path)
        assert cfg["encoder_artifact"] == ""
    path.unlink()
    assert not c.defaults(task)["artifacts_ready"]


def test_auto_artifacts_match_metadata_and_reject_wrong_versions(isolated_catalog):
    c = isolated_catalog
    predictor_fixture(c, "Cuboid", folder="Cube_v3")
    predictor_fixture(c, "Cube", folder="old_cube", version=3)
    task = TASK.replace("Cuboid", "Cube")
    assert not c.defaults(task)["artifacts_ready"]
    cube = predictor_fixture(c, "Cube", folder="new_cube")
    cylinder = predictor_fixture(c, "Cylinder")
    assert c.defaults(task)["occlusion_predictor"] == str(cube)
    assert c.defaults(TASK.replace("Cuboid", "Cylinder"))["occlusion_predictor"] == str(cylinder)
    (cube.parent / "random_positions.csv").write_text("damaged")
    assert not c.defaults(task)["artifacts_ready"]


def test_auto_server_resolves_inputs_and_keeps_saved_explicit_inputs(isolated_catalog):
    c = isolated_catalog
    path = predictor_fixture(c, "Cube")
    task = TASK.replace("Cuboid", "Cube")
    data = dict(c.defaults(task), encoder_artifact="untrusted.pt", occlusion_predictor="wrong_object.pt")
    cfg = c.validate(data)
    assert cfg["encoder_artifact"] == "" and cfg["occlusion_predictor"] == str(path)
    encoder = c.repo / "saved_encoders.pt"
    encoder.write_bytes(b"saved")
    old = dict(data, artifact_mode="explicit", encoder_artifact=str(encoder), occlusion_predictor=str(path))
    assert c.validate(old)["encoder_artifact"] == str(encoder)
    assert "--encoder_artifact" in c.command(c.validate(old))


def test_tasks_without_predictor_use_fixed_default_encoders(isolated_catalog):
    c = isolated_catalog
    for task, spec in c.tasks.items():
        if not c.methods.requires_occlusion_predictor(spec):
            defaults = c.defaults(task)
            assert defaults["artifacts_ready"]
            cfg = c.validate(defaults)
            assert cfg["encoder_artifact"] == cfg["occlusion_predictor"] == ""


def test_predictor_fallback_requires_matching_saved_run_hash(isolated_catalog):
    c = isolated_catalog
    path = predictor_fixture(c, "Cube")
    metadata = json.loads((path.parent / "random_positions.json").read_text())
    params = c.repo / "logs/paper_grasping/training/saved/2026-run/params"
    params.mkdir(parents=True)
    weight = params / "occlusion_predictor.pt"
    weight.write_bytes(path.read_bytes())
    manifest = dict(version=4, spec={"object_name": "Cube"}, scene=metadata["scene"],
                    scene_hash=metadata["scene_hash"],
                    files={"params/occlusion_predictor.pt": c._sha256(weight)})
    (params / "manifest.json").write_text(json.dumps(manifest))
    task = TASK.replace("Cuboid", "Cube")
    assert c.defaults(task)["occlusion_predictor"] == str(path)
    path.unlink()
    assert c.defaults(task)["occlusion_predictor"] == str(weight)
    weight.write_bytes(b"changed")
    assert not c.defaults(task)["artifacts_ready"]


def test_task_picker_metadata_has_one_exact_registered_id_per_combination():
    c = Catalog(REPO)
    entries = c.public()["task_options"]
    assert {entry["id"] for entry in entries} == set(c.tasks)
    combinations = [(entry["method"], entry["object"], entry["vision"]) for entry in entries]
    assert len(combinations) == len(set(combinations))
    for entry in entries:
        spec = c.tasks[entry["id"]]
        assert entry["object"] == spec.object_name
        assert entry["vision"] == (spec.vision if "V" in spec.modality else "None")
        assert entry["needs_predictor"] == c.methods.requires_occlusion_predictor(spec)


def test_task_picker_keeps_ablation_vision_profile_and_all_object_choices():
    entries = Catalog(REPO).public()["task_options"]
    for method in ("vtp_noalpha", "vtp_nogru"):
        assert {(entry["object"], entry["vision"]) for entry in entries if entry["method"] == method} == {
            (obj, "Downsample32") for obj in ("Cube", "Cuboid", "Cylinder")}
    concat = [entry for entry in entries if entry["method"] == "vtp_concat"]
    assert len(concat) == 6
    assert {entry["object"] for entry in concat} == {"Cube", "Cuboid", "Cylinder"}
    assert {entry["vision"] for entry in concat} == {"Full", "Downsample32"}


def test_default_pause_edit_order_cancel_persistence(manager):
    a = manager.add({"name": "A"})
    b = manager.add({"name": "B"})
    manager.tick()
    assert manager.setting("paused") and manager.get(a["id"])["pid"] is None
    manager.action(b["id"], "up")
    assert manager.get(b["id"])["position"] < manager.get(a["id"])["position"]
    manager.edit(a["id"], {"name": "A edited"})
    manager.action(b["id"], "cancel")
    manager.queue(True)
    other = Manager(manager.catalog, manager.data, discover=lambda: [])
    try:
        assert other.setting("paused")  # Restart never launches by surprise.
        assert other.get(a["id"])["config"]["name"] == "A edited"
        assert other.get(b["id"])["status"] == "cancelled"
    finally:
        other.close()


def test_sequential_launch_requires_process_exit_and_verification(manager, tmp_path):
    release = threading.Event()
    launches = []

    def launch(job):
        launches.append(job["id"])
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.12)"], start_new_session=True)
        return child, str(tmp_path / "mock.log")

    def verify(job):
        release.wait(2)
        return {"ok": True, "checkpoint": "mock/agent_10.pt"}

    manager.launcher, manager.verifier = launch, verify
    a, b = manager.add({}), manager.add({})
    manager.queue(True)
    manager.tick()
    assert launches == [a["id"]]
    advance(manager, lambda: manager.get(a["id"])["status"] == "verifying")
    manager.tick()
    assert launches == [a["id"]]  # A checkpoint alone must not advance.
    release.set()
    advance(manager, lambda: len(launches) == 2)
    assert manager.get(a["id"])["status"] == "succeeded"
    assert manager.get(b["id"])["status"] == "running"


@pytest.mark.parametrize("exit_code,valid", [(0, False), (3, True)])
def test_failure_pauses_queue(manager, exit_code, valid):
    manager.launcher = lambda job: (subprocess.Popen([sys.executable, "-c", f"raise SystemExit({exit_code})"], start_new_session=True), "mock.log")
    manager.verifier = lambda job: {"ok": valid, "error": "invalid checkpoint" if not valid else None}
    a, b = manager.add({}), manager.add({})
    manager.queue(True)
    advance(manager, lambda: manager.get(a["id"])["status"] == "failed")
    assert manager.setting("paused")
    assert manager.get(b["id"])["status"] == "queued"


def test_existing_process_blocks_queue_and_is_monitor_only(manager):
    this = dict(pid=os.getpid(), process_created=__import__("psutil").Process().create_time(),
                argv=["scripts/paper_grasping/train.py", "--task", TASK])
    manager.discover = lambda: [this]
    queued = manager.add({})
    manager.queue(True)
    manager.tick()
    external = next(j for j in manager.jobs() if not j["managed"])
    assert manager.get(queued["id"])["status"] == "queued"
    assert len(manager.jobs()) == 2
    manager.tick()
    assert len(manager.jobs()) == 2
    with pytest.raises(ValueError, match="仅监控"):
        manager.action(external["id"], "stop")
    assert not identity_alive(os.getpid(), this["process_created"] - 100)


def test_stop_only_owned_process_and_pause(manager):
    manager.launcher = lambda j: (subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"], start_new_session=True,
                                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), "mock.log")
    a = manager.add({})
    manager.queue(True)
    manager.tick()
    manager.action(a["id"], "stop")
    advance(manager, lambda: manager.get(a["id"])["status"] == "stopped")
    assert manager.setting("paused")


def test_run_binding_never_selects_old_or_ambiguous_run(manager, tmp_path):
    a = manager.add({})
    a["started_at"] = time.time()
    root = tmp_path / "logs/paper_grasping/training" / TASK
    for name in ("old", "new"):
        p = root / name / "params/manifest.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(dict(task_id=TASK, seed=43, num_envs=2, timesteps=10)))
        if name == "old":
            os.utime(p, (a["started_at"] - 100, a["started_at"] - 100))
    manager._bind_run(a)
    assert a["run_dir"] == str(root / "new")
    a["run_dir"], a["last_bind_scan"] = None, 0
    p = root / "other" / "params/manifest.json"
    p.parent.mkdir(parents=True)
    p.write_text((root / "new/params/manifest.json").read_text())
    manager._bind_run(a)
    assert a["run_dir"] is None


def test_process_discovery_does_not_match_shell_strings(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)", str(tmp_path / "scripts/paper_grasping/train.py")])
    try:
        assert child.pid not in {p["pid"] for p in training_processes(tmp_path)}
    finally:
        child.terminate()
        child.wait(timeout=2)


def test_eta_and_window_rate_are_separate(tmp_path):
    assert rate_eta([(10, 0)], 100) == (None, None)
    assert rate_eta([(10, 0), (20, 20), (30, 40)], 100) == (2, 30)
    log = tmp_path / "mock.log"
    log.write_text("[PAPER] step=200/1000 window_steps=200 reward_mean=1.4 reach=1.1 lift=0.2 success=0.1 success_rate=12.50% successful_episodes=1 completed_episodes=8\n")
    job = dict(id="test", config=dict(timesteps=1000), log_path=str(log), run_dir=None)
    metrics = Metrics().read(job)
    assert metrics["step"] == 200 and metrics["success_window"] == .125
    assert "success_cumulative" not in metrics and metrics["eta_seconds"] is None


def test_http_static_crud_and_mutation_token(manager):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(manager))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        state = json.load(urlopen(base + "/api/state"))
        assert state["paused"] and state["token"]
        assert "训练队列" in urlopen(base + "/").read().decode()
        for name in ("/app.js", "/styles.css"):
            assert urlopen(base + name).status == 200
        body = json.dumps({"name": "api"}).encode()
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/api/jobs", data=body, headers={"Content-Type": "application/json"}))
        assert error.value.code == 403
        request = Request(base + "/api/jobs", data=body,
                          headers={"Content-Type": "application/json", "X-Dashboard-Token": state["token"]})
        created = json.load(urlopen(request))
        assert created["status"] == "queued"
        assert len(manager.jobs()) == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def waiting_launcher(manager):
    """Real, idle CPU children released by closing stdin; no simulation."""
    launched = []

    def launch(job):
        child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                 stdin=subprocess.PIPE, start_new_session=True)
        launched.append((job["id"], child))
        return child, "mock.log"

    manager.launcher = launch
    manager.verifier = lambda job: {"ok": True, "checkpoint": "mock/agent_10.pt"}
    return launched


def test_double_capacity_deduplicates_discovery_and_limits_launches(manager):
    launched = waiting_launcher(manager)
    jobs = [manager.add({"name": str(i)}) for i in range(3)]
    manager.set_parallelism(2)
    manager.queue(True)
    manager.tick()
    # A managed child also appears in process discovery. It occupies one slot.
    first = manager.get(jobs[0]["id"])
    manager.discover = lambda: [dict(pid=first["pid"], process_created=first["process_created"],
                                      argv=["scripts/paper_grasping/train.py", "--task", TASK])]
    manager.tick()
    manager.tick()
    assert [job_id for job_id, _ in launched] == [j["id"] for j in jobs[:2]]
    assert manager.get(jobs[2]["id"])["status"] == "queued"
    assert len(manager.jobs()) == 3
    assert manager.state()["max_parallel"] == 2


def test_double_counts_external_process_and_pause_still_blocks_launch(manager):
    launched = waiting_launcher(manager)
    external = dict(pid=os.getpid(), process_created=__import__("psutil").Process().create_time(),
                    argv=["scripts/paper_grasping/train.py", "--task", TASK])
    manager.discover = lambda: [external]
    a, b = manager.add({}), manager.add({})
    manager.set_parallelism(2)
    manager.tick()
    assert not launched  # Choosing double mode does not enable the queue.
    manager.queue(True)
    manager.tick()
    manager.tick()
    assert [job_id for job_id, _ in launched] == [a["id"]]
    assert manager.get(b["id"])["status"] == "queued"
    manager.queue(False)
    assert identity_alive(launched[0][1].pid, manager.get(a["id"])["process_created"])


def test_lower_capacity_keeps_children_and_waits_for_verified_capacity(manager):
    launched = waiting_launcher(manager)
    a, b, c = [manager.add({}) for _ in range(3)]
    manager.set_parallelism(2)
    manager.queue(True)
    manager.tick()
    manager.tick()
    manager.set_parallelism(1)
    manager.tick()
    assert len(launched) == 2 and all(child.poll() is None for _, child in launched)
    launched[0][1].stdin.close()
    launched[0][1].wait(timeout=2)
    advance(manager, lambda: manager.get(a["id"])["status"] == "succeeded")
    manager.tick()
    assert len(launched) == 2 and manager.get(c["id"])["status"] == "queued"
    launched[1][1].stdin.close()
    launched[1][1].wait(timeout=2)
    advance(manager, lambda: len(launched) == 3)
    assert manager.get(b["id"])["status"] == "succeeded"
    assert manager.get(c["id"])["status"] == "running"


def test_double_failure_pauses_pending_but_leaves_other_child_running(manager):
    launched = waiting_launcher(manager)
    a, b, c = [manager.add({}) for _ in range(3)]
    manager.set_parallelism(2)
    manager.queue(True)
    manager.tick()
    manager.tick()
    manager.verifier = lambda job: {"ok": False, "error": "invalid checkpoint"}
    launched[0][1].stdin.close()
    launched[0][1].wait(timeout=2)
    advance(manager, lambda: manager.get(a["id"])["status"] == "failed")
    assert manager.setting("paused") and len(launched) == 2
    assert manager.get(c["id"])["status"] == "queued"
    assert manager.get(b["id"])["status"] == "running" and launched[1][1].poll() is None


def test_parallel_capacity_validation_and_restart_persistence(manager):
    assert manager.state()["max_parallel"] == 1
    for invalid in (0, 3, -1, "2", 2.0, True, None):
        with pytest.raises(ValueError):
            manager.set_parallelism(invalid)
        assert manager.setting("max_parallel") == 1
    manager.set_parallelism(2)
    other = Manager(manager.catalog, manager.data, discover=lambda: [])
    try:
        assert other.state()["max_parallel"] == 2
        assert other.setting("paused")
    finally:
        other.close()


def test_double_verification_reserves_slot_until_success(manager):
    launched = waiting_launcher(manager)
    a, b, c = [manager.add({}) for _ in range(3)]
    manager.set_parallelism(2)
    manager.queue(True)
    manager.tick()
    manager.tick()
    release = threading.Event()

    def verify(job):
        release.wait(2)
        return {"ok": True, "checkpoint": "mock/agent_10.pt"}

    manager.verifier = verify
    try:
        launched[0][1].stdin.close()
        launched[0][1].wait(timeout=2)
        advance(manager, lambda: manager.get(a["id"])["status"] == "verifying")
        manager.tick()
        assert len(launched) == 2
        assert manager.get(c["id"])["status"] == "queued"
        release.set()
        advance(manager, lambda: len(launched) == 3)
        assert manager.get(a["id"])["status"] == "succeeded"
        assert manager.get(b["id"])["status"] == "running"
    finally:
        release.set()


def test_parallel_http_settings_require_token_and_valid_capacity(manager):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(manager))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def update(value, token=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-Dashboard-Token"] = token
        return urlopen(Request(base + "/api/queue/settings", method="PUT",
                               data=json.dumps({"max_parallel": value}).encode(), headers=headers))

    try:
        state = json.load(urlopen(base + "/api/state"))
        with pytest.raises(HTTPError) as error:
            update(2)
        assert error.value.code == 403
        with pytest.raises(HTTPError) as error:
            update(3, state["token"])
        assert error.value.code == 400
        assert json.load(update(2, state["token"])) == {"max_parallel": 2}
        assert json.load(urlopen(base + "/api/state"))["max_parallel"] == 2
        assert manager.setting("paused")
        html = urlopen(base + "/").read().decode()
        assert 'id="max-parallel"' in html and "双开 · 2 个任务" in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
