"""Offline result aggregation tests; no Isaac, GPU or checkpoint loading."""
import csv
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import statistics
import threading
from urllib.request import urlopen

import pytest

from training_dashboard.app import handler_for
from training_dashboard.leaderboard import Leaderboard, digest

TASK = "TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3"
GRID = [(i, .515 + i * .005, -.12) for i in range(4)]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def evaluation(repo, name, successes=3, *, seed=42, checkpoint_hash="a" * 64,
               num_envs=128, rounds=1, complete=True, action_source="policy", training_name="train"):
    root = repo / "logs/paper_grasping"
    run = root / "training" / TASK / training_name
    spec = dict(object_name="Cuboid", modality="VTP", vision="Downsample32", reward_version=4, policy_variant="default")
    write_json(run / "params/manifest.json", dict(task_id=TASK, seed=seed, spec=spec, timesteps=200000, num_envs=128))
    path = root / "evaluation" / TASK / name
    schedule = [dict(trial_index=r * len(GRID) + i, round_index=r, grid_index=i, x=x, y=y,
                     reset_seed=42 + r * len(GRID) + i) for r in range(rounds) for i, x, y in GRID]
    rows = [dict(row, success=int(index < successes)) for index, row in enumerate(schedule)]
    write_json(path / "schedule.json", schedule)
    write_json(path / "summary.json", dict(complete=complete, action_source=action_source, spec=spec,
        task_id=TASK, checkpoint=str(run / "checkpoints/agent_200000.pt"), checkpoint_sha256=checkpoint_hash,
        seed=42, training_seed=seed, rounds=rounds, num_envs=num_envs, trials=len(rows), successes=successes,
        success_rate=successes / len(rows), schedule_sha256=digest(schedule), scene_hash="same-scene",
        deterministic=True, reward_protocol="wide150", success_definition={"max_episode_steps":150},
        action_scales=[.05] * 4 + [1.], control_dt_s=1 / 60))
    with (path / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path, run


@pytest.fixture
def board(tmp_path):
    return Leaderboard(tmp_path, grid_provider=lambda version: GRID)


def test_all_complete_evaluations_are_combined_with_sample_std(board, tmp_path):
    evaluation(tmp_path, "first", 3)
    evaluation(tmp_path, "repeat", 1)
    result = board.snapshot()
    assert len(result["records"]) == 1
    row = result["records"][0]
    assert row["evaluation_count"] == 2
    assert row["total_trials"] == 8 and row["total_successes"] == 4
    assert row["mean_success_rate"] == .5
    assert row["std_success_rate"] == pytest.approx(statistics.stdev([.75, .25]))
    assert len(row["evaluations"]) == 2
    assert row["timing"]["duration_seconds"] is None
    assert row["timing"]["started_at"] is None  # No date guessed from directory names.


def test_checkpoint_and_training_seed_remain_separate(board, tmp_path):
    evaluation(tmp_path, "seed42", 3)
    evaluation(tmp_path, "seed43", 1, seed=43, checkpoint_hash="b" * 64, training_name="other")
    evaluation(tmp_path, "other_checkpoint", 2, checkpoint_hash="c" * 64)
    rows = board.snapshot()["records"]
    assert len(rows) == 3
    assert [r["mean_success_rate"] for r in rows] == [.75, .5, .25]
    assert [r["training_seed"] for r in rows] == [42, 42, 43]


def test_eval_environment_count_and_rounds_are_separate_protocols(board, tmp_path):
    evaluation(tmp_path, "128env", 3)
    evaluation(tmp_path, "64env", 3, num_envs=64)
    evaluation(tmp_path, "2rounds", 6, rounds=2)
    result = board.snapshot()
    assert len(result["records"]) == len(result["protocols"]) == 3
    assert result["protocols"][0]["num_envs"] == 128
    assert result["protocols"][0]["rounds"] == 1


def test_incomplete_and_replay_results_never_rank(board, tmp_path):
    evaluation(tmp_path, "good")
    evaluation(tmp_path, "unfinished", complete=False)
    evaluation(tmp_path, "replay", action_source="recorded_sequence")
    result = board.snapshot()
    assert result["valid_evaluations"] == 1
    assert sum(result["skipped"].values()) == 2


@pytest.mark.parametrize("failure", ["duplicate", "wrong_count", "wrong_grid", "wrong_seed"])
def test_malformed_complete_result_is_excluded(board, tmp_path, failure):
    path, run = evaluation(tmp_path, "bad")
    if failure == "duplicate":
        rows = list(csv.DictReader((path / "trials.csv").open()))
        rows[-1] = rows[0]
        with (path / "trials.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    elif failure == "wrong_count":
        summary = json.loads((path / "summary.json").read_text())
        summary["successes"], summary["success_rate"] = 2, .5
        write_json(path / "summary.json", summary)
    elif failure == "wrong_grid":
        text = (path / "trials.csv").read_text().replace("0.515", "0.999")
        (path / "trials.csv").write_text(text)
    else:
        manifest = json.loads((run / "params/manifest.json").read_text())
        manifest["seed"] = 43
        write_json(run / "params/manifest.json", manifest)
    result = board.snapshot()
    assert result["records"] == [] and len(result["errors"]) == 1


def test_queue_timing_is_used_and_cannot_be_overwritten_by_log_estimates(board, tmp_path):
    _, run = evaluation(tmp_path, "first")
    job = dict(run_dir=str(run), started_at=1000, finished_at=1120)
    row = board.snapshot([job])["records"][0]
    assert row["timing"] == dict(started_at=1000, duration_seconds=120, source="queue", approximate=False,
                                 note="队列进程启动至结束（含初始化和收尾校验）")


def test_cached_snapshot_and_manual_refresh(board, tmp_path):
    evaluation(tmp_path, "first")
    assert board.snapshot()["valid_evaluations"] == 1
    evaluation(tmp_path, "second")
    assert board.snapshot()["valid_evaluations"] == 1
    assert board.snapshot(force=True)["valid_evaluations"] == 2


def test_leaderboard_api_and_script_preserve_queue(board, tmp_path):
    evaluation(tmp_path, "first")

    class ReadOnlyManager:
        repo = tmp_path

        def state(self):
            return dict(jobs=[], paused=False)

    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(ReadOnlyManager(), board))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        result = json.load(urlopen(base + "/api/leaderboard?refresh=1"))
        assert result["valid_evaluations"] == 1
        assert urlopen(base + "/leaderboard.js").status == 200
        home = urlopen(base + "/").read().decode()
        assert 'id="pending-evaluations"' not in home and 'id="history"' not in home
        for route, script, section in (("evaluations", "evaluations.js", "pending-evaluations"),
                                       ("history", "history.js", "history")):
            html = urlopen(base + "/" + route).read().decode()
            assert f'id="{section}"' in html and f'src="/{script}"' in html
            assert urlopen(base + "/" + route + "/").status == 200
            assert urlopen(base + "/" + script).status == 200

        assert ReadOnlyManager().state()["paused"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
