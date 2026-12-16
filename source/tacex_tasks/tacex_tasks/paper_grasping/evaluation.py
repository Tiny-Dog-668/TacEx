"""Offline validation and aggregation of the complete fixed-grid evaluation."""

import csv
import json
import math
from pathlib import Path

from .artifacts import file_hash, verify_code, write_json
from .protocol import evaluation_grid, summarize


def load_grid_labels(path, scene_hash, object_name, reward_version=3):
    path = Path(path)
    metadata = json.loads(path.with_suffix(".json").read_text())
    grid = evaluation_grid(reward_version)
    if (metadata.get("scene_hash") != scene_hash or metadata.get("object_name") != object_name
            or metadata.get("kind") != f"grid{len(grid)}" or metadata.get("csv_sha256") != file_hash(path)):
        raise ValueError("Initial occlusion grid artifact does not match this experiment")
    verify_code(metadata["code"])
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {i: (x, y) for i, x, y in grid}
    result = {}
    for row in rows:
        i = int(row["grid_index"])
        if i in result or i not in expected:
            raise ValueError("Duplicate/invalid grid label index")
        x, y = expected[i]
        if abs(float(row["x"]) - x) > 1e-6 or abs(float(row["y"]) - y) > 1e-6:
            raise ValueError("Grid label position mismatch")
        value = float(row["occlusion_ratio"])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Missing/invalid initial occlusion label")
        result[i] = value
    if result.keys() != expected.keys():
        raise ValueError(f"Expected all {len(grid)} initial occlusion labels")
    return result


def validate_trials(rows, schedule):
    expected = {row["trial_index"]: row for row in schedule}
    seen = set()
    for row in rows:
        i = int(row["trial_index"])
        if i in seen or i not in expected:
            raise ValueError("Duplicate/unexpected completed trial")
        seen.add(i)
        for key in ("round_index", "grid_index", "reset_seed"):
            if int(row[key]) != expected[i][key]:
                raise ValueError(f"Trial schedule mismatch: {key}")
        if any(abs(float(row[k]) - expected[i][k]) > 1e-6 for k in ("x", "y")):
            raise ValueError("Trial position mismatch")
        if int(row["success"]) not in (0, 1):
            raise ValueError("Invalid success flag")
    if seen != expected.keys():
        raise ValueError(f"Incomplete evaluation: {len(seen)}/{len(expected)}")


def write_csv(path, rows, fields=None):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def occlusion_strata(rows):
    """Descriptive initial-occlusion groups; zero is a separate group.

    These are position-stratified results, not causal estimates of occlusion.
    Empty groups retain null rates/intervals instead of inventing a zero rate.
    """
    definitions = [("0%", lambda v: v == 0.),
                   ("(0%,20%)", lambda v: 0. < v < .2),
                   ("[20%,40%)", lambda v: .2 <= v < .4),
                   ("[40%,60%)", lambda v: .4 <= v < .6),
                   ("[60%,100%]", lambda v: .6 <= v <= 1.)]
    fine = [("0%", lambda v: v == 0.), ("(0%,10%)", lambda v: 0. < v < .1)]
    for i in range(1, 10):
        low, high = i / 10, (i + 1) / 10
        fine.append((f"[{i*10}%,{(i+1)*10}%" + ("]" if i == 9 else ")"),
                     lambda v, lo=low, hi=high: lo <= v < hi or (hi == 1. and v == 1.)))
    for row in rows:
        v = row.get("initial_occlusion")
        if v is None or not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError("Missing/invalid initial occlusion label")
    def group(entries):
        results = [dict(occlusion_interval=label,
                        **summarize([r for r in rows if select(r["initial_occlusion"])]))
                   for label, select in entries]
        if sum(r["trials"] for r in results) != len(rows):
            raise ValueError("Occlusion groups failed to partition the evaluation")
        return results
    return group(definitions), group(fine)


def aggregate(rows, schedule, output, metadata):
    validate_trials(rows, schedule)
    labels_present = [r.get("initial_occlusion") is not None for r in rows]
    if any(labels_present) and not all(labels_present):
        raise ValueError("Occlusion labels must be present for every trial or omitted entirely")
    grid_rows = []
    grid = evaluation_grid(metadata.get("spec", {}).get("reward_version", 3))
    if {r["grid_index"] for r in schedule} != {i for i, _, _ in grid}:
        raise ValueError("Evaluation grid does not match the task protocol")
    for i, x, y in grid:
        selected = [r for r in rows if r["grid_index"] == i]
        if any(abs(float(r[k]) - value) > 1e-6 for r in selected for k, value in (("x", x), ("y", y))):
            raise ValueError("Evaluation grid position does not match the task protocol")
        grid_rows.append(dict(grid_index=i, x=x, y=y, **summarize(selected),
                              initial_occlusion=selected[0].get("initial_occlusion")))
    bins = []
    for index in range(8) if all(labels_present) else ():
        low, high = index / 10, (index + 1) / 10 if index < 7 else 1.0
        selected = [r for r in rows if low <= r["initial_occlusion"] < high
                    or (index == 7 and r["initial_occlusion"] == 1.)]
        bins.append(dict(occlusion_bin=f"[{low:.1f},{high:.1f}{']' if index == 7 else ')'}",
                         **summarize(selected)))
    write_csv(output / f"grid{len(grid)}_summary.csv", grid_rows)
    if bins:
        write_csv(output / "occlusion_bins.csv", bins)
        coarse, fine = occlusion_strata(rows)
        write_csv(output / "occlusion_levels.csv", coarse)
        write_csv(output / "occlusion_10pct_bins.csv", fine)
    write_json(output / "summary.json", {**metadata, **summarize(rows), "complete": True,
                                         "occlusion_bins_available": bool(bins)})
