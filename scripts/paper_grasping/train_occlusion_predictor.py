"""CPU-only training of one paper XY pseudo-label predictor. Does not start Isaac."""

import argparse
import csv
import json
import math
from pathlib import Path
import random

import _bootstrap
import torch

artifacts = _bootstrap.offline_module("artifacts")
occlusion = _bootstrap.offline_module("occlusion")
protocol = _bootstrap.offline_module("protocol")


def train(args):
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.lr <= 0:
        raise ValueError("Invalid predictor training parameters")
    path = Path(args.csv).expanduser().resolve()
    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata.get("kind") != "random_positions" or metadata.get("csv_sha256") != artifacts.file_hash(path):
        raise ValueError("Use the new random_positions.csv artifact, not evaluation-grid labels")
    artifacts.verify_code(metadata["code"])
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != metadata["rows"] or len(rows) < 10:
        raise ValueError("Incomplete predictor dataset")
    points = [(float(r["x"]), float(r["y"])) for r in rows]
    if len(set(points)) != len(points):
        raise ValueError("Duplicate predictor dataset positions")
    labels = [float(r["occlusion_ratio"]) for r in rows]
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in labels):
        raise ValueError("Invalid bbox labels")
    if any(not math.isfinite(v) for xy in points for v in xy):
        raise ValueError("Invalid XY features")
    indices = list(range(len(rows)))
    random.Random(args.seed).shuffle(indices)
    a, b = int(len(rows) * .7), int(len(rows) * .85)
    splits = dict(train=indices[:a], validation=indices[a:b], test=indices[b:])
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    x = torch.tensor(points, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32).unsqueeze(-1)
    model = occlusion.XYOcclusion()
    model.mean.copy_(x[splits["train"]].mean(0))
    model.std.copy_(x[splits["train"]].std(0).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, best_mae, stale = None, float("inf"), 0
    for epoch in range(args.epochs):
        model.train()
        order = torch.tensor(splits["train"])[torch.randperm(len(splits["train"]))]
        for batch in order.split(args.batch_size):
            loss = (model(x[batch]) - y[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            mae = float((model(x[splits["validation"]]) - y[splits["validation"]]).abs().mean())
        if mae < best_mae:
            best_mae, stale = mae, 0
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch % 100 == 0:
            print(f"[PAPER] epoch={epoch + 1} validation_mae={mae:.6f}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best)
    model.eval()
    metrics = {}
    with torch.no_grad():
        for name, ids in splits.items():
            error = model(x[ids]) - y[ids]
            metrics[name] = dict(mae=float(error.abs().mean()), rmse=float(error.square().mean().sqrt()))
    output = Path(args.output).expanduser().resolve() if args.output else path.parent / "predictor.pt"
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(version=protocol.ASSET_VERSION, object_name=metadata["object_name"], scene_hash=metadata["scene_hash"],
                   state_dict=best, state_hash=artifacts.state_hash(best), seed=args.seed,
                   dataset_path=str(path), dataset_sha256=artifacts.file_hash(path),
                   splits=splits, metrics=metrics, epochs=epoch + 1,
                   label=metadata["label"], code=artifacts.code_identity())
    torch.save(payload, output)
    artifacts.write_json(output.with_suffix(".json"), {k: v for k, v in payload.items() if k != "state_dict"})
    print(f"[PAPER] predictor={output} metrics={metrics}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    train(parser.parse_args())
