"""Read the real task registry without importing Isaac or changing experiments."""
from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
import shlex
import sys

METHOD_LABELS = {
    "baseline_vtp": "原 VTP · GRU＋交叉注意力＋α门控",
    "vtp_concat": "VTPConcat · 单帧直接拼接",
    "vt_legacy": "VTLegacy · 单帧触觉整体压缩后拼接",
    "vtp_vision_concat": "VTP-VisionConcat · 原VTP融合后拼接视觉",
    "vtp_visual_weighted_concat": "VTP-VisualWeightedConcat · 视觉/视触分支加权拼接",
    "vtp_weighted_concat": "VTP-WeightedConcat · 原VTP两分支加权拼接",
    "vtp_visual_pos_aux": "VTP-VisualPosAux · 可训练视觉＋位置监督",
    "vtp_weighted_concat_visual_pos_aux": "VTP-WeightedConcat-VisualPosAux · 加权拼接＋视觉位置监督",
    "vtp_visual_pos_sup": "VTP-VisualPosSup · 视觉仅位置监督＋PPO缓存特征",
    "vtp_weighted_concat_visual_pos_sup": "VTP-WeightedConcat-VisualPosSup · 加权拼接＋视觉独立监督",
    "vtp_dual_pretrained": "VTP-DualPretrained · A2 冻结视觉＋预训练 1×1 触觉",
    "vtp_visual_pretrained_spatial": "VTP-VisualPretrained-Spatial · B1 冻结视觉＋随机空间触觉",
    "vtp_dual_pretrained_spatial": "VTP-DualPretrained-Spatial · B2 冻结视觉＋预训练空间触觉",
    "vtp_visual_pretrained": "VTP-VisualPretrained · 双目标预训练后冻结视觉",
    "vtp_weighted_concat_visual_pretrained": "VTP-WeightedConcat-VisualPretrained · 加权拼接＋冻结预训练视觉",
    "vtp_noalpha": "VTP-NoAlpha · 去掉α门控（权重1/1）",
    "vtp_nogru": "VTP-NoGRU · 当前帧投影替代GRU",
    "vtp_per_sensor_3frame": "VTPPerSensor3Frame · 四路触觉独立三帧压缩后拼接",
    "visuotactile_rl_nogate": "VisuotactileRL-NoGate · 三帧整体压缩，无接触门控",
    "visuotactile_rl": "VisuotactileRL · 三帧整体压缩＋接触门控",
    "grouped_tactile_gate": "GroupedTactileGate · 分组触觉自注意力＋门控",
    "gelfusion": "GelFusion · 跨模态注意力",
    "gelfusion_qknorm": "GelFusion-QKNorm · Q/K归一化注意力",
    "retac": "ReTac-ACT · 状态门控视触融合",
    "vtt": "VTT · 视触Transformer",
    "vtt_qknorm": "VTT-QKNorm · Q/K归一化Transformer",
    "vtt_qknorm_dim256": "VTT-QKNorm-Dim256 · 256维Transformer",
    "reliability_gate": "ReliabilityGate · 可靠性门控",
    "reliability_cross": "ReliabilityCross · 可靠性交叉注意力",
    "baseline_vp": "VP · 视觉＋本体基线",
    "baseline_tp": "TP · 触觉＋本体基线",
    "baseline_p": "P · 仅本体基线",
    "privileged_state": "PrivilegedState · 特权状态参考",
}
OBJECT_LABELS = {"Cube": "Cube · 正方体", "Cuboid": "Cuboid · 长方体", "Cylinder": "Cylinder · 圆柱体"}
VISION_LABELS = {"Full": "Full · 完整视觉", "Downsample32": "Downsample32 · 32×32降采样", "None": "不使用视觉"}


def bootstrap(repo):
    spec = importlib.util.spec_from_file_location("dashboard_paper_bootstrap", Path(repo) / "scripts/paper_grasping/_bootstrap.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Catalog:
    def __init__(self, repo, python=None):
        self.repo = Path(repo).resolve()
        self.python = str(Path(python or sys.executable).resolve())
        loader = bootstrap(self.repo)
        self.protocol = loader.offline_module("protocol")
        self.tasks = self.protocol.CURRENT_TASKS
        self.methods = loader.offline_module("methods")
        self.task_options = []
        for task, spec in self.tasks.items():
            method = spec.policy_variant if spec.policy_variant != "default" else "baseline_" + spec.modality.lower()
            vision = spec.vision if "V" in spec.modality else "None"
            self.task_options.append(dict(id=task, method=method, method_label=METHOD_LABELS.get(method, method),
                object=spec.object_name, object_label=OBJECT_LABELS.get(spec.object_name, spec.object_name),
                vision=vision, vision_label=VISION_LABELS.get(vision, vision),
                modality=spec.modality, needs_predictor=self.methods.requires_occlusion_predictor(spec)))
        order = {method: i for i, method in enumerate(METHOD_LABELS)}
        self.task_options.sort(key=lambda item: (order.get(item["method"], len(order)), item["id"]))

    @staticmethod
    def _json(path):
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("Expected artifact metadata object")
        return value

    @staticmethod
    def _sha256(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _matches_scene(self, metadata, spec):
        scene = metadata.get("scene", {})
        digest = hashlib.sha256(json.dumps(scene, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return (metadata.get("reward_version", metadata.get("version")) == spec.reward_version
                and metadata.get("object_name", metadata.get("spec", {}).get("object_name")) == spec.object_name
                and metadata.get("scene_hash") == digest
                and scene.get("train_xy_bounds") == list(self.protocol.training_bounds(spec.reward_version))
                and scene.get("max_episode_steps") == self.protocol.episode_steps(spec.reward_version))

    def _predictor(self, spec):
        # Read metadata afresh: a predictor created while the dashboard is open
        # must become selectable without restarting it. Runtime still performs
        # the authoritative tensor/source/current-scene checks before training.
        candidates = []
        root = self.repo / "logs/paper_grasping/occlusion"
        preferred = root / f"{spec.object_name}_v{spec.reward_version - 1}" / "predictor.pt"
        for path in root.rglob("*.json"):
            weight = path.with_suffix(".pt")
            if not weight.is_file():
                continue
            try:
                predictor = self._json(path)
                if (predictor.get("version") != self.protocol.ASSET_VERSION
                        or predictor.get("object_name") != spec.object_name):
                    continue
                dataset = Path(predictor["dataset_path"])
                if not dataset.is_absolute():
                    dataset = self.repo / dataset
                if not dataset.is_file():
                    dataset = path.parent / "random_positions.csv"
                metadata = self._json(dataset.with_suffix(".json"))
                if (not self._matches_scene(metadata, spec)
                        or predictor.get("scene_hash") != metadata.get("scene_hash")
                        or metadata.get("kind") != "random_positions"
                        or predictor.get("dataset_sha256") != metadata.get("csv_sha256")
                        or self._sha256(dataset) != metadata.get("csv_sha256")
                        or not predictor.get("state_hash") or not predictor.get("code")):
                    continue
                candidates.append(((weight != preferred, str(weight)), weight))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
        if candidates:
            return str(min(candidates)[1])
        # Retain support for predictors archived inside existing runs.
        for path in (self.repo / "logs/paper_grasping/training").glob("*/20*/params/manifest.json"):
            weight = path.parent / "occlusion_predictor.pt"
            try:
                manifest = self._json(path)
                if (self._matches_scene(manifest, spec) and weight.is_file()
                        and manifest.get("files", {}).get("params/occlusion_predictor.pt") == self._sha256(weight)):
                    candidates.append(((False, str(weight)), weight))
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        return str(min(candidates)[1]) if candidates else ""

    def _pretrained_encoder(self, spec):
        candidates = []
        root = self.repo / "logs/paper_grasping/visual_pretraining" / spec.object_name / "training"
        for path in root.glob("*/encoders.json"):
            weight = path.with_suffix(".pt")
            try:
                metadata = self._json(path)
                if (metadata.get("kind") == "paper_resnet18_position_occlusion_pretrained"
                        and metadata.get("version") == 1 and self._matches_scene(metadata, spec)
                        and metadata.get("targets") == ["env_local_xy", "geometric_bbox_occlusion_ratio"]
                        and metadata.get("initialization") == "ResNet18.IMAGENET1K_V1"
                        and metadata.get("heads_transferred") is False
                        and metadata.get("vision_state_hash") and metadata.get("code")
                        and weight.is_file() and self._sha256(weight) == metadata.get("file_sha256")):
                    candidates.append(str(weight))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
        # Timestamp-named runs: pick the latest completed matching export.
        return max(candidates) if candidates else ""

    def _dual_encoder(self, spec, visual):
        if not visual:
            return ""
        # Both pairs must retain their own baseline's vision weights.
        size = getattr(self.methods.get_method(spec.policy_variant), "TACTILE_POOL", 4)
        kind = "paper_global_tactile_1x1_v1" if size == 1 else "paper_spatial_tactile_4x4_v1"
        reference = self._json(Path(visual).with_suffix(".json"))
        folder = "exports_1x1" if size == 1 else "exports"
        root = self.repo / "logs/paper_grasping/tactile_pretraining" / folder
        for path in sorted(root.glob(f"*/{spec.object_name}/encoders.json"), reverse=True):
            try:
                marker = self._json(path.parents[1] / "complete.json")
                metadata = self._json(path)
                weight = path.with_suffix(".pt")
                if (marker.get("test_only") is False and set(marker["objects"]) == set(OBJECT_LABELS)
                        and marker.get("pool_size", 4) == size and metadata.get("pool_size", 4) == size
                        and metadata.get("kind") == kind
                        and (size != 1 or metadata.get("initial_hash") == reference.get("tactile_state_hash"))
                        and metadata.get("mode") == "dual" and metadata.get("test_only") is False
                        and metadata.get("targets") == ["area", "center", "depth", "map"]
                        and metadata.get("initial_hash") and metadata.get("state_hash")
                        and metadata["initial_hash"] != metadata["state_hash"]
                        and metadata.get("vision_state_hash") == reference["vision_state_hash"]
                        and metadata.get("scene_hash") == reference["scene_hash"]
                        and self._matches_scene(metadata, spec)
                        and self._sha256(weight) == metadata.get("file_sha256")):
                    return str(weight)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
        return ""

    def defaults(self, task):
        if task not in self.tasks:
            raise ValueError("任务不在当前 Paper 注册表中")
        spec = self.tasks[task]
        need_predictor = self.methods.requires_occlusion_predictor(spec)
        method = self.methods.get_method(spec.policy_variant)
        need_encoder = method is not None and getattr(method, "PRETRAINED_VISUAL", False)
        result = dict(task=task, seed=42, num_envs=128, timesteps=200000,
                      artifact_mode="auto", encoder_artifact=self._pretrained_encoder(spec) if need_encoder else "",
                      occlusion_predictor=self._predictor(spec) if need_predictor else "",
                      needs_predictor=need_predictor, needs_pretrained_encoder=need_encoder)
        # Omitting --encoder_artifact uses PaperGraspCfg.encoder_seed=42:
        # fixed ImageNet vision and seed=43 touch, independent of policy seed.
        errors = []
        dual = getattr(method, "SPATIAL_TACTILE", None) == "dual"
        if dual and not result["encoder_artifact"]:
            errors.append(f"尚未找到 {spec.object_name} 对应的视觉预训练权重。")
        if dual and result["encoder_artifact"]:
            result["encoder_artifact"] = self._dual_encoder(spec, result["encoder_artifact"])
            if not result["encoder_artifact"]:
                pair = "A2（1×1）" if getattr(method, "TACTILE_POOL", 4) == 1 else "B2（4×4）"
                errors.append(f"尚未找到 {spec.object_name} 匹配的 {pair} 权重，请完成三物体触觉预训练和导出。")
        if need_predictor and not result["occlusion_predictor"]:
            errors.append(f"尚未找到 {spec.object_name} v{spec.reward_version - 1} 遮挡预测器。"
                          "请先完成该物体的预测器训练，再点击重新匹配。")
        if need_encoder and not result["encoder_artifact"] and not dual:
            errors.append(f"尚未找到 {spec.object_name} 的XY/几何遮挡双目标预训练编码器。"
                          "请先采集静态位置数据并完成视觉预训练，再点击重新匹配。")
        result["artifacts_ready"] = not errors
        result["artifact_error"] = " ".join(errors)
        return result

    def validate(self, data):
        task = str(data.get("task", ""))
        if task not in self.tasks:
            raise ValueError("请选择已注册的当前 Paper 任务")
        # Existing queue/API configurations with explicit paths keep their
        # original inputs; new UI jobs resolve on the server, not hidden fields.
        automatic = data.get("artifact_mode") == "auto" or not any(
            data.get(key) for key in ("encoder_artifact", "occlusion_predictor"))
        if automatic:
            resolved = self.defaults(task)
            if not resolved["artifacts_ready"]:
                raise ValueError(resolved["artifact_error"])
            data = dict(data, encoder_artifact=resolved["encoder_artifact"],
                        occlusion_predictor=resolved["occlusion_predictor"])
        out = {"task": task, "name": str(data.get("name", "")).strip()[:100] or task.removeprefix("TacEx-Paper-")}
        out["artifact_mode"] = "auto" if automatic else "explicit"
        for key, low, high in (("seed", 0, 2147483647), ("num_envs", 1, 16384), ("timesteps", 1, 1000000000)):
            value = data.get(key)
            if isinstance(value, bool) or str(value) != str(int(value)):
                raise ValueError(f"{key} 必须是整数")
            out[key] = int(value)
            if not low <= out[key] <= high:
                raise ValueError(f"{key} 超出允许范围")
        for key in ("encoder_artifact", "occlusion_predictor"):
            value = str(data.get(key, "")).strip()
            if value:
                path = Path(value).expanduser()
                path = (self.repo / path).resolve() if not path.is_absolute() else path.resolve()
                if not path.is_file():
                    raise ValueError(f"文件不存在：{path}")
                value = str(path)
            out[key] = value
        if self.methods.requires_occlusion_predictor(self.tasks[task]) and not out["occlusion_predictor"]:
            raise ValueError("此任务必须提供遮挡预测器")
        method = self.methods.get_method(self.tasks[task].policy_variant)
        if method is not None and getattr(method, "PRETRAINED_VISUAL", False) and not out["encoder_artifact"]:
            raise ValueError("此任务必须提供双目标预训练编码器")
        if getattr(method, "SPATIAL_TACTILE", None) and not automatic:
            sidecar = Path(out["encoder_artifact"]).with_suffix(".json")
            if not sidecar.exists():
                raise ValueError("空间触觉任务需要带元数据的导出权重")
            meta = self._json(sidecar)
            expected = "paper_resnet18_position_occlusion_pretrained"
            if method.SPATIAL_TACTILE == "dual":
                size = getattr(method, "TACTILE_POOL", 4)
                expected = "paper_global_tactile_1x1_v1" if size == 1 else "paper_spatial_tactile_4x4_v1"
                if meta.get("pool_size", 4) != size:
                    raise ValueError("触觉 CNN 池化尺寸与任务不匹配")
            if (meta.get("kind") != expected or meta.get("test_only") or not self._matches_scene(meta, self.tasks[task])
                    or meta.get("file_sha256") != self._sha256(Path(out["encoder_artifact"]))):
                raise ValueError("编码器类型、物体或文件摘要不匹配")
        estimate = float(data.get("estimate_minutes") or 0)
        if not 0 <= estimate <= 525600:
            raise ValueError("预计分钟数超出范围")
        out["estimate_minutes"] = estimate
        return out

    def command(self, config):
        args = [self.python, "-u", "scripts/paper_grasping/train.py", "--task", config["task"],
                "--num_envs", str(config["num_envs"]), "--timesteps", str(config["timesteps"]),
                "--seed", str(config["seed"]), "--headless"]
        for flag in ("encoder_artifact", "occlusion_predictor"):
            if config.get(flag):
                args.extend(["--" + flag, config[flag]])
        return args

    def public(self):
        return {"tasks": sorted(self.tasks), "python": self.python,
                "task_options": self.task_options,
                "repo": str(self.repo), "entry": "scripts/paper_grasping/train.py"}

    def display_command(self, config):
        return shlex.join(self.command(config))
