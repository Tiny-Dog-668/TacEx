"""Strict per-camera Replicator bbox labels; no fallback for missing annotations."""

import math
import re


class BBoxReader:
    def __init__(self, env):
        import omni.replicator.core as rep

        self.records = []
        paths = env.third_person_camera._view.prim_paths
        for path in paths:
            match = re.search(r"/env_(\d+)/", str(path))
            if match is None:
                raise ValueError(f"Cannot resolve camera environment: {path}")
            env_id = int(match.group(1))
            product = rep.create.render_product(str(path), resolution=(224, 224))
            product_path = product if isinstance(product, str) else product.path
            annotator = rep.AnnotatorRegistry.get_annotator("bounding_box_3d",
                                                           init_params={"semanticTypes": ["class"]})
            annotator.attach([product_path])
            self.records.append((env_id, annotator, product_path))
        if {record[0] for record in self.records} != set(range(env.num_envs)):
            raise ValueError("Missing or duplicate per-env bbox cameras")

    def read(self, required):
        values = {}
        for env_id, annotator, _ in self.records:
            if env_id not in required:
                continue
            output = annotator.get_data()
            data = output.get("data") if isinstance(output, dict) else output
            info = output.get("info", {}) if isinstance(output, dict) else {}
            paths = info.get("primPaths", output.get("primPaths", []) if isinstance(output, dict) else [])
            target = f"/World/envs/env_{env_id}/can"
            found = []
            for index, path in enumerate(paths):
                if str(path) == target or str(path).startswith(target + "/"):
                    ratio = float(data[index]["occlusionRatio"])
                    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
                        raise ValueError(f"Invalid bbox occlusion at {required[env_id]}: {ratio}")
                    found.append(ratio)
            if not found:
                raise RuntimeError(f"Missing bbox occlusion at env={env_id}, position={required[env_id]}")
            values[env_id] = max(found)
        if set(values) != set(required):
            raise RuntimeError("Incomplete bbox camera annotations")
        return values

    def close(self):
        for _, annotator, product in self.records:
            annotator.detach([product])
