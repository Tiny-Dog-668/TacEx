"""Bounded auxiliary camera products; RGB has already been captured separately."""

import re
from ..bbox import BBoxReader


class CameraBatchBBoxReader(BBoxReader):
    def __init__(self, env, env_ids):
        import omni.replicator.core as rep

        self.records, self.products = [], []
        required = set(env_ids)
        try:
            for path in env.third_person_camera._view.prim_paths:
                match = re.search(r'/env_(\d+)/', str(path))
                if match is None:
                    raise ValueError(f'Cannot resolve camera lane: {path}')
                env_id = int(match.group(1))
                if env_id not in required:
                    continue
                product = rep.create.render_product(str(path), resolution=(224, 224), force_new=True)
                self.products.append(product)
                annotator = rep.AnnotatorRegistry.get_annotator('bounding_box_3d',
                    init_params={'semanticTypes': ['class']})
                annotator.attach([product.path])
                self.records.append((env_id, annotator, product.path))
            if {r[0] for r in self.records} != required:
                raise ValueError('Incomplete auxiliary camera batch')
        except BaseException:
            self.close()
            raise

    def close(self):
        super().close()
        self.records.clear()
        for product in self.products:
            product.destroy()
        self.products.clear()
