import random
import torch.nn as nn

from models.modules.self_occlusion import SelfOcclusionGenerator
from models.modules.geometry_aware_oia import GeometryAwareOIA


def _safe_get(cfg, name, default):
    if cfg is None:
        return default
    value = getattr(cfg, name, default)
    return default if value is None else value


class HybridOcclusionGenerator(nn.Module):
    """
    Mutually exclusive hybrid occlusion.

    For each forward call / image batch:
        either lower-body rectangle
        or realistic object OIA

    It never applies both to the same image.
    """

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        hybrid_cfg = getattr(cfg.model, "hybrid_occlusion", None)

        self.object_prob = float(_safe_get(hybrid_cfg, "object_prob", 0.30))
        self.rectangle_prob = float(_safe_get(hybrid_cfg, "rectangle_prob", 0.70))

        total = self.object_prob + self.rectangle_prob
        if total <= 0:
            self.object_prob = 0.0
            self.rectangle_prob = 1.0
        else:
            self.object_prob = self.object_prob / total
            self.rectangle_prob = self.rectangle_prob / total

        self.rectangle_generator = SelfOcclusionGenerator(cfg)
        self.object_generator = GeometryAwareOIA(cfg)

    def set_epoch(self, epoch, max_epochs=None):
        if hasattr(self.rectangle_generator, "set_epoch"):
            self.rectangle_generator.set_epoch(epoch, max_epochs)

        if hasattr(self.object_generator, "set_epoch"):
            self.object_generator.set_epoch(epoch, max_epochs)

    def forward(self, images):
        if random.random() < self.object_prob:
            return self.object_generator(images)

        return self.rectangle_generator(images)