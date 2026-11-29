import os
import random
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF


def _cfg_get(cfg, name, default):
    if cfg is None:
        return default
    value = getattr(cfg, name, default)
    return default if value is None else value


def _norm_name(x: str) -> str:
    return str(x).lower().replace("-", "_").replace(" ", "_")


class GeometryAwareOIA(nn.Module):
    """
    Geometry-aware Occlusion Instance Augmentation.

    Input:
        images: normalized image tensor [B, 3, H, W]

    Output:
        occ_images: normalized image tensor [B, 3, H, W]
        pixel_visible_mask: [B, H, W], where:
            1 = visible body/background
            0 = occluded region

    Design:
        - Uses object crops from occluder bank.
        - Places objects mostly in lower-body / side-lower-body regions.
        - Keeps clean/occluded paired training compatible with TOR-ReID.
    """

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg

        self.occ_cfg = getattr(cfg.model, "self_occlusion", None)
        self.oia_cfg = getattr(cfg.model, "realistic_oia", None)

        self.prob = float(_cfg_get(self.occ_cfg, "prob", _cfg_get(self.oia_cfg, "prob", 0.45)))

        self.root = str(
            _cfg_get(
                self.oia_cfg,
                "occluder_root",
                _cfg_get(self.occ_cfg, "occluder_root", "./data/occluder_bank"),
            )
        )

        self.use_coco_objects = bool(
            _cfg_get(
                self.oia_cfg,
                "use_coco_objects",
                _cfg_get(self.occ_cfg, "use_coco_objects", True),
            )
        )

        self.use_reid_crops = bool(
            _cfg_get(
                self.oia_cfg,
                "use_reid_crops",
                _cfg_get(self.occ_cfg, "use_reid_crops", False),
            )
        )

        self.max_cache = int(
            _cfg_get(
                self.oia_cfg,
                "max_cache",
                _cfg_get(self.occ_cfg, "max_cache", 1000),
            )
        )

        self.hflip_prob = float(
            _cfg_get(
                self.oia_cfg,
                "hflip_prob",
                _cfg_get(self.occ_cfg, "hflip_prob", 0.5),
            )
        )

        self.auto_mask_background = bool(
            _cfg_get(
                self.oia_cfg,
                "auto_mask_background",
                _cfg_get(self.occ_cfg, "auto_mask_background", True),
            )
        )

        self.bg_threshold = float(
            _cfg_get(
                self.oia_cfg,
                "bg_threshold",
                _cfg_get(self.occ_cfg, "bg_threshold", 0.08),
            )
        )

        self.alpha_min = float(_cfg_get(self.oia_cfg, "alpha_min", 0.90))
        self.alpha_max = float(_cfg_get(self.oia_cfg, "alpha_max", 1.00))

        self.min_visible_ratio = float(
            _cfg_get(self.oia_cfg, "min_visible_ratio", 0.50)
        )

        self.max_occluded_ratio = float(
            _cfg_get(self.oia_cfg, "max_occluded_ratio", 0.45)
        )

        self.lower_body_prob = float(_cfg_get(self.oia_cfg, "lower_body_prob", 0.55))
        self.side_body_prob = float(_cfg_get(self.oia_cfg, "side_body_prob", 0.25))
        self.mid_body_prob = float(_cfg_get(self.oia_cfg, "mid_body_prob", 0.15))
        self.random_prob = float(_cfg_get(self.oia_cfg, "random_prob", 0.05))

        allowed_classes = _cfg_get(self.oia_cfg, "allowed_classes", [])
        self.allowed_classes = set(_norm_name(x) for x in allowed_classes)

        self.strict_class_filter = bool(
            _cfg_get(self.oia_cfg, "strict_class_filter", False)
        )

        mean = _cfg_get(self.oia_cfg, "mean", None)
        std = _cfg_get(self.oia_cfg, "std", None)

        if mean is None:
            mean = [0.485, 0.456, 0.406]
        if std is None:
            std = [0.229, 0.224, 0.225]

        self.register_buffer(
            "mean",
            torch.tensor(mean, dtype=torch.float32).view(3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(std, dtype=torch.float32).view(3, 1, 1),
            persistent=False,
        )

        self.paths = self._collect_paths()
        self.cache = {}

        if len(self.paths) == 0:
            raise RuntimeError(
                f"No occluder images found under root={self.root}. "
                f"Expected folders such as coco_objects/ or reid_crops/."
            )

    def _collect_paths(self) -> List[str]:
        root = Path(self.root)

        search_roots = []

        if self.use_coco_objects:
            p = root / "coco_objects"
            search_roots.append(p if p.exists() else root)

        if self.use_reid_crops:
            p = root / "reid_crops"
            search_roots.append(p if p.exists() else root)

        if not search_roots:
            search_roots = [root]

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        all_paths = []

        for sr in search_roots:
            if not sr.exists():
                continue

            for p in sr.rglob("*"):
                if p.suffix.lower() in exts:
                    all_paths.append(str(p))

        all_paths = sorted(set(all_paths))

        if not self.allowed_classes:
            return all_paths

        filtered = []
        for p in all_paths:
            p_norm = _norm_name(p)
            if any(cls in p_norm for cls in self.allowed_classes):
                filtered.append(p)

        if len(filtered) == 0 and not self.strict_class_filter:
            print(
                "[GeometryAwareOIA] WARNING: no filenames/folders matched allowed_classes. "
                "Falling back to all occluder crops."
            )
            return all_paths

        return filtered

    def _load_occluder(self, path: str, device) -> Tuple[torch.Tensor, torch.Tensor]:
        if path in self.cache:
            rgb, alpha = self.cache[path]
            return rgb.to(device), alpha.to(device)

        img = Image.open(path).convert("RGBA")
        rgba = TF.to_tensor(img)

        rgb = rgba[:3].float()
        alpha = rgba[3:4].float()

        # If alpha is fully opaque, optionally infer foreground mask from background color.
        if self.auto_mask_background and float(alpha.mean()) > 0.98:
            alpha = self._infer_alpha_from_background(rgb)

        # Avoid completely empty masks.
        if float(alpha.mean()) < 0.01:
            alpha = torch.ones_like(alpha)

        if len(self.cache) < self.max_cache:
            self.cache[path] = (rgb.cpu(), alpha.cpu())

        return rgb.to(device), alpha.to(device)

    def _infer_alpha_from_background(self, rgb: torch.Tensor) -> torch.Tensor:
        _, h, w = rgb.shape

        corner = max(2, min(h, w) // 12)

        patches = [
            rgb[:, :corner, :corner],
            rgb[:, :corner, -corner:],
            rgb[:, -corner:, :corner],
            rgb[:, -corner:, -corner:],
        ]

        bg = torch.cat([p.reshape(3, -1) for p in patches], dim=1).median(dim=1)[0]
        bg = bg.view(3, 1, 1)

        dist = torch.sqrt(((rgb - bg) ** 2).sum(dim=0, keepdim=True) + 1e-6)
        alpha = (dist > self.bg_threshold).float()

        # Smooth mask edges slightly.
        alpha = F.avg_pool2d(alpha.unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze(0)
        alpha = alpha.clamp(0.0, 1.0)

        return alpha

    def _sample_case(self) -> str:
        probs = [
            ("lower", self.lower_body_prob),
            ("side", self.side_body_prob),
            ("middle", self.mid_body_prob),
            ("random", self.random_prob),
        ]

        total = sum(p for _, p in probs)
        r = random.random() * max(total, 1e-6)

        acc = 0.0
        for name, p in probs:
            acc += p
            if r <= acc:
                return name

        return "lower"

    def _sample_size_and_position(self, H: int, W: int) -> Tuple[int, int, int, int]:
        case = self._sample_case()

        if case == "lower":
            oh = int(random.uniform(0.30, 0.58) * H)
            ow = int(random.uniform(0.35, 0.95) * W)

            y_min = int(0.48 * H)
            y_max = max(y_min, H - oh)
            y = random.randint(y_min, y_max) if y_max > y_min else max(0, H - oh)

            x_min = -int(0.15 * ow)
            x_max = W - int(0.85 * ow)
            x = random.randint(x_min, x_max) if x_max > x_min else 0

        elif case == "side":
            oh = int(random.uniform(0.35, 0.75) * H)
            ow = int(random.uniform(0.35, 0.75) * W)

            y_min = int(0.32 * H)
            y_max = max(y_min, H - oh)
            y = random.randint(y_min, y_max) if y_max > y_min else max(0, H - oh)

            if random.random() < 0.5:
                x = random.randint(-int(0.45 * ow), int(0.08 * W))
            else:
                x = random.randint(int(0.65 * W), W - int(0.20 * ow))

        elif case == "middle":
            oh = int(random.uniform(0.25, 0.50) * H)
            ow = int(random.uniform(0.30, 0.80) * W)

            y_min = int(0.30 * H)
            y_max = max(y_min, int(0.70 * H) - oh)
            y = random.randint(y_min, y_max) if y_max > y_min else int(0.40 * H)

            x_min = -int(0.10 * ow)
            x_max = W - int(0.90 * ow)
            x = random.randint(x_min, x_max) if x_max > x_min else 0

        else:
            oh = int(random.uniform(0.20, 0.60) * H)
            ow = int(random.uniform(0.25, 0.90) * W)

            y = random.randint(0, max(0, H - oh))
            x = random.randint(-int(0.10 * ow), max(0, W - int(0.90 * ow)))

        oh = max(8, min(oh, H))
        ow = max(8, min(ow, W))

        return x, y, ow, oh

    def _resize_occluder(
        self,
        rgb: torch.Tensor,
        alpha: torch.Tensor,
        target_h: int,
        target_w: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rgb = rgb.unsqueeze(0)
        alpha = alpha.unsqueeze(0)

        rgb = F.interpolate(
            rgb,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        alpha = F.interpolate(
            alpha,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        return rgb.clamp(0.0, 1.0), alpha.clamp(0.0, 1.0)

    def forward(self, images: torch.Tensor):
        if images.dim() != 4:
            raise ValueError(f"Expected images [B,3,H,W], got {images.shape}")

        B, C, H, W = images.shape
        device = images.device

        occ_images = images.clone()
        pixel_visible_mask = torch.ones((B, H, W), device=device, dtype=images.dtype)

        if random.random() > self.prob:
            return occ_images, pixel_visible_mask

        for b in range(B):
            path = random.choice(self.paths)

            rgb, alpha = self._load_occluder(path, device=device)

            if random.random() < self.hflip_prob:
                rgb = torch.flip(rgb, dims=[2])
                alpha = torch.flip(alpha, dims=[2])

            x, y, ow, oh = self._sample_size_and_position(H, W)
            rgb, alpha = self._resize_occluder(rgb, alpha, oh, ow)

            global_alpha = random.uniform(self.alpha_min, self.alpha_max)
            alpha = (alpha * global_alpha).clamp(0.0, 1.0)

            # Compute valid overlap.
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(W, x + ow)
            y2 = min(H, y + oh)

            if x2 <= x1 or y2 <= y1:
                continue

            ox1 = x1 - x
            oy1 = y1 - y
            ox2 = ox1 + (x2 - x1)
            oy2 = oy1 + (y2 - y1)

            rgb_crop = rgb[:, oy1:oy2, ox1:ox2]
            alpha_crop = alpha[:, oy1:oy2, ox1:ox2]

            occ_ratio_new = float(alpha_crop.mean()) * ((y2 - y1) * (x2 - x1)) / float(H * W)

            current_visible = float(pixel_visible_mask[b].mean())
            current_occ = 1.0 - current_visible

            if current_occ + occ_ratio_new > self.max_occluded_ratio:
                continue

            rgb_norm = (rgb_crop - self.mean.to(device)) / self.std.to(device)

            if not torch.isfinite(rgb_norm).all():
                continue

            if not torch.isfinite(alpha_crop).all():
                continue

            region = occ_images[b, :, y1:y2, x1:x2]

            if not torch.isfinite(region).all():
                continue

            blended = region * (1.0 - alpha_crop) + rgb_norm * alpha_crop

            if not torch.isfinite(blended).all():
                continue

            occ_images[b, :, y1:y2, x1:x2] = blended

            pixel_visible_mask[b, y1:y2, x1:x2] = (
                pixel_visible_mask[b, y1:y2, x1:x2] * (1.0 - alpha_crop.squeeze(0))
            )

            if float(pixel_visible_mask[b].mean()) < self.min_visible_ratio:
                # Too severe. Revert this sample to clean.
                occ_images[b] = images[b]
                pixel_visible_mask[b].fill_(1.0)
        occ_images = torch.nan_to_num(
            occ_images,
            nan=0.0,
            posinf=5.0,
            neginf=-5.0,
        )

        pixel_visible_mask = torch.nan_to_num(
            pixel_visible_mask,
            nan=1.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        return occ_images, pixel_visible_mask