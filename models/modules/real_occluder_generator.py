import os
import random
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def _list_images(root):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
    paths = []

    if root is None or not os.path.isdir(root):
        return paths

    for dirpath, _, files in os.walk(root):
        for fname in files:
            if fname.lower().endswith(exts):
                paths.append(os.path.join(dirpath, fname))

    paths.sort()
    return paths


class RealOccluderGenerator(nn.Module):
    """
    Real object occlusion generator.

    It pastes occluder crops from an occluder bank onto training images
    and returns the corresponding synthetic occlusion mask.

    Expected interface:
        occluded_images, pixel_occ_mask = generator(images)

    This matches SelfOcclusionGenerator and therefore works with the existing
    dual-branch TOR-ReID training logic.
    """

    def __init__(self, cfg):
        super().__init__()

        occ_cfg = cfg.model.self_occlusion

        self.enabled = bool(getattr(occ_cfg, "enabled", False))
        self.prob = float(getattr(occ_cfg, "prob", 0.5))

        self.occluder_root = str(
            getattr(occ_cfg, "occluder_root", "./data/occluder_bank")
        )

        self.use_coco_objects = bool(getattr(occ_cfg, "use_coco_objects", True))
        self.use_reid_crops = bool(getattr(occ_cfg, "use_reid_crops", False))

        self.coco_dir = os.path.join(self.occluder_root, "coco_objects")
        self.reid_dir = os.path.join(self.occluder_root, "reid_crops")

        self.min_area = float(getattr(occ_cfg, "min_area", 0.05))
        self.max_area = float(getattr(occ_cfg, "max_area", 0.35))
        self.min_aspect = float(getattr(occ_cfg, "min_aspect", 0.25))
        self.max_aspect = float(getattr(occ_cfg, "max_aspect", 4.0))

        self.alpha_min = float(getattr(occ_cfg, "patch_alpha_min", 0.90))
        self.alpha_max = float(getattr(occ_cfg, "patch_alpha_max", 1.00))

        self.blur_patch = bool(getattr(occ_cfg, "blur_patch", False))
        self.hflip_prob = float(getattr(occ_cfg, "hflip_prob", 0.5))

        self.auto_mask_background = bool(
            getattr(occ_cfg, "auto_mask_background", False)
        )
        self.bg_threshold = float(getattr(occ_cfg, "bg_threshold", 0.08))

        self.max_cache = int(getattr(occ_cfg, "max_cache", 1000))
        self.cache = OrderedDict()

        # These should match the normalization used in your ReID transform.
        mean = getattr(occ_cfg, "mean", None)
        std = getattr(occ_cfg, "std", None)

        if mean is None:
            mean = [0.485, 0.456, 0.406]

        if std is None:
            std = [0.229, 0.224, 0.225]

        if not isinstance(mean, (list, tuple)) or len(mean) != 3:
            raise ValueError(
                f"model.self_occlusion.mean must be a list/tuple of 3 values, got: {mean}"
            )

        if not isinstance(std, (list, tuple)) or len(std) != 3:
            raise ValueError(
                f"model.self_occlusion.std must be a list/tuple of 3 values, got: {std}"
            )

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

        paths = []

        if self.use_coco_objects:
            paths.extend(_list_images(self.coco_dir))

        if self.use_reid_crops:
            paths.extend(_list_images(self.reid_dir))

        self.occluder_paths = paths

        if len(self.occluder_paths) == 0:
            raise RuntimeError(
                "No occluder images found. Checked: "
                f"{self.coco_dir} and {self.reid_dir}. "
                "Set model.self_occlusion.occluder_root correctly."
            )

    def _load_occluder(self, path):
        if path in self.cache:
            img, mask = self.cache.pop(path)
            self.cache[path] = (img, mask)
            return img, mask

        pil = Image.open(path).convert("RGBA")
        rgba = torch.from_numpy(
            __import__("numpy").array(pil)
        ).float() / 255.0

        rgba = rgba.permute(2, 0, 1)  # [4,H,W]

        rgb = rgba[:3]
        alpha = rgba[3:4]

        # If real alpha exists, use it.
        if alpha.max() > 0.05 and alpha.min() < 0.95:
            mask = (alpha > 0.05).float()

        else:
            if self.auto_mask_background:
                # Estimate background color from image corners.
                _, H, W = rgb.shape

                corners = torch.stack(
                    [
                        rgb[:, 0, 0],
                        rgb[:, 0, W - 1],
                        rgb[:, H - 1, 0],
                        rgb[:, H - 1, W - 1],
                    ],
                    dim=0,
                )

                bg = corners.mean(dim=0).view(3, 1, 1)
                diff = (rgb - bg).abs().mean(dim=0, keepdim=True)
                mask = (diff > self.bg_threshold).float()

                if mask.sum() < 16:
                    mask = torch.ones_like(alpha)
            else:
                mask = torch.ones_like(alpha)

        # Normalize occluder RGB because training images are already normalized.
        rgb = (rgb - self.mean.cpu()) / self.std.cpu()

        if len(self.cache) >= self.max_cache:
            self.cache.popitem(last=False)

        self.cache[path] = (rgb, mask)
        return rgb, mask

    def _sample_box(self, H, W):
        area = H * W

        for _ in range(30):
            target_area = random.uniform(self.min_area, self.max_area) * area
            aspect = random.uniform(self.min_aspect, self.max_aspect)

            occ_h = int(round((target_area * aspect) ** 0.5))
            occ_w = int(round((target_area / aspect) ** 0.5))

            if 4 <= occ_h < H and 4 <= occ_w < W:
                y1 = random.randint(0, H - occ_h)
                x1 = random.randint(0, W - occ_w)
                return y1, x1, occ_h, occ_w

        occ_h = max(4, H // 4)
        occ_w = max(4, W // 4)
        y1 = random.randint(0, H - occ_h)
        x1 = random.randint(0, W - occ_w)
        return y1, x1, occ_h, occ_w

    def forward(self, images):
        if (not self.training) or (not self.enabled):
            return images, None

        B, C, H, W = images.shape
        device = images.device

        out = images.clone()
        mask = torch.zeros((B, 1, H, W), device=device, dtype=images.dtype)

        for b in range(B):
            if random.random() > self.prob:
                continue

            path = random.choice(self.occluder_paths)
            occ_rgb, occ_mask = self._load_occluder(path)

            occ_rgb = occ_rgb.to(device=device, dtype=images.dtype)
            occ_mask = occ_mask.to(device=device, dtype=images.dtype)

            if random.random() < self.hflip_prob:
                occ_rgb = torch.flip(occ_rgb, dims=[2])
                occ_mask = torch.flip(occ_mask, dims=[2])

            y1, x1, occ_h, occ_w = self._sample_box(H, W)

            occ_rgb = F.interpolate(
                occ_rgb.unsqueeze(0),
                size=(occ_h, occ_w),
                mode="bilinear",
                align_corners=False,
            )[0]

            occ_mask = F.interpolate(
                occ_mask.unsqueeze(0),
                size=(occ_h, occ_w),
                mode="nearest",
            )[0]

            if self.blur_patch:
                occ_rgb = F.avg_pool2d(
                    occ_rgb.unsqueeze(0),
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )[0]

            alpha = random.uniform(self.alpha_min, self.alpha_max)
            occ_mask = occ_mask.clamp(0.0, 1.0) * alpha

            target = out[b, :, y1:y1 + occ_h, x1:x1 + occ_w]

            out[b, :, y1:y1 + occ_h, x1:x1 + occ_w] = (
                occ_mask * occ_rgb + (1.0 - occ_mask) * target
            )

            mask[b, :, y1:y1 + occ_h, x1:x1 + occ_w] = torch.maximum(
                mask[b, :, y1:y1 + occ_h, x1:x1 + occ_w],
                (occ_mask > 0.1).float(),
            )

        return out, mask