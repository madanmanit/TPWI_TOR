import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_get(cfg, name, default):
    if cfg is None:
        return default
    value = getattr(cfg, name, default)
    return default if value is None else value


class ShapePriorFreestyleOcclusion(nn.Module):
    """
    Shape-prior freestyle occlusion generator.

    It generates one irregular/object-like synthetic occlusion per image.

    Output:
        occ_images: [B, 3, H, W]
        pixel_visible_mask: [B, H, W]
            1 = visible
            0 = occluded

    This is designed for paired clean/occluded ReID training.
    """

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        occ_cfg = getattr(cfg.model, "self_occlusion", None)
        free_cfg = getattr(cfg.model, "freestyle_occlusion", None)

        self.enabled = bool(_safe_get(occ_cfg, "enabled", True))

        self.base_prob = float(
            _safe_get(free_cfg, "prob", _safe_get(occ_cfg, "prob", 0.38))
        )

        # Shape probabilities
        self.vehicle_prob = float(_safe_get(free_cfg, "vehicle_prob", 0.30))
        self.bicycle_prob = float(_safe_get(free_cfg, "bicycle_prob", 0.20))
        self.vertical_prob = float(_safe_get(free_cfg, "vertical_prob", 0.15))
        self.blob_prob = float(_safe_get(free_cfg, "blob_prob", 0.20))
        self.side_person_prob = float(_safe_get(free_cfg, "side_person_prob", 0.10))
        self.random_blob_prob = float(_safe_get(free_cfg, "random_blob_prob", 0.05))

        # Placement probabilities
        self.lower_body_prob = float(_safe_get(free_cfg, "lower_body_prob", 0.60))
        self.side_body_prob = float(_safe_get(free_cfg, "side_body_prob", 0.20))
        self.mid_lower_prob = float(_safe_get(free_cfg, "mid_lower_prob", 0.15))
        self.random_place_prob = float(_safe_get(free_cfg, "random_place_prob", 0.05))

        # Area/size controls
        self.min_area = float(_safe_get(free_cfg, "min_area", 0.035))
        self.max_area = float(_safe_get(free_cfg, "max_area", 0.18))

        self.max_occluded_ratio = float(_safe_get(free_cfg, "max_occluded_ratio", 0.35))
        self.min_visible_ratio = float(_safe_get(free_cfg, "min_visible_ratio", 0.55))
        self.max_attempts = int(_safe_get(free_cfg, "max_attempts", 10))
        self.min_mask_ratio_in_box = float(_safe_get(free_cfg, "min_mask_ratio_in_box", 0.12))
        self.min_occluded_ratio = float(_safe_get(free_cfg, "min_occluded_ratio", 0.02))
        self.min_box_h_ratio = float(_safe_get(free_cfg, "min_box_h_ratio", 0.18))
        self.min_box_w_ratio = float(_safe_get(free_cfg, "min_box_w_ratio", 0.28))

        # Irregularity control
        self.noise_keep_low = float(_safe_get(free_cfg, "noise_keep_low", 0.10))
        self.noise_keep_high = float(_safe_get(free_cfg, "noise_keep_high", 0.28))

        # Post-processing kernels for better connectivity
        self.post_max_kernel = int(_safe_get(free_cfg, "post_max_kernel", 5))
        self.post_avg_kernel = int(_safe_get(free_cfg, "post_avg_kernel", 7))
        self.post_threshold = float(_safe_get(free_cfg, "post_threshold", 0.18))

        # Fill probabilities
        self.constant_fill_prob = float(_safe_get(free_cfg, "constant_fill_prob", 0.35))
        self.lowfreq_noise_prob = float(_safe_get(free_cfg, "lowfreq_noise_prob", 0.35))
        self.blur_patch_prob = float(_safe_get(free_cfg, "blur_patch_prob", 0.20))
        self.local_patch_prob = float(_safe_get(free_cfg, "local_patch_prob", 0.10))

        self.fill_value = float(_safe_get(free_cfg, "fill_value", 0.0))
        self.noise_scale = float(_safe_get(free_cfg, "noise_scale", 1.0))

        # Mask smoothing
        self.smooth_mask = bool(_safe_get(free_cfg, "smooth_mask", True))
        self.mask_smooth_kernel = int(_safe_get(free_cfg, "mask_smooth_kernel", 7))

        # Curriculum
        self.curriculum_enabled = bool(_safe_get(free_cfg, "curriculum_enabled", True))
        self.curriculum_start_epoch = int(_safe_get(free_cfg, "curriculum_start_epoch", 1))
        self.curriculum_end_epoch = int(_safe_get(free_cfg, "curriculum_end_epoch", 90))

        self.start_prob_scale = float(_safe_get(free_cfg, "start_prob_scale", 0.60))
        self.end_prob_scale = float(_safe_get(free_cfg, "end_prob_scale", 1.00))

        self.start_area_scale = float(_safe_get(free_cfg, "start_area_scale", 0.60))
        self.end_area_scale = float(_safe_get(free_cfg, "end_area_scale", 1.00))

        self.current_epoch = 1

    def set_epoch(self, epoch, max_epochs=None):
        self.current_epoch = int(epoch)

    def _curriculum_alpha(self):
        if not self.curriculum_enabled:
            return 1.0

        start_e = self.curriculum_start_epoch
        end_e = self.curriculum_end_epoch

        if end_e <= start_e:
            return 1.0

        if self.current_epoch <= start_e:
            return 0.0

        if self.current_epoch >= end_e:
            return 1.0

        return float(self.current_epoch - start_e) / float(end_e - start_e)

    def _current_params(self):
        alpha = self._curriculum_alpha()

        prob_scale = self.start_prob_scale + alpha * (
            self.end_prob_scale - self.start_prob_scale
        )
        area_scale = self.start_area_scale + alpha * (
            self.end_area_scale - self.start_area_scale
        )

        prob = self.base_prob * prob_scale
        min_area = self.min_area * area_scale
        max_area = self.max_area * area_scale

        min_area = max(1e-4, min(min_area, 0.8))
        max_area = max(min_area + 1e-4, min(max_area, 0.8))

        return prob, min_area, max_area

    def _sample_shape_type(self):
        choices = [
            ("vehicle", self.vehicle_prob),
            ("bicycle", self.bicycle_prob),
            ("vertical", self.vertical_prob),
            ("blob", self.blob_prob),
            ("side_person", self.side_person_prob),
            ("random_blob", self.random_blob_prob),
        ]

        total = sum(p for _, p in choices)
        r = random.random() * max(total, 1e-6)

        acc = 0.0
        for name, p in choices:
            acc += p
            if r <= acc:
                return name

        return "vehicle"

    def _sample_placement_type(self):
        choices = [
            ("lower", self.lower_body_prob),
            ("side", self.side_body_prob),
            ("mid_lower", self.mid_lower_prob),
            ("random", self.random_place_prob),
        ]

        total = sum(p for _, p in choices)
        r = random.random() * max(total, 1e-6)

        acc = 0.0
        for name, p in choices:
            acc += p
            if r <= acc:
                return name

        return "lower"

    def _sample_box(self, H, W, shape_type, min_area, max_area):
        image_area = H * W
        placement = self._sample_placement_type()

        # Shape-specific aspect priors
        if shape_type == "vehicle":
            aspect_min, aspect_max = 0.25, 0.65   # wide
            max_h_ratio = 0.42
            max_w_ratio = 0.95

        elif shape_type == "bicycle":
            aspect_min, aspect_max = 0.35, 0.85
            max_h_ratio = 0.45
            max_w_ratio = 0.90

        elif shape_type == "vertical":
            aspect_min, aspect_max = 1.8, 4.5     # tall
            max_h_ratio = 0.80
            max_w_ratio = 0.35

        elif shape_type == "side_person":
            aspect_min, aspect_max = 1.4, 3.5
            max_h_ratio = 0.75
            max_w_ratio = 0.45

        else:
            aspect_min, aspect_max = 0.6, 1.8
            max_h_ratio = 0.45
            max_w_ratio = 0.65

        for _ in range(50):
            target_area = random.uniform(min_area, max_area) * image_area
            aspect = random.uniform(aspect_min, aspect_max)

            h = int(round(math.sqrt(target_area * aspect)))
            w = int(round(math.sqrt(target_area / aspect)))

            h = max(int(self.min_box_h_ratio * H), h)
            w = max(int(self.min_box_w_ratio * W), w)

            h = max(8, min(h, int(max_h_ratio * H)))
            w = max(8, min(w, int(max_w_ratio * W)))

            if h >= H or w >= W:
                continue

            # Placement prior
            if placement == "lower":
                y_low = int(0.50 * H)
                y_high = max(y_low, H - h)
                y = random.randint(y_low, y_high) if y_high > y_low else max(0, H - h)
                x = random.randint(0, max(0, W - w))


            elif placement == "side":

                y_low = int(0.30 * H)

                y_high = max(y_low, H - h)

                y = random.randint(y_low, y_high) if y_high > y_low else max(0, H - h)

                max_x = max(0, W - w)

                if random.random() < 0.5:

                    # Left-side occluder, but still keep box inside image.

                    left_high = min(max_x, max(0, int(0.20 * W)))

                    x = random.randint(0, left_high)

                else:

                    # Right-side occluder, but still keep box inside image.

                    right_low = max(0, min(max_x, int(0.70 * W) - w))

                    x = random.randint(right_low, max_x)

            elif placement == "mid_lower":
                y_low = int(0.38 * H)
                y_high = min(max(y_low, int(0.78 * H) - h), max(0, H - h))
                y = random.randint(y_low, y_high) if y_high > y_low else int(0.45 * H)
                x = random.randint(0, max(0, W - w))

            else:
                y = random.randint(0, max(0, H - h))
                x = random.randint(0, max(0, W - w))

            return x, y, w, h

        # Safe fallback: lower body compact occluder
        h = int(0.30 * H)
        w = int(0.60 * W)
        x = random.randint(0, max(0, W - w))
        y = max(int(0.55 * H), H - h)

        return x, y, w, h

    def _ellipse_mask(self, h, w, device, cx=None, cy=None, rx=None, ry=None):
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=device),
            torch.linspace(-1.0, 1.0, w, device=device),
            indexing="ij",
        )

        if cx is None:
            cx = random.uniform(-0.25, 0.25)
        if cy is None:
            cy = random.uniform(-0.25, 0.25)
        if rx is None:
            rx = random.uniform(0.55, 1.10)
        if ry is None:
            ry = random.uniform(0.45, 1.00)

        mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
        return mask.float()

    def _make_vehicle_mask(self, h, w, device):
        mask = torch.zeros((h, w), device=device)

        # Main wide body
        y1 = int(0.22 * h)
        y2 = int(0.88 * h)
        x1 = int(0.03 * w)
        x2 = int(0.97 * w)
        mask[y1:y2, x1:x2] = 1.0

        # Rounded upper body
        top = self._ellipse_mask(
            h,
            w,
            device,
            cx=random.uniform(-0.08, 0.08),
            cy=random.uniform(-0.20, 0.02),
            rx=random.uniform(0.80, 1.15),
            ry=random.uniform(0.38, 0.60),
        )
        mask = torch.maximum(mask, top)

        # Add one extra compact blob on one side for asymmetry
        side_blob = self._ellipse_mask(
            h,
            w,
            device,
            cx=random.uniform(-0.55, 0.55),
            cy=random.uniform(0.00, 0.20),
            rx=random.uniform(0.18, 0.35),
            ry=random.uniform(0.18, 0.35),
        )
        mask = torch.maximum(mask, side_blob)

        return mask

    def _make_bicycle_mask(self, h, w, device):
        mask = torch.zeros((h, w), device=device)

        # Two wheel-like blobs
        left = self._ellipse_mask(h, w, device, cx=-0.45, cy=0.35, rx=0.26, ry=0.32)
        right = self._ellipse_mask(h, w, device, cx=0.45, cy=0.35, rx=0.26, ry=0.32)

        mask = torch.maximum(mask, left)
        mask = torch.maximum(mask, right)

        # Stronger frame/body
        for _ in range(2):
            y = random.randint(int(0.25 * h), int(0.55 * h))
            thickness = max(3, int(0.08 * h))
            mask[y:y + thickness, int(0.15 * w):int(0.85 * w)] = 1.0

        # Central blob to keep connectivity
        blob = self._ellipse_mask(
            h, w, device,
            cx=random.uniform(-0.10, 0.10),
            cy=random.uniform(-0.05, 0.15),
            rx=random.uniform(0.28, 0.45),
            ry=random.uniform(0.22, 0.38),
        )
        mask = torch.maximum(mask, blob)

        return mask

    def _make_vertical_mask(self, h, w, device):
        mask = torch.zeros((h, w), device=device)

        center = random.randint(int(0.35 * w), int(0.65 * w))
        thickness = random.randint(max(4, int(0.22 * w)), max(5, int(0.42 * w)))

        x1 = max(0, center - thickness // 2)
        x2 = min(w, center + thickness // 2)

        # Main connected vertical strip
        mask[:, x1:x2] = 1.0

        # Add a bottom blob sometimes
        if random.random() < 0.7:
            blob = self._ellipse_mask(
                h, w, device,
                cx=random.uniform(-0.05, 0.05),
                cy=random.uniform(0.35, 0.60),
                rx=random.uniform(0.20, 0.38),
                ry=random.uniform(0.28, 0.48),
            )
            mask = torch.maximum(mask, blob)

        return mask

    def _make_blob_mask(self, h, w, device):
        mask = torch.zeros((h, w), device=device)

        num_blobs = random.randint(3, 6)

        for _ in range(num_blobs):
            blob = self._ellipse_mask(
                h,
                w,
                device,
                cx=random.uniform(-0.40, 0.40),
                cy=random.uniform(-0.25, 0.35),
                rx=random.uniform(0.28, 0.65),
                ry=random.uniform(0.24, 0.60),
            )
            mask = torch.maximum(mask, blob)

        return mask

    def _make_side_person_mask(self, h, w, device):
        mask = torch.zeros((h, w), device=device)

        torso = self._ellipse_mask(
            h,
            w,
            device,
            cx=random.uniform(-0.05, 0.05),
            cy=random.uniform(0.05, 0.20),
            rx=random.uniform(0.32, 0.50),
            ry=random.uniform(0.70, 1.05),
        )

        head = self._ellipse_mask(
            h,
            w,
            device,
            cx=random.uniform(-0.02, 0.02),
            cy=random.uniform(-0.48, -0.32),
            rx=random.uniform(0.16, 0.26),
            ry=random.uniform(0.14, 0.24),
        )

        lower = self._ellipse_mask(
            h,
            w,
            device,
            cx=random.uniform(-0.03, 0.03),
            cy=random.uniform(0.50, 0.68),
            rx=random.uniform(0.22, 0.35),
            ry=random.uniform(0.25, 0.40),
        )

        mask = torch.maximum(torso, head)
        mask = torch.maximum(mask, lower)

        return mask

    def _make_mask(self, shape_type, h, w, device):
        if shape_type == "vehicle":
            mask = self._make_vehicle_mask(h, w, device)
        elif shape_type == "bicycle":
            mask = self._make_bicycle_mask(h, w, device)
        elif shape_type == "vertical":
            mask = self._make_vertical_mask(h, w, device)
        elif shape_type == "side_person":
            mask = self._make_side_person_mask(h, w, device)
        else:
            mask = self._make_blob_mask(h, w, device)

        # Add irregularity by low-res random field
        low_h = max(4, h // random.randint(7, 14))
        low_w = max(4, w // random.randint(7, 14))

        noise = torch.rand((1, 1, low_h, low_w), device=device)
        noise = F.interpolate(
            noise,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)

        # Keep more of the mask than before
        keep_thresh = random.uniform(self.noise_keep_low, self.noise_keep_high)
        keep = noise > keep_thresh
        # Keep a strong base mask and use noise only to make the boundary irregular.
        # This avoids tiny fragmented island masks.
        irregular = mask * keep.float()

        core = F.avg_pool2d(
            mask.view(1, 1, h, w),
            kernel_size=5,
            stride=1,
            padding=2,
        ).view(h, w)

        core = (core > 0.45).float()

        mask = torch.maximum(core, irregular)

        # Post-connectivity: dilation-like max pool
        kmax = self.post_max_kernel
        if kmax % 2 == 0:
            kmax += 1

        mask = F.max_pool2d(
            mask.view(1, 1, h, w),
            kernel_size=kmax,
            stride=1,
            padding=kmax // 2,
        ).view(h, w)

        # Smooth and threshold again
        kavg = self.post_avg_kernel
        if kavg % 2 == 0:
            kavg += 1

        mask = F.avg_pool2d(
            mask.view(1, 1, h, w),
            kernel_size=kavg,
            stride=1,
            padding=kavg // 2,
        ).view(h, w)

        mask = (mask > self.post_threshold).float()

        if self.smooth_mask:
            k = self.mask_smooth_kernel
            if k % 2 == 0:
                k += 1

            mask = F.avg_pool2d(
                mask.view(1, 1, h, w),
                kernel_size=k,
                stride=1,
                padding=k // 2,
            ).view(h, w)

            mask = (mask > 0.18).float()

        mask = mask.clamp(0.0, 1.0)

        # Safety fallback
        if float(mask.mean()) < self.min_mask_ratio_in_box:
            fallback = self._ellipse_mask(
                h,
                w,
                device,
                cx=random.uniform(-0.10, 0.10),
                cy=random.uniform(-0.05, 0.15),
                rx=random.uniform(0.65, 1.05),
                ry=random.uniform(0.55, 0.95),
            )
            mask = torch.maximum(mask, fallback).clamp(0.0, 1.0)

        return mask

    def _sample_fill_mode(self):
        choices = [
            ("constant", self.constant_fill_prob),
            ("lowfreq_noise", self.lowfreq_noise_prob),
            ("blur_patch", self.blur_patch_prob),
            ("local_patch", self.local_patch_prob),
        ]

        total = sum(p for _, p in choices)
        r = random.random() * max(total, 1e-6)

        acc = 0.0
        for name, p in choices:
            acc += p
            if r <= acc:
                return name

        return "constant"

    def _make_lowfreq_noise(self, C, h, w, device, dtype):
        low_h = max(2, h // random.randint(6, 12))
        low_w = max(2, w // random.randint(6, 12))

        noise = torch.empty((1, C, low_h, low_w), device=device, dtype=dtype)
        noise.normal_(mean=0.0, std=self.noise_scale)

        noise = F.interpolate(
            noise,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        return noise

    def _make_fill(self, img, x, y, w, h):
        C, H, W = img.shape
        device = img.device
        dtype = img.dtype

        mode = self._sample_fill_mode()

        if mode == "constant":
            return torch.full((C, h, w), self.fill_value, device=device, dtype=dtype)

        if mode == "lowfreq_noise":
            return self._make_lowfreq_noise(C, h, w, device, dtype)

        if mode == "blur_patch":
            src_x = random.randint(0, max(0, W - w))
            src_y = random.randint(0, max(0, H - h))
            patch = img[:, src_y:src_y + h, src_x:src_x + w].clone()

            patch = F.avg_pool2d(
                patch.unsqueeze(0),
                kernel_size=9,
                stride=1,
                padding=4,
            ).squeeze(0)

            return patch

        # local_patch
        src_x = random.randint(0, max(0, W - w))
        src_y = random.randint(0, max(0, H - h))
        patch = img[:, src_y:src_y + h, src_x:src_x + w].clone()

        return patch

    def _clamp_box(self, x, y, w, h, H, W):
        x = int(x)
        y = int(y)
        w = int(w)
        h = int(h)

        x = max(0, min(x, W - 1))
        y = max(0, min(y, H - 1))

        w = max(1, min(w, W - x))
        h = max(1, min(h, H - y))

        return x, y, w, h

    def forward(self, images):
        if images.dim() != 4:
            raise ValueError(f"Expected images [B,3,H,W], got {images.shape}")

        B, C, H, W = images.shape
        device = images.device

        occ_images = images.clone()
        pixel_visible_mask = torch.ones((B, H, W), device=device, dtype=images.dtype)

        if not self.enabled:
            return occ_images, pixel_visible_mask

        prob, min_area, max_area = self._current_params()

        for b in range(B):
            if random.random() > prob:
                continue

            applied = False

            for _ in range(self.max_attempts):
                shape_type = self._sample_shape_type()
                x, y, w, h = self._sample_box(H, W, shape_type, min_area, max_area)
                x, y, w, h = self._clamp_box(x, y, w, h, H, W)

                if h < 4 or w < 4:
                    continue
                mask = self._make_mask(shape_type, h, w, device)

                if not torch.isfinite(mask).all():
                    continue

                mask = mask.clamp(0.0, 1.0)

                mask_ratio_in_box = float(mask.mean())
                if mask_ratio_in_box < self.min_mask_ratio_in_box:
                    continue

                occ_ratio = float(mask.sum()) / float(H * W)

                if occ_ratio < self.min_occluded_ratio:
                    continue

                if occ_ratio > self.max_occluded_ratio:
                    continue

                visible_ratio_after = 1.0 - occ_ratio
                if visible_ratio_after < self.min_visible_ratio:
                    continue

                fill = self._make_fill(occ_images[b], x, y, w, h)

                if not torch.isfinite(fill).all():
                    continue

                region = occ_images[b, :, y:y + h, x:x + w]

                if region.shape[-2] != h or region.shape[-1] != w:
                    continue

                if fill.shape[-2] != h or fill.shape[-1] != w:
                    continue

                if mask.shape[-2] != h or mask.shape[-1] != w:
                    continue

                mask_3 = mask.unsqueeze(0)

                blended = region * (1.0 - mask_3) + fill * mask_3

                if not torch.isfinite(blended).all():
                    continue

                occ_images[b, :, y:y + h, x:x + w] = blended

                pixel_visible_mask[b, y:y + h, x:x + w] = (
                        pixel_visible_mask[b, y:y + h, x:x + w] * (1.0 - mask)
                )

                applied = True
                break

            # If no valid mask was produced after multiple attempts, keep image clean.
            # This is safe for training.
            if not applied:
                continue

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