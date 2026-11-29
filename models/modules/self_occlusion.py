import random
import math

import torch
import torch.nn as nn

def _infer_token_hw(num_tokens, image_h, image_w):
    """
    Infer token grid H,W from number of patch tokens and image aspect ratio.
    Example:
        image 256x128, num_tokens 128 -> token_hw 16x8
    """
    if num_tokens <= 0:
        raise ValueError(f"Invalid num_tokens: {num_tokens}")

    target_ratio = float(image_h) / float(image_w)
    best_h, best_w = None, None
    best_err = 1e9

    for h in range(1, num_tokens + 1):
        if num_tokens % h != 0:
            continue

        w = num_tokens // h
        ratio = float(h) / float(w)
        err = abs(ratio - target_ratio)

        if err < best_err:
            best_err = err
            best_h, best_w = h, w

    if best_h is None or best_w is None:
        side = int(round(num_tokens ** 0.5))
        best_h, best_w = side, max(1, num_tokens // side)

    return best_h, best_w


def pixel_mask_to_token_visible(
    pixel_mask,
    patch_tokens=None,
    token_hw=None,
    threshold=0.5,
    num_tokens=None,
    patch_hw=None,
    **kwargs,
):
    """
    Convert pixel-level visible mask to token-level visible labels.

    Input:
        pixel_mask:
            [B, H, W] or [B, 1, H, W]
            1 = visible
            0 = occluded

        patch_tokens:
            optional [B, N, D] tensor, used to infer N.

        token_hw / patch_hw:
            optional tuple/list (token_h, token_w)

    Output:
        token_visible:
            [B, N]
            1 = visible token
            0 = occluded token
    """
    if pixel_mask is None:
        return None

    if pixel_mask.dim() == 4:
        if pixel_mask.size(1) == 1:
            pixel_mask = pixel_mask[:, 0]
        else:
            pixel_mask = pixel_mask.mean(dim=1)

    if pixel_mask.dim() != 3:
        raise ValueError(
            f"Expected pixel_mask [B,H,W] or [B,1,H,W], got {pixel_mask.shape}"
        )

    B, H, W = pixel_mask.shape

    # --------------------------------------------------
    # Case 1: old-style call:
    # pixel_mask_to_token_visible(mask, token_h, token_w)
    # --------------------------------------------------
    if isinstance(patch_tokens, int) and isinstance(token_hw, int):
        token_h = int(patch_tokens)
        token_w = int(token_hw)

    # --------------------------------------------------
    # Case 2: explicit tuple/list
    # --------------------------------------------------
    elif token_hw is not None:
        token_h, token_w = int(token_hw[0]), int(token_hw[1])

    elif patch_hw is not None:
        token_h, token_w = int(patch_hw[0]), int(patch_hw[1])

    # --------------------------------------------------
    # Case 3: infer from patch tokens [B,N,D]
    # --------------------------------------------------
    elif patch_tokens is not None and hasattr(patch_tokens, "dim"):
        if patch_tokens.dim() != 3:
            raise ValueError(
                f"Expected patch_tokens [B,N,D], got {patch_tokens.shape}"
            )

        n = int(patch_tokens.shape[1])
        token_h, token_w = _infer_token_hw(n, H, W)

    # --------------------------------------------------
    # Case 4: infer from num_tokens
    # --------------------------------------------------
    elif num_tokens is not None:
        token_h, token_w = _infer_token_hw(int(num_tokens), H, W)

    else:
        raise ValueError(
            "Cannot infer token grid. Pass patch_tokens, token_hw, patch_hw, "
            "or num_tokens to pixel_mask_to_token_visible()."
        )

    pixel_mask = pixel_mask.float()

    pooled = torch.nn.functional.adaptive_avg_pool2d(
        pixel_mask.unsqueeze(1),
        output_size=(token_h, token_w),
    ).squeeze(1)

    token_visible = (pooled >= float(threshold)).float()
    token_visible = token_visible.flatten(1)

    return token_visible
def _safe_get(cfg, name, default):
    if cfg is None:
        return default
    value = getattr(cfg, name, default)
    return default if value is None else value


class SelfOcclusionGenerator(nn.Module):
    """
    Rectangle-based self-occlusion generator with:
      - lower-body bias
      - optional curriculum
      - exactly one occlusion type per image

    Input:
        images: [B, 3, H, W]

    Output:
        occ_images: [B, 3, H, W]
        pixel_visible_mask: [B, H, W], 1=visible, 0=occluded
    """

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        occ_cfg = cfg.model.self_occlusion

        self.enabled = bool(_safe_get(occ_cfg, "enabled", True))
        self.mode = str(_safe_get(occ_cfg, "mode", "rectangle")).lower()

        # Base occlusion parameters
        self.base_prob = float(_safe_get(occ_cfg, "prob", 0.35))
        self.base_min_area = float(_safe_get(occ_cfg, "min_area", 0.04))
        self.base_max_area = float(_safe_get(occ_cfg, "max_area", 0.25))
        self.min_aspect = float(_safe_get(occ_cfg, "min_aspect", 0.4))
        self.max_aspect = float(_safe_get(occ_cfg, "max_aspect", 3.0))

        # Fill behavior
        # constant / patch / random_noise
        self.fill_mode = str(_safe_get(occ_cfg, "fill_mode", "constant")).lower()
        self.fill_value = float(_safe_get(occ_cfg, "fill_value", 0.0))
        self.mixed_patch_prob = float(_safe_get(occ_cfg, "mixed_patch_prob", 0.0))

        # Lower-body bias
        self.lower_body_bias = bool(_safe_get(occ_cfg, "lower_body_bias", False))
        self.lower_body_prob = float(_safe_get(occ_cfg, "lower_body_prob", 0.7))
        self.y_min_ratio = float(_safe_get(occ_cfg, "y_min_ratio", 0.42))
        self.y_max_ratio = float(_safe_get(occ_cfg, "y_max_ratio", 0.88))

        # Optional mid-body support
        self.mid_body_prob = float(_safe_get(occ_cfg, "mid_body_prob", 0.2))
        self.mid_y_min_ratio = float(_safe_get(occ_cfg, "mid_y_min_ratio", 0.28))
        self.mid_y_max_ratio = float(_safe_get(occ_cfg, "mid_y_max_ratio", 0.68))

        # Curriculum
        self.curriculum_enabled = bool(_safe_get(occ_cfg, "curriculum_enabled", False))
        self.curriculum_start_epoch = int(_safe_get(occ_cfg, "curriculum_start_epoch", 1))
        self.curriculum_end_epoch = int(_safe_get(occ_cfg, "curriculum_end_epoch", 90))

        self.start_prob_scale = float(_safe_get(occ_cfg, "start_prob_scale", 0.6))
        self.end_prob_scale = float(_safe_get(occ_cfg, "end_prob_scale", 1.0))

        self.start_area_scale = float(_safe_get(occ_cfg, "start_area_scale", 0.6))
        self.end_area_scale = float(_safe_get(occ_cfg, "end_area_scale", 1.0))

        self.current_epoch = 1
        self.max_epochs = None

    def set_epoch(self, epoch, max_epochs=None):
        self.current_epoch = int(epoch)
        if max_epochs is not None:
            self.max_epochs = int(max_epochs)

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

        prob_scale = self.start_prob_scale + alpha * (self.end_prob_scale - self.start_prob_scale)
        area_scale = self.start_area_scale + alpha * (self.end_area_scale - self.start_area_scale)

        prob = self.base_prob * prob_scale
        min_area = self.base_min_area * area_scale
        max_area = self.base_max_area * area_scale

        min_area = max(1e-4, min(min_area, 0.95))
        max_area = max(min_area + 1e-4, min(max_area, 0.95))

        return prob, min_area, max_area

    def _sample_rect(self, H, W, min_area, max_area):
        image_area = H * W

        for _ in range(30):
            target_area = random.uniform(min_area, max_area) * image_area
            aspect_ratio = random.uniform(self.min_aspect, self.max_aspect)

            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))

            if h < H and w < W and h > 0 and w > 0:
                use_lower = self.lower_body_bias and (random.random() < self.lower_body_prob)

                if use_lower:
                    y_min = int(self.y_min_ratio * H)
                    y_max = max(y_min, int(self.y_max_ratio * H) - h)
                    y_max = min(y_max, H - h)

                    if y_max < y_min:
                        y1 = max(0, H - h)
                    else:
                        y1 = random.randint(y_min, y_max)

                    x1 = random.randint(0, max(0, W - w))
                    return x1, y1, w, h

                use_mid = random.random() < self.mid_body_prob
                if use_mid:
                    y_min = int(self.mid_y_min_ratio * H)
                    y_max = max(y_min, int(self.mid_y_max_ratio * H) - h)
                    y_max = min(y_max, H - h)

                    if y_max < y_min:
                        y1 = random.randint(0, max(0, H - h))
                    else:
                        y1 = random.randint(y_min, y_max)

                    x1 = random.randint(0, max(0, W - w))
                    return x1, y1, w, h

                # fully random fallback
                x1 = random.randint(0, max(0, W - w))
                y1 = random.randint(0, max(0, H - h))
                return x1, y1, w, h

        # fallback
        h = max(8, int(0.25 * H))
        w = max(8, int(0.5 * W))
        x1 = random.randint(0, max(0, W - w))
        y1 = random.randint(int(0.45 * H), max(int(0.45 * H), H - h))
        return x1, y1, w, h

    def _fill_region(self, img, x1, y1, w, h):
        """
        Exactly one fill mode is used.
        No mixing of patch + constant + noise.
        """
        region = img[:, y1:y1 + h, x1:x1 + w]

        # patch replacement (exclusive)
        if self.fill_mode == "patch" or (
            self.fill_mode == "mixed" and random.random() < self.mixed_patch_prob
        ):
            H, W = img.shape[1], img.shape[2]
            src_x = random.randint(0, max(0, W - w))
            src_y = random.randint(0, max(0, H - h))
            patch = img[:, src_y:src_y + h, src_x:src_x + w].clone()
            return patch

        # random noise (exclusive)
        if self.fill_mode == "random_noise":
            noise = torch.empty_like(region).uniform_(-1.0, 1.0)
            return noise

        # constant fill (default)
        filled = torch.full_like(region, self.fill_value)
        return filled

    def forward(self, images):
        if not self.enabled:
            B, _, H, W = images.shape
            pixel_visible_mask = torch.ones((B, H, W), dtype=images.dtype, device=images.device)
            return images, pixel_visible_mask

        B, C, H, W = images.shape
        occ_images = images.clone()
        pixel_visible_mask = torch.ones((B, H, W), dtype=images.dtype, device=images.device)

        prob, min_area, max_area = self._current_params()

        for b in range(B):
            if random.random() > prob:
                continue

            x1, y1, w, h = self._sample_rect(H, W, min_area, max_area)

            filled_region = self._fill_region(occ_images[b], x1, y1, w, h)
            occ_images[b, :, y1:y1 + h, x1:x1 + w] = filled_region

            pixel_visible_mask[b, y1:y1 + h, x1:x1 + w] = 0.0

        return occ_images, pixel_visible_mask