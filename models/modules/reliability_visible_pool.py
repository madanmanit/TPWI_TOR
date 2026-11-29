import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_get(cfg, name, default):
    if cfg is None:
        return default
    value = getattr(cfg, name, default)
    return default if value is None else value


class ReliabilityVisiblePool(nn.Module):
    """
    Parameter-free visible-token descriptor.

    Input:
        tokens:      [B, N, C]
        reliability: [B, N] or [B, N, 1]

    Output:
        visible_features: [B, C]
        visible_scores:   [B]

    This does not add trainable parameters, so existing checkpoints can be
    evaluated with visible matching immediately.
    """

    def __init__(self, cfg):
        super().__init__()

        vis_cfg = getattr(cfg.model, "visible_matching", None)

        self.enabled = bool(_safe_get(vis_cfg, "enabled", False))
        self.topk_ratio = float(_safe_get(vis_cfg, "topk_ratio", 0.60))
        self.rel_power = float(_safe_get(vis_cfg, "rel_power", 2.0))
        self.detach_reliability = bool(_safe_get(vis_cfg, "detach_reliability", True))
        self.eps = float(_safe_get(vis_cfg, "eps", 1e-6))

    def forward(self, tokens, reliability):
        if tokens is None or reliability is None:
            return None, None

        if tokens.dim() != 3:
            raise ValueError(f"Expected tokens [B,N,C], got {tokens.shape}")

        if reliability.dim() == 3:
            reliability = reliability.squeeze(-1)

        if reliability.dim() != 2:
            raise ValueError(
                f"Expected reliability [B,N] or [B,N,1], got {reliability.shape}"
            )

        B, N, C = tokens.shape

        reliability = torch.nan_to_num(
            reliability.float(),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)

        if self.detach_reliability:
            reliability = reliability.detach()

        weights = reliability.clamp(min=self.eps)

        if self.rel_power != 1.0:
            weights = weights.pow(self.rel_power)

        # Keep only the most reliable visible tokens.
        if 0.0 < self.topk_ratio < 1.0:
            k = max(1, int(round(N * self.topk_ratio)))
            topk_vals, _ = torch.topk(weights, k=k, dim=1)
            thresh = topk_vals[:, -1:].detach()
            keep = (weights >= thresh).float()
            weights = weights * keep

        denom = weights.sum(dim=1, keepdim=True).clamp(min=self.eps)

        visible_feat = torch.sum(tokens * weights.unsqueeze(-1), dim=1) / denom
        visible_feat = torch.nan_to_num(
            visible_feat,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )

        visible_feat = F.normalize(visible_feat, p=2, dim=1)

        visible_score = reliability.mean(dim=1)

        return visible_feat, visible_score