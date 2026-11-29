import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heads import BNNeck


def _safe_get(cfg, name, default):
    if cfg is None:
        return default
    value = getattr(cfg, name, default)
    return default if value is None else value


class VisibleIdentityHead(nn.Module):
    """
    Training-time visible identity branch.

    It converts reliability-weighted visible patch tokens into:
        visible_features_raw  -> before BNNeck, for triplet
        visible_features      -> after BNNeck, for inference / consistency
        visible_logits        -> classifier logits, for ID loss
        visible_scores        -> average reliability
    """

    def __init__(self, cfg, num_classes):
        super().__init__()

        vis_cfg = getattr(cfg.model, "visible_identity", None)

        self.enabled = bool(_safe_get(vis_cfg, "enabled", False))
        self.embed_dim = int(cfg.model.embed_dim)

        self.topk_ratio = float(_safe_get(vis_cfg, "topk_ratio", 0.60))
        self.rel_power = float(_safe_get(vis_cfg, "rel_power", 2.0))
        self.detach_reliability = bool(_safe_get(vis_cfg, "detach_reliability", True))
        self.dropout = float(_safe_get(vis_cfg, "dropout", 0.0))
        self.eps = float(_safe_get(vis_cfg, "eps", 1e-6))

        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(self.dropout),
            nn.Linear(self.embed_dim, self.embed_dim, bias=False),
        )

        self.bnneck = BNNeck(self.embed_dim, num_classes)

    def _pool_visible_tokens(self, patch_tokens, reliability):
        if reliability.dim() == 3:
            reliability = reliability.squeeze(-1)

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

        B, N, C = patch_tokens.shape

        if 0.0 < self.topk_ratio < 1.0:
            k = max(1, int(round(N * self.topk_ratio)))
            topk_vals, _ = torch.topk(weights, k=k, dim=1)
            thresh = topk_vals[:, -1:].detach()
            keep = (weights >= thresh).float()
            weights = weights * keep

        denom = weights.sum(dim=1, keepdim=True).clamp(min=self.eps)

        feat = torch.sum(patch_tokens * weights.unsqueeze(-1), dim=1) / denom

        feat = torch.nan_to_num(
            feat,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )

        score = reliability.mean(dim=1)

        return feat, score

    def forward(self, patch_tokens, reliability):
        if not self.enabled:
            return {}

        visible_raw, visible_scores = self._pool_visible_tokens(
            patch_tokens=patch_tokens,
            reliability=reliability,
        )

        visible_raw = self.proj(visible_raw)

        visible_feat, visible_logits = self.bnneck(visible_raw)

        visible_feat = torch.nan_to_num(
            visible_feat,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )

        visible_raw = torch.nan_to_num(
            visible_raw,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )

        return {
            "visible_features_raw": visible_raw,
            "visible_features": visible_feat,
            "visible_logits": visible_logits,
            "visible_scores": visible_scores,
        }