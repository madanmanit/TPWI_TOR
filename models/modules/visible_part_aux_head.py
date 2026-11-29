import torch
import torch.nn as nn
import torch.nn.functional as F


class VisiblePartAuxHead(nn.Module):
    """
    Reliability-aware auxiliary visible-part representation head.

    This head DOES NOT modify the final retrieval feature.
    It only produces an auxiliary part embedding and logits for training.

    Inputs:
        part_feat:   [B, K, D]
        part_probs:  [B, N, K]
        reliability: [B, N]

    Outputs:
        visible_part_feat_raw: [B, D]
        visible_part_feat_bn:  [B, D]
        visible_part_logits:   [B, num_classes]
        part_reliability:      [B, K]
    """

    def __init__(self, cfg, num_classes):
        super().__init__()

        self.embed_dim = int(cfg.model.embed_dim)
        self.num_parts = int(cfg.model.num_parts)
        self.num_classes = int(num_classes)

        aux_cfg = cfg.model.visible_part_aux

        self.dropout_p = float(getattr(aux_cfg, "dropout", 0.1))
        self.hidden_dim = int(getattr(aux_cfg, "hidden_dim", self.embed_dim))
        self.normalize_part_rel = bool(getattr(aux_cfg, "normalize_part_rel", False))
        self.min_part_reliability = float(getattr(aux_cfg, "min_part_reliability", 0.0))

        self.proj = nn.Sequential(
            nn.LayerNorm(self.num_parts * self.embed_dim),
            nn.Linear(self.num_parts * self.embed_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, self.embed_dim),
        )

        self.bn = nn.BatchNorm1d(self.embed_dim)
        self.bn.bias.requires_grad_(False)

        self.classifier = nn.Linear(self.embed_dim, self.num_classes, bias=False)

        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, part_feat, part_probs, reliability):
        if part_feat is None or part_probs is None or reliability is None:
            return {}

        if part_feat.dim() != 3:
            raise ValueError(f"Expected part_feat [B,K,D], got {part_feat.shape}")

        if part_probs.dim() != 3:
            raise ValueError(f"Expected part_probs [B,N,K], got {part_probs.shape}")

        if reliability.dim() != 2:
            raise ValueError(f"Expected reliability [B,N], got {reliability.shape}")

        B, K, D = part_feat.shape

        if K != self.num_parts:
            raise ValueError(
                f"Expected K={self.num_parts}, got part_feat shape {part_feat.shape}"
            )

        # ------------------------------------------------------------
        # Compute reliability of each semantic part
        # ------------------------------------------------------------
        # part_probs:  [B, N, K]
        # reliability: [B, N]
        # part_rel:    [B, K]
        # ------------------------------------------------------------
        part_mass = part_probs.sum(dim=1) + 1e-6

        part_reliability = (
            part_probs * reliability.unsqueeze(-1)
        ).sum(dim=1) / part_mass

        part_reliability = part_reliability.clamp(
            min=self.min_part_reliability,
            max=1.0,
        )

        if self.normalize_part_rel:
            part_reliability = part_reliability / (
                part_reliability.mean(dim=1, keepdim=True) + 1e-6
            )
            part_reliability = part_reliability.clamp(0.0, 2.0)

        # ------------------------------------------------------------
        # Reliability-weighted part descriptor
        # ------------------------------------------------------------
        weighted_part_feat = part_feat * part_reliability.unsqueeze(-1)

        flat = weighted_part_feat.reshape(B, K * D)

        visible_part_feat_raw = self.proj(flat)
        visible_part_feat_bn = self.bn(visible_part_feat_raw)
        visible_part_logits = self.classifier(visible_part_feat_bn)

        return {
            "visible_part_feat_raw": visible_part_feat_raw,
            "visible_part_feat": visible_part_feat_bn,
            "visible_part_logits": visible_part_logits,
            "part_reliability": part_reliability,
        }