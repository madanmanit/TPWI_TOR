import torch
import torch.nn as nn


class VisiblePartDescriptorHead(nn.Module):
    """
    Builds a reliability-aware visible-part descriptor from semantic part features.

    Inputs:
        global_feat: [B, D]
        part_feat:   [B, K, D]
        part_probs:  [B, N, K]
        reliability: [B, N]

    Output:
        enhanced_global_feat: [B, D]
        aux dict
    """

    def __init__(self, cfg):
        super().__init__()

        self.embed_dim = int(cfg.model.embed_dim)
        self.num_parts = int(cfg.model.num_parts)

        vpd_cfg = cfg.model.visible_part_descriptor

        self.alpha = float(getattr(vpd_cfg, "alpha", 0.5))
        self.dropout_p = float(getattr(vpd_cfg, "dropout", 0.1))
        self.fusion_type = str(getattr(vpd_cfg, "fusion_type", "residual")).lower()
        self.normalize_part_rel = bool(getattr(vpd_cfg, "normalize_part_rel", False))
        self.min_part_reliability = float(getattr(vpd_cfg, "min_part_reliability", 0.0))

        self.part_proj = nn.Sequential(
            nn.LayerNorm(self.num_parts * self.embed_dim),
            nn.Linear(self.num_parts * self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
        )

        if self.fusion_type == "concat":
            self.concat_proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim * 2),
                nn.Linear(self.embed_dim * 2, self.embed_dim),
                nn.GELU(),
                nn.Dropout(self.dropout_p),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.LayerNorm(self.embed_dim),
            )

        elif self.fusion_type == "gated":
            self.gate = nn.Sequential(
                nn.Linear(self.embed_dim * 2, self.embed_dim),
                nn.Sigmoid(),
            )

        elif self.fusion_type == "residual":
            pass

        else:
            raise ValueError(
                f"Unknown visible_part_descriptor.fusion_type: {self.fusion_type}"
            )

    def forward(self, global_feat, part_feat, part_probs, reliability):
        """
        Args:
            global_feat: [B, D]
            part_feat: [B, K, D]
            part_probs: [B, N, K]
            reliability: [B, N]
        """

        if part_feat is None or part_probs is None or reliability is None:
            return global_feat, {}

        B, K, D = part_feat.shape

        if K != self.num_parts:
            raise ValueError(
                f"Expected num_parts={self.num_parts}, but got part_feat shape {part_feat.shape}"
            )

        if part_probs.dim() != 3:
            raise ValueError(f"Expected part_probs [B,N,K], got {part_probs.shape}")

        if reliability.dim() != 2:
            raise ValueError(f"Expected reliability [B,N], got {reliability.shape}")

        # ------------------------------------------------------------
        # Compute part reliability from token reliability and token-part assignment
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
        # Build visible-part descriptor
        # ------------------------------------------------------------
        weighted_part_feat = part_feat * part_reliability.unsqueeze(-1)

        flat_part_feat = weighted_part_feat.reshape(B, K * D)

        visible_part_feat = self.part_proj(flat_part_feat)

        # ------------------------------------------------------------
        # Fuse with global feature
        # ------------------------------------------------------------
        if self.fusion_type == "residual":
            enhanced_global_feat = global_feat + self.alpha * visible_part_feat

        elif self.fusion_type == "concat":
            enhanced_global_feat = self.concat_proj(
                torch.cat([global_feat, visible_part_feat], dim=1)
            )

        elif self.fusion_type == "gated":
            gate = self.gate(torch.cat([global_feat, visible_part_feat], dim=1))
            enhanced_global_feat = global_feat + self.alpha * gate * visible_part_feat

        else:
            raise ValueError(
                f"Unknown visible_part_descriptor.fusion_type: {self.fusion_type}"
            )

        aux = {
            "part_reliability": part_reliability,
            "visible_part_feat": visible_part_feat,
            "enhanced_global_feat": enhanced_global_feat,
        }

        return enhanced_global_feat, aux