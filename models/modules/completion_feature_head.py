import torch
import torch.nn as nn
import torch.nn.functional as F


class CompletionFeatureHead(nn.Module):
    """
    Produces an explicit retrieval feature from completed tokens.

    Input:
        completed_patch_tokens: [B, N, D]
        reliability: [B, N]

    Output:
        completed_feat_raw: [B, D]
        completed_feat:     [B, D] normalized BN feature
        completed_logits:   [B, num_classes]
    """

    def __init__(self, cfg, num_classes):
        super().__init__()

        self.embed_dim = int(cfg.model.embed_dim)
        self.num_classes = int(num_classes)

        head_cfg = cfg.model.completed_feature

        # Important:
        # For completed feature learning, default should be false.
        # If true, low-reliability completed tokens may be suppressed again.
        self.use_reliability_weight = bool(
            getattr(head_cfg, "use_reliability_weight", False)
        )

        self.dropout_p = float(getattr(head_cfg, "dropout", 0.1))
        self.hidden_dim = int(getattr(head_cfg, "hidden_dim", self.embed_dim))

        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, self.embed_dim),
        )

        self.bn = nn.BatchNorm1d(self.embed_dim)
        self.bn.bias.requires_grad_(False)

        self.classifier = nn.Linear(self.embed_dim, self.num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, completed_patch_tokens, reliability=None):
        if completed_patch_tokens is None:
            return {}

        if completed_patch_tokens.dim() != 3:
            raise ValueError(
                f"Expected completed_patch_tokens [B,N,D], got {completed_patch_tokens.shape}"
            )

        B, N, D = completed_patch_tokens.shape

        if D != self.embed_dim:
            raise ValueError(
                f"Expected token dim {self.embed_dim}, got {D}"
            )

        if self.use_reliability_weight and reliability is not None:
            rel = reliability.clamp(0.0, 1.0)

            if rel.shape[:2] != completed_patch_tokens.shape[:2]:
                raise ValueError(
                    f"Reliability shape mismatch: reliability={rel.shape}, "
                    f"completed_patch_tokens={completed_patch_tokens.shape}"
                )

            weight = rel.unsqueeze(-1)
            pooled = (completed_patch_tokens * weight).sum(dim=1) / (
                weight.sum(dim=1) + 1e-6
            )
        else:
            pooled = completed_patch_tokens.mean(dim=1)

        completed_feat_raw = self.proj(pooled)

        completed_feat_bn = self.bn(completed_feat_raw)
        completed_feat = F.normalize(completed_feat_bn, p=2, dim=1)

        completed_logits = self.classifier(completed_feat_bn)

        return {
            "completed_feat_raw": completed_feat_raw,
            "completed_feat": completed_feat,
            "completed_logits": completed_logits,
        }