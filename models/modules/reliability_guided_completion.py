import torch
import torch.nn as nn


class ReliabilityGuidedTokenCompletion(nn.Module):
    """
    Reliability-guided token feature completion.

    During training, synthetic occlusion masks provide token visibility targets.
    During inference, predicted reliability is used to decide which tokens need
    feature completion.

    No external parsing masks or keypoint labels are used.
    """

    def __init__(self, cfg):
        super().__init__()

        self.embed_dim = int(cfg.model.embed_dim)

        comp_cfg = cfg.model.feature_completion

        self.num_layers = int(getattr(comp_cfg, "num_layers", 2))
        self.num_heads = int(getattr(comp_cfg, "num_heads", 8))
        self.dropout = float(getattr(comp_cfg, "dropout", 0.1))
        self.mlp_ratio = float(getattr(comp_cfg, "mlp_ratio", 4.0))

        self.rel_thresh = float(getattr(comp_cfg, "rel_thresh", 0.35))
        self.max_tokens = int(getattr(comp_cfg, "max_tokens", 128))

        self.apply_to_clean = bool(getattr(comp_cfg, "apply_to_clean", False))
        self.apply_in_eval = bool(getattr(comp_cfg, "apply_in_eval", True))
        self.soft_eval_blend = bool(getattr(comp_cfg, "soft_eval_blend", True))

        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_tokens, self.embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.rel_proj = nn.Sequential(
            nn.Linear(1, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=int(self.embed_dim * self.mlp_ratio),
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers,
        )

        self.norm = nn.LayerNorm(self.embed_dim)

    def forward(self, tokens, reliability, token_visible_target=None, force_apply=False):
        """
        Args:
            tokens: [B, N+1, D], with camera/special token at index 0
            reliability: [B, N]
            token_visible_target: [B, N], 1 visible, 0 occluded. Available for
                                  synthetic occlusion training.
            force_apply: bool

        Returns:
            new_tokens: [B, N+1, D]
            completed_patch_tokens: [B, N, D]
            aux: dict
        """

        cls_token = tokens[:, :1]
        patch_tokens = tokens[:, 1:]

        B, N, D = patch_tokens.shape

        if N > self.max_tokens:
            raise ValueError(
                f"Number of patch tokens {N} exceeds feature_completion.max_tokens={self.max_tokens}"
            )

        if token_visible_target is not None:
            visible = token_visible_target.to(patch_tokens.device).float()
            apply_completion = True
        else:
            visible = (reliability >= self.rel_thresh).float()
            apply_completion = force_apply

        if not apply_completion:
            aux = {
                "completion_visible": visible,
                "completion_applied": False,
            }
            return tokens, patch_tokens, aux

        mask_token = self.mask_token.expand(B, N, D)

        # Replace unreliable tokens by learnable mask token.
        masked_tokens = visible.unsqueeze(-1) * patch_tokens + (
            1.0 - visible.unsqueeze(-1)
        ) * mask_token

        rel_embed = self.rel_proj(reliability.unsqueeze(-1))
        pos_embed = self.pos_embed[:, :N]

        x = masked_tokens + rel_embed + pos_embed
        completed = self.encoder(x)
        completed = self.norm(completed)

        if token_visible_target is not None:
            # During synthetic training, only truly occluded tokens are replaced.
            completed_patch_tokens = visible.unsqueeze(-1) * patch_tokens + (
                1.0 - visible.unsqueeze(-1)
            ) * completed
        else:
            if self.soft_eval_blend:
                # During inference, reliability is continuous.
                rel = reliability.clamp(0.0, 1.0).unsqueeze(-1)
                completed_patch_tokens = rel * patch_tokens + (1.0 - rel) * completed
            else:
                completed_patch_tokens = visible.unsqueeze(-1) * patch_tokens + (
                    1.0 - visible.unsqueeze(-1)
                ) * completed

        new_tokens = torch.cat([cls_token, completed_patch_tokens], dim=1)

        aux = {
            "completion_visible": visible,
            "completion_applied": True,
            "completed_patch_tokens": completed_patch_tokens,
        }

        return new_tokens, completed_patch_tokens, aux