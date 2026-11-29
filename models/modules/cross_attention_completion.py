import torch
import torch.nn as nn


class CrossAttentionTokenCompletion(nn.Module):
    """
    Completes unreliable/occluded token features using visible tokens as memory.

    Query:
        masked token sequence

    Key/Value:
        visible token sequence

    This is more explicit than generic self-attention completion.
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

        self.layers = nn.ModuleList(
            [
                CrossAttentionCompletionLayer(
                    embed_dim=self.embed_dim,
                    num_heads=self.num_heads,
                    dropout=self.dropout,
                    mlp_ratio=self.mlp_ratio,
                )
                for _ in range(self.num_layers)
            ]
        )

        self.norm = nn.LayerNorm(self.embed_dim)

    def _ensure_at_least_one_visible(self, visible, reliability):
        """
        MultiheadAttention gives bad results if all keys are masked.
        If a sample has no visible token, keep the most reliable token visible.
        """

        B, N = visible.shape

        no_visible = visible.sum(dim=1) < 1

        if no_visible.any():
            idx = reliability.argmax(dim=1)

            visible = visible.clone()

            for b in torch.where(no_visible)[0]:
                visible[b, idx[b]] = 1.0

        return visible

    def forward(self, tokens, reliability, token_visible_target=None, force_apply=False):
        """
        Args:
            tokens: [B, N+1, D]
            reliability: [B, N]
            token_visible_target: [B, N], 1 visible, 0 occluded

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
                f"N={N} exceeds feature_completion.max_tokens={self.max_tokens}"
            )

        if token_visible_target is not None:
            visible = token_visible_target.to(patch_tokens.device).float()
            apply_completion = True
        else:
            visible = (reliability >= self.rel_thresh).float()
            apply_completion = force_apply

        visible = self._ensure_at_least_one_visible(visible, reliability)

        if not apply_completion:
            aux = {
                "completion_visible": visible,
                "completion_applied": False,
                "completed_patch_tokens": patch_tokens,
            }
            return tokens, patch_tokens, aux

        pos = self.pos_embed[:, :N]
        rel_embed = self.rel_proj(reliability.unsqueeze(-1))

        mask_token = self.mask_token.expand(B, N, D)

        # Query sees masked/unreliable tokens as mask tokens.
        query_tokens = visible.unsqueeze(-1) * patch_tokens + (
            1.0 - visible.unsqueeze(-1)
        ) * mask_token

        query_tokens = query_tokens + pos + rel_embed
        memory_tokens = patch_tokens + pos + rel_embed

        # key_padding_mask: True means "ignore this token".
        memory_key_padding_mask = visible < 0.5

        x = query_tokens

        for layer in self.layers:
            x = layer(
                x=x,
                memory=memory_tokens,
                memory_key_padding_mask=memory_key_padding_mask,
            )

        completed = self.norm(x)

        if token_visible_target is not None:
            # During synthetic training, replace only known occluded tokens.
            completed_patch_tokens = visible.unsqueeze(-1) * patch_tokens + (
                1.0 - visible.unsqueeze(-1)
            ) * completed
        else:
            if self.soft_eval_blend:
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


class CrossAttentionCompletionLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1, mlp_ratio=4.0):
        super().__init__()

        self.q_norm = nn.LayerNorm(embed_dim)
        self.kv_norm = nn.LayerNorm(embed_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.drop = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, memory, memory_key_padding_mask=None):
        q = self.q_norm(x)
        kv = self.kv_norm(memory)

        attn_out, _ = self.cross_attn(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )

        x = x + self.drop(attn_out)
        x = x + self.ffn(x)

        return x