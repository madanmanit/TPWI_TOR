import torch
import torch.nn as nn
import torch.nn.functional as F


class OcclusionReasoningBlock(nn.Module):
    """
    Occlusion-Aware Token Reasoning Block (OTRB)
    """

    def __init__(self, cfg):

        super().__init__()

        embed_dim = cfg.model.embed_dim
        num_heads = cfg.model.reasoning.num_heads

        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

        self.alpha = nn.Parameter(
            torch.tensor(cfg.model.reasoning.alpha_init)
        )

        self.beta = nn.Parameter(
            torch.tensor(cfg.model.reasoning.beta_init)
        )

    def forward(self, tokens, reliability, part_probs=None):

        """
        tokens      : [B, N+1, D]
        reliability : [B, N]
        part_probs  : [B, N, P]
        """

        # remove camera token
        patch_tokens = tokens[:, 1:]

        B, N, D = patch_tokens.shape

        r_i = reliability.unsqueeze(2)
        r_j = reliability.unsqueeze(1)

        reliability_matrix = r_i * r_j

        if part_probs is not None:

            semantic_matrix = torch.matmul(
                part_probs,
                part_probs.transpose(1, 2)
            )

        else:
            semantic_matrix = torch.zeros_like(reliability_matrix)

        compatibility = (
            self.alpha * reliability_matrix
            + self.beta * semantic_matrix
        )

        attn_out, attn_weights = self.attn(
            patch_tokens,
            patch_tokens,
            patch_tokens
        )

        compatibility = compatibility.mean(dim=-1).unsqueeze(-1)

        attn_out = attn_out * compatibility

        patch_tokens = self.norm1(patch_tokens + attn_out)

        ffn_out = self.ffn(patch_tokens)

        patch_tokens = self.norm2(patch_tokens + ffn_out)

        # restore camera token
        tokens = torch.cat([tokens[:, :1], patch_tokens], dim=1)

        return tokens