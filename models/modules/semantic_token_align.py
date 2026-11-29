import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticTokenAlign(nn.Module):
    """
    Semantic Token Alignment Module (STAM)

    Assigns transformer tokens to body parts using learned soft assignment.
    Produces:
        - part-aware token features
        - aggregated part features
    """

    def __init__(self, cfg):

        super().__init__()

        self.num_parts = cfg.model.num_parts
        embed_dim = cfg.model.embed_dim
        semantic_dim = cfg.model.semantic_dim

        self.token_proj = nn.Linear(embed_dim, semantic_dim)

        self.part_classifier = nn.Linear(
            semantic_dim,
            self.num_parts
        )

        self.temperature = cfg.model.semantic_align.temperature

    def forward(self, tokens):

        # tokens = [B, N+1, D]
        # remove camera token

        patch_tokens = tokens[:, 1:]

        B, N, D = patch_tokens.shape

        semantic_feat = self.token_proj(patch_tokens)

        logits = self.part_classifier(semantic_feat)

        part_probs = torch.softmax(
            logits / self.temperature,
            dim=-1
        )

        part_probs_t = part_probs.permute(0, 2, 1)

        part_features = torch.matmul(part_probs_t, patch_tokens)

        norm = part_probs_t.sum(dim=-1, keepdim=True) + 1e-6
        part_features = part_features / norm

        return part_features, part_probs