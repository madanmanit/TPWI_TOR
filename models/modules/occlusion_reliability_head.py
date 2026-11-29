#models/modules/occlusion_reliability_head.py
import torch
import torch.nn as nn


class OcclusionReliabilityHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        embed_dim = cfg.model.embed_dim
        hidden_dim = cfg.model.reliability_head.hidden_dim
        num_classes = cfg.model.reliability_head.num_classes

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, tokens):
        logits = self.mlp(tokens)
        probs = torch.softmax(logits, dim=-1)
        reliability = probs[..., 0]
        return reliability, logits, probs