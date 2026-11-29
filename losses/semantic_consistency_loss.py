import torch
import torch.nn as nn


class SemanticConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, part_features):
        if part_features is None:
            return None

        B, P, D = part_features.shape
        loss = 0.0

        for i in range(P):
            feat = part_features[:, i]
            mean = feat.mean(dim=0, keepdim=True)
            loss = loss + ((feat - mean) ** 2).mean()

        return loss / P