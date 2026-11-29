import torch
import torch.nn as nn


class FusionHead(nn.Module):

    def __init__(self, cfg):

        super().__init__()

        embed_dim = cfg.model.embed_dim
        num_parts = cfg.model.num_parts

        self.fc = nn.Linear(embed_dim * (num_parts + 1), embed_dim)

    def forward(self, global_feat, part_feat):

        B = global_feat.shape[0]

        part_feat = part_feat.reshape(B, -1)

        feat = torch.cat([global_feat, part_feat], dim=1)

        fused = self.fc(feat)

        return fused