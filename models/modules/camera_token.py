import torch
import torch.nn as nn


class CameraToken(nn.Module):

    def __init__(self, num_cameras, embed_dim):

        super().__init__()

        self.embedding = nn.Embedding(num_cameras, embed_dim)

        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, tokens, camids):

        cam_token = self.embedding(camids)

        cam_token = cam_token.unsqueeze(1)

        tokens = torch.cat([cam_token, tokens], dim=1)

        return tokens