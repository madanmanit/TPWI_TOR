import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterArcFaceHead(nn.Module):
    """
    Sub-center ArcFace head.

    This module returns class-level cosine similarities.
    For each identity, K sub-centers are learned and the maximum
    cosine among sub-centers is used as the class cosine.
    """

    def __init__(self, in_features, num_classes, num_subcenters=3):
        super().__init__()

        self.in_features = in_features
        self.num_classes = num_classes
        self.num_subcenters = num_subcenters

        self.weight = nn.Parameter(
            torch.empty(num_classes * num_subcenters, in_features)
        )

        nn.init.xavier_uniform_(self.weight)

    def forward(self, features):
        """
        Args:
            features: [B, D]

        Returns:
            cosine: [B, num_classes]
            subcenter_cosine: [B, num_classes, K]
        """

        features = F.normalize(features, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)

        cosine_all = F.linear(features, weight)  # [B, C*K]
        cosine_all = cosine_all.view(
            -1,
            self.num_classes,
            self.num_subcenters,
        )

        cosine, _ = cosine_all.max(dim=2)  # [B, C]

        return cosine, cosine_all