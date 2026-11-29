import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):

    def __init__(self, margin=0.3):

        super().__init__()

        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, features, labels):

        dist = torch.cdist(features, features)

        N = dist.size(0)

        mask = labels.expand(N, N).eq(labels.expand(N, N).t())

        dist_ap = torch.max(dist * mask.float(), dim=1)[0]

        dist_an = torch.min(
            dist + mask.float() * 1e12, dim=1
        )[0]

        y = torch.ones_like(dist_an)

        loss = self.ranking_loss(dist_an, dist_ap, y)

        return loss