import torch
import torch.nn as nn


class SparsityLoss(nn.Module):
    def __init__(self, target_mean=0.5):
        super().__init__()
        self.target_mean = target_mean

    def forward(self, reliability):
        if reliability is None:
            return None
        mean_val = reliability.mean()
        return (mean_val - self.target_mean) ** 2