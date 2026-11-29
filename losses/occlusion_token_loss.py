import torch
import torch.nn as nn


class OcclusionTokenLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, token_logits, token_labels):
        if token_logits is None or token_labels is None:
            return None

        B, N, C = token_logits.shape
        token_logits = token_logits.reshape(B * N, C)
        token_labels = token_labels.reshape(B * N)

        return self.ce(token_logits, token_labels)