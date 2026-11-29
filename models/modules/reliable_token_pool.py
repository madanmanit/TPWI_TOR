import torch
import torch.nn as nn


class ReliableTokenPool(nn.Module):

    def __init__(self, cfg):

        super().__init__()

        self.num_parts = cfg.model.num_parts
        self.pool_type = cfg.model.token_pool.type
        self.sharpen_temp = getattr(cfg.model.token_pool, "sharpen_temp", 5.0)
        self.topk_ratio = getattr(cfg.model.token_pool, "topk_ratio", 0.7)

    def forward(self, tokens, reliability, part_probs=None):

        patch_tokens = tokens[:, 1:]  # remove camera token

        if self.pool_type == "baseline":
            weights = reliability.unsqueeze(-1)

        elif self.pool_type == "sharpen":
            weights = torch.softmax(
                reliability * self.sharpen_temp,
                dim=1
            ).unsqueeze(-1)

        elif self.pool_type == "topk":
            B, N = reliability.shape
            k = max(1, int(self.topk_ratio * N))

            _, topk_idx = torch.topk(reliability, k=k, dim=1)

            mask = torch.zeros_like(reliability)
            mask.scatter_(1, topk_idx, 1.0)

            weights = (reliability * mask).unsqueeze(-1)

        elif self.pool_type == "full":
            B, N = reliability.shape
            k = max(1, int(self.topk_ratio * N))

            _, topk_idx = torch.topk(reliability, k=k, dim=1)

            mask = torch.zeros_like(reliability)
            mask.scatter_(1, topk_idx, 1.0)

            filtered = reliability * mask

            weights = torch.softmax(
                filtered * self.sharpen_temp,
                dim=1
            ).unsqueeze(-1)

        else:
            raise ValueError(f"Unknown token pool type: {self.pool_type}")

        weighted_tokens = patch_tokens * weights

        global_feat = weighted_tokens.sum(dim=1) / (
            weights.sum(dim=1) + 1e-6
        )

        if part_probs is not None:
            part_probs = part_probs.permute(0, 2, 1)

            part_feat = torch.matmul(part_probs, weighted_tokens)

            norm = part_probs.sum(dim=-1, keepdim=True) + 1e-6
            part_feat = part_feat / norm
        else:
            part_feat = None

        return global_feat, part_feat