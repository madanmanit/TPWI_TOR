import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class InternalBodyParser(nn.Module):
    """
    Self-contained latent body parser.

    This module does not use external parsing masks.
    It learns semantic body-part assignments from ReID supervision
    and internal structural regularization.
    """

    def __init__(self, cfg):
        super().__init__()

        self.embed_dim = cfg.model.embed_dim
        self.num_parts = cfg.model.num_parts

        parser_cfg = getattr(cfg.model, "internal_parser", None)

        self.temperature = getattr(parser_cfg, "temperature", 0.7)
        self.num_heads = getattr(parser_cfg, "num_heads", 8)
        self.use_cross_attn = getattr(parser_cfg, "use_cross_attn", True)

        self.part_queries = nn.Parameter(
            torch.randn(1, self.num_parts, self.embed_dim) * 0.02
        )

        self.assign_head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.num_parts),
        )

        if self.use_cross_attn:
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                batch_first=True,
            )
            self.cross_norm = nn.LayerNorm(self.embed_dim)

        self.part_norm = nn.LayerNorm(self.embed_dim)

    def forward(self, tokens, reliability=None):
        """
        Args:
            tokens: [B, N, D] or [B, N+1, D] if camera token exists.
            reliability: [B, N] reliability over patch tokens.

        Returns:
            part_feat: [B, K, D]
            part_probs: [B, N, K]
            parser_aux: dict
        """

        # Current TOR-ReID uses the first token as camera/special token.
        # If your model always inserts camera token, this is correct.
        patch_tokens = tokens[:, 1:]

        B, N, D = patch_tokens.shape
        K = self.num_parts

        assign_logits = self.assign_head(patch_tokens) / self.temperature
        part_probs = torch.softmax(assign_logits, dim=-1)  # [B, N, K]

        if reliability is not None:
            part_weights = part_probs * reliability.unsqueeze(-1)
        else:
            part_weights = part_probs

        denom = part_weights.sum(dim=1, keepdim=False).unsqueeze(-1) + 1e-6
        part_feat = torch.bmm(part_weights.transpose(1, 2), patch_tokens) / denom

        if self.use_cross_attn:
            queries = self.part_queries.expand(B, -1, -1)
            query_feat, _ = self.cross_attn(
                query=queries,
                key=patch_tokens,
                value=patch_tokens,
                need_weights=False,
            )
            part_feat = part_feat + self.cross_norm(query_feat)

        part_feat = self.part_norm(part_feat)

        parser_aux = {
            "part_probs": part_probs,
            "part_feat": part_feat,
        }

        return part_feat, part_probs, parser_aux


def infer_token_grid(num_tokens, image_h=256, image_w=128):
    """
    Infer token grid for ConvNeXt-like feature maps.
    For 256x128 input and stride 32, N is usually 8x4 = 32.
    For 384x128 input, N is usually 12x4 = 48.
    """

    aspect = image_h / float(image_w)

    best_h, best_w = None, None
    best_err = 1e9

    for h in range(1, num_tokens + 1):
        if num_tokens % h != 0:
            continue
        w = num_tokens // h
        err = abs((h / float(w)) - aspect)
        if err < best_err:
            best_err = err
            best_h, best_w = h, w

    return best_h, best_w


def internal_parser_regularization(
    part_probs,
    part_feat,
    image_h=256,
    image_w=128,
    entropy_weight=0.05,
    balance_weight=0.10,
    orth_weight=0.05,
    vertical_weight=0.10,
):
    """
    Self-supervised regularization for latent body parsing.

    No external masks are used.
    """

    B, N, K = part_probs.shape
    device = part_probs.device

    # -------------------------------
    # 1. Assignment entropy
    # Encourage confident token-to-part assignment.
    # -------------------------------
    entropy = -(part_probs * torch.log(part_probs + 1e-8)).sum(dim=-1)
    entropy_loss = entropy.mean()

    # -------------------------------
    # 2. Balanced part usage
    # Prevent all tokens from collapsing into one part.
    # -------------------------------
    mean_usage = part_probs.mean(dim=1)  # [B, K]
    target = torch.full_like(mean_usage, 1.0 / K)
    balance_loss = F.mse_loss(mean_usage, target)

    # -------------------------------
    # 3. Part feature orthogonality
    # Encourage different parts to represent different regions.
    # -------------------------------
    feat = F.normalize(part_feat, p=2, dim=-1)
    gram = torch.bmm(feat, feat.transpose(1, 2))  # [B, K, K]

    eye = torch.eye(K, device=device).unsqueeze(0)
    orth_loss = ((gram - eye) ** 2).mean()

    # -------------------------------
    # 4. Vertical ordering prior
    # Person images are roughly vertically aligned.
    # Part centers should follow top-to-bottom order.
    # -------------------------------
    grid_h, grid_w = infer_token_grid(N, image_h=image_h, image_w=image_w)

    y = torch.linspace(0, 1, steps=grid_h, device=device)
    y = y.view(grid_h, 1).repeat(1, grid_w).reshape(-1)  # [N]

    if y.numel() != N:
        vertical_loss = torch.tensor(0.0, device=device)
    else:
        weights = part_probs / (part_probs.sum(dim=1, keepdim=True) + 1e-6)
        centers = (weights * y.view(1, N, 1)).sum(dim=1)  # [B, K]

        # Encourage part 0 to be above part 1, etc.
        margin = 0.03
        vertical_loss = F.relu(
            centers[:, :-1] - centers[:, 1:] + margin
        ).mean()

    total = (
        entropy_weight * entropy_loss
        + balance_weight * balance_loss
        + orth_weight * orth_loss
        + vertical_weight * vertical_loss
    )

    loss_dict = {
        "loss_parser_entropy": entropy_loss,
        "loss_parser_balance": balance_loss,
        "loss_parser_orth": orth_loss,
        "loss_parser_vertical": vertical_loss,
        "loss_internal_parser": total,
    }

    return total, loss_dict