import math

import torch
import torch.nn.functional as F


def _infer_token_hw(num_tokens, image_h=256, image_w=128):
    target_ratio = float(image_h) / float(image_w)

    best_h, best_w = None, None
    best_err = 1e9

    for h in range(1, num_tokens + 1):
        if num_tokens % h != 0:
            continue

        w = num_tokens // h
        ratio = float(h) / float(w)
        err = abs(ratio - target_ratio)

        if err < best_err:
            best_err = err
            best_h, best_w = h, w

    if best_h is None:
        side = int(round(math.sqrt(num_tokens)))
        best_h, best_w = side, max(1, num_tokens // side)

    return best_h, best_w


def _build_spatial_prior(num_tokens, device, image_h=256, image_w=128):
    token_h, token_w = _infer_token_hw(
        num_tokens=num_tokens,
        image_h=image_h,
        image_w=image_w,
    )

    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, token_h, device=device),
        torch.linspace(0.0, 1.0, token_w, device=device),
        indexing="ij",
    )

    coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=1)

    if coords.size(0) != num_tokens:
        return torch.zeros((num_tokens, num_tokens), device=device)

    dist = torch.cdist(coords, coords, p=2)
    prior = torch.exp(-(dist ** 2) / (2.0 * 0.20 * 0.20))

    return prior


def _topk_reliability_mask(rel, topk_ratio=0.50, rel_thresh=0.30):
    """
    rel: [B, N]
    returns:
        mask: [B, N] bool
    """
    rel = torch.nan_to_num(
        rel.float(),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    ).clamp(0.0, 1.0)

    B, N = rel.shape

    mask = rel >= float(rel_thresh)

    if 0.0 < float(topk_ratio) < 1.0:
        k = max(1, int(round(N * float(topk_ratio))))
        vals, _ = torch.topk(rel, k=k, dim=1)
        thresh = vals[:, -1:].detach()
        mask = mask & (rel >= thresh)

    # Guarantee at least one valid token per image.
    empty = mask.sum(dim=1) == 0
    if empty.any():
        best_idx = rel.argmax(dim=1)
        mask[empty] = False
        mask[empty, best_idx[empty]] = True

    return mask


@torch.no_grad()
def compute_query_guided_visible_token_distance(
    q_tokens,
    g_tokens,
    q_rel,
    g_rel,
    q_topk_ratio=0.50,
    g_topk_ratio=0.60,
    q_rel_thresh=0.30,
    g_rel_thresh=0.25,
    rel_power=2.0,
    symmetric_weight=0.0,
    spatial_weight=0.05,
    q_chunk_size=8,
    g_chunk_size=64,
    image_h=256,
    image_w=128,
    device=None,
):
    """
    Query-guided visible token matching.

    For each reliable query token:
        find the best matching reliable gallery token.

    This is intentionally asymmetric by default:
        query visible tokens -> gallery reliable tokens

    That is suitable for occluded ReID because query images are often partial,
    while gallery images are more complete.

    Inputs:
        q_tokens: [Q, N, C]
        g_tokens: [G, N, C]
        q_rel:    [Q, N]
        g_rel:    [G, N]

    Output:
        distmat: [Q, G] CPU tensor
    """

    if device is None:
        device = q_tokens.device

    if q_rel.dim() == 3:
        q_rel = q_rel.squeeze(-1)

    if g_rel.dim() == 3:
        g_rel = g_rel.squeeze(-1)

    Q, N, C = q_tokens.shape
    G = g_tokens.shape[0]

    out = torch.empty((Q, G), dtype=torch.float32, device="cpu")

    spatial_prior = None
    if float(spatial_weight) > 0:
        spatial_prior = _build_spatial_prior(
            num_tokens=N,
            device=device,
            image_h=image_h,
            image_w=image_w,
        )

    for qs in range(0, Q, int(q_chunk_size)):
        qe = min(Q, qs + int(q_chunk_size))

        q_tok = q_tokens[qs:qe].to(device, non_blocking=True).float()
        q_r = q_rel[qs:qe].to(device, non_blocking=True).float()

        q_tok = torch.nan_to_num(q_tok, nan=0.0, posinf=1.0, neginf=-1.0)
        q_tok = F.normalize(q_tok, p=2, dim=-1)

        q_r = torch.nan_to_num(q_r, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        q_mask = _topk_reliability_mask(
            q_r,
            topk_ratio=q_topk_ratio,
            rel_thresh=q_rel_thresh,
        )

        q_weight = q_r.clamp(min=1e-6).pow(float(rel_power)) * q_mask.float()
        q_denom = q_weight.sum(dim=1, keepdim=True).clamp(min=1e-6)

        for gs in range(0, G, int(g_chunk_size)):
            ge = min(G, gs + int(g_chunk_size))

            g_tok = g_tokens[gs:ge].to(device, non_blocking=True).float()
            g_r = g_rel[gs:ge].to(device, non_blocking=True).float()

            g_tok = torch.nan_to_num(g_tok, nan=0.0, posinf=1.0, neginf=-1.0)
            g_tok = F.normalize(g_tok, p=2, dim=-1)

            g_r = torch.nan_to_num(g_r, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            g_mask = _topk_reliability_mask(
                g_r,
                topk_ratio=g_topk_ratio,
                rel_thresh=g_rel_thresh,
            )

            # sim: [Bq, Bg, Nq, Ng]
            sim = torch.einsum("qnc,gmc->qgnm", q_tok, g_tok)

            # Gallery reliability mask.
            sim = sim.masked_fill(
                ~g_mask.view(1, ge - gs, 1, N),
                -1e4,
            )

            if spatial_prior is not None:
                sim = sim + float(spatial_weight) * spatial_prior.view(1, 1, N, N)

            # For every query token, find best gallery token.
            best_g_for_q = sim.max(dim=-1).values
            best_g_for_q = best_g_for_q.clamp(-1.0, 1.0)

            q2g_score = (
                best_g_for_q * q_weight.view(qe - qs, 1, N)
            ).sum(dim=-1) / q_denom.view(qe - qs, 1)

            if float(symmetric_weight) > 0:
                g_weight = g_r.clamp(min=1e-6).pow(float(rel_power)) * g_mask.float()
                g_denom = g_weight.sum(dim=1, keepdim=True).clamp(min=1e-6)

                # Query reliability mask for reverse direction.
                sim_rev = torch.einsum("qnc,gmc->qgnm", q_tok, g_tok)

                sim_rev = sim_rev.masked_fill(
                    ~q_mask.view(qe - qs, 1, N, 1),
                    -1e4,
                )

                if spatial_prior is not None:
                    sim_rev = sim_rev + float(spatial_weight) * spatial_prior.view(1, 1, N, N)

                # For every gallery token, find best query token.
                best_q_for_g = sim_rev.max(dim=2).values
                best_q_for_g = best_q_for_g.clamp(-1.0, 1.0)

                g2q_score = (
                    best_q_for_g * g_weight.view(1, ge - gs, N)
                ).sum(dim=-1) / g_denom.view(1, ge - gs)

                score = (
                    (1.0 - float(symmetric_weight)) * q2g_score
                    + float(symmetric_weight) * g2q_score
                )
            else:
                score = q2g_score

            dist = 1.0 - score
            dist = torch.nan_to_num(dist, nan=2.0, posinf=2.0, neginf=0.0)
            dist = dist.clamp(0.0, 2.0)

            out[qs:qe, gs:ge] = dist.detach().cpu()

    return out