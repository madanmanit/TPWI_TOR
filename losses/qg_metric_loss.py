import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryGuidedTokenMetricLoss(nn.Module):
    """
    Batch-level Query-Guided Token Metric Loss.

    This trains the same type of asymmetric visible-token distance that we use
    at evaluation:

        occluded/query-like tokens -> clean/gallery-like reliable tokens

    It is fair for no-rerank evaluation because it only changes training.
    """

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg

        self.margin = float(getattr(cfg, "margin", 0.20))
        self.q_topk_ratio = float(getattr(cfg, "q_topk_ratio", 0.40))
        self.g_topk_ratio = float(getattr(cfg, "g_topk_ratio", 0.80))
        self.rel_power = float(getattr(cfg, "rel_power", 2.0))

        self.max_anchors = int(getattr(cfg, "max_anchors", 48))
        self.anchor_chunk_size = int(getattr(cfg, "anchor_chunk_size", 4))

        self.detach_gallery = bool(getattr(cfg, "detach_gallery", True))
        self.normalize_tokens = bool(getattr(cfg, "normalize_tokens", True))

        self.use_softplus = bool(getattr(cfg, "use_softplus", True))
        self.softplus_scale = float(getattr(cfg, "softplus_scale", 0.10))

        self.use_occ_to_clean = bool(getattr(cfg, "use_occ_to_clean", True))
        self.use_clean_to_clean = bool(getattr(cfg, "use_clean_to_clean", False))

        self.clean_token_source = str(
            getattr(cfg, "clean_token_source", "patch")
        ).lower()

        self.occ_token_source = str(
            getattr(cfg, "occ_token_source", "patch")
        ).lower()

    def _get_tokens(self, outputs, prefix="", source="patch"):
        if prefix:
            prefix = prefix + "_"

        if source in ["patch", "raw", "normal"]:
            return outputs.get(f"{prefix}patch_tokens", None)

        if source in ["completed", "completion"]:
            return outputs.get(f"{prefix}completed_patch_tokens", None)

        raise ValueError(f"Unknown token source: {source}")

    @staticmethod
    def _select_tokens(tokens, reliability, topk_ratio, rel_power):
        """
        tokens: [B, N, C]
        reliability: [B, N]

        Returns:
            selected_tokens: [B, K, C]
            selected_weights: [B, K]
        """
        if tokens is None or reliability is None:
            return None, None

        if tokens.dim() != 3:
            raise ValueError(f"tokens must be [B,N,C], got {tokens.shape}")

        if reliability.dim() != 2:
            raise ValueError(f"reliability must be [B,N], got {reliability.shape}")

        b, n, c = tokens.shape

        if reliability.shape[0] != b or reliability.shape[1] != n:
            raise ValueError(
                f"Shape mismatch: tokens={tokens.shape}, reliability={reliability.shape}"
            )

        k = max(1, int(round(n * float(topk_ratio))))

        reliability = reliability.float().clamp(0.0, 1.0)

        topk_rel, topk_idx = torch.topk(reliability, k=k, dim=1)

        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, c)
        selected_tokens = torch.gather(tokens, dim=1, index=gather_idx)

        selected_weights = topk_rel.clamp(0.0, 1.0).pow(float(rel_power))

        return selected_tokens, selected_weights

    def _qg_distance_matrix(
        self,
        q_tokens,
        g_tokens,
        q_rel,
        g_rel,
        q_labels,
        g_labels,
        exclude_diagonal=False,
    ):
        """
        Compute asymmetric query-guided token distance from q_tokens to g_tokens.

        q_tokens: [A/B, N, C]
        g_tokens: [B, N, C]

        Returns:
            distmat: [A, B]
        """
        device = q_tokens.device

        q_tokens = q_tokens.float()
        g_tokens = g_tokens.float()
        q_rel = q_rel.float()
        g_rel = g_rel.float()

        if self.normalize_tokens:
            q_tokens = F.normalize(q_tokens, p=2, dim=-1)
            g_tokens = F.normalize(g_tokens, p=2, dim=-1)

        q_sel, q_w = self._select_tokens(
            q_tokens,
            q_rel,
            topk_ratio=self.q_topk_ratio,
            rel_power=self.rel_power,
        )

        g_sel, _ = self._select_tokens(
            g_tokens,
            g_rel,
            topk_ratio=self.g_topk_ratio,
            rel_power=self.rel_power,
        )

        if q_sel is None or g_sel is None:
            return None

        if self.detach_gallery:
            g_sel = g_sel.detach()

        num_q = q_sel.size(0)
        num_g = g_sel.size(0)

        distmat = torch.empty(
            (num_q, num_g),
            device=device,
            dtype=torch.float32,
        )

        chunk = max(1, int(self.anchor_chunk_size))

        for qs in range(0, num_q, chunk):
            qe = min(qs + chunk, num_q)

            q_chunk = q_sel[qs:qe]          # [A, Kq, C]
            qw_chunk = q_w[qs:qe]           # [A, Kq]

            # [A, G, Kq, Kg]
            sim = torch.einsum("akc,bgc->abkg", q_chunk, g_sel).clamp(-1.0, 1.0)

            # For every selected query token, find best gallery token.
            # [A, G, Kq]
            best_sim = sim.max(dim=-1).values

            token_dist = 1.0 - best_sim

            denom = qw_chunk.sum(dim=1).clamp_min(1e-6)  # [A]

            # [A, G]
            block_dist = (token_dist * qw_chunk[:, None, :]).sum(dim=-1) / denom[:, None]

            distmat[qs:qe] = block_dist

        if exclude_diagonal and num_q == num_g:
            eye = torch.eye(num_q, device=device, dtype=torch.bool)
            distmat = distmat.masked_fill(eye, float("inf"))

        return distmat

    def _batch_hard_loss(
        self,
        distmat,
        q_labels,
        g_labels,
        exclude_diagonal=False,
    ):
        """
        Batch-hard metric loss over QG token distance.
        """
        if distmat is None:
            return None, {}

        device = distmat.device

        q_labels = q_labels.to(device)
        g_labels = g_labels.to(device)

        pos_mask = q_labels[:, None].eq(g_labels[None, :])
        neg_mask = ~pos_mask

        if exclude_diagonal and distmat.size(0) == distmat.size(1):
            eye = torch.eye(distmat.size(0), device=device, dtype=torch.bool)
            pos_mask = pos_mask & (~eye)

        valid_anchor = pos_mask.any(dim=1) & neg_mask.any(dim=1)

        if valid_anchor.sum() == 0:
            return None, {}

        pos_dist = distmat.masked_fill(~pos_mask, -1.0)
        hard_pos = pos_dist.max(dim=1).values

        neg_dist = distmat.masked_fill(~neg_mask, float("inf"))
        hard_neg = neg_dist.min(dim=1).values

        hard_pos = hard_pos[valid_anchor]
        hard_neg = hard_neg[valid_anchor]

        raw = hard_pos - hard_neg + self.margin

        if self.use_softplus:
            scale = max(self.softplus_scale, 1e-6)
            loss = F.softplus(raw / scale).mean() * scale
        else:
            loss = F.relu(raw).mean()

        stats = {
            "qg_pos": hard_pos.detach().mean(),
            "qg_neg": hard_neg.detach().mean(),
            "qg_active": (raw.detach() > 0).float().mean(),
        }

        return loss, stats

    def _sample_anchors(self, tokens, rel, labels):
        """
        Subsample anchors to keep training memory stable.
        """
        b = tokens.size(0)

        max_anchors = int(self.max_anchors)

        if max_anchors <= 0 or max_anchors >= b:
            return tokens, rel, labels

        perm = torch.randperm(b, device=tokens.device)[:max_anchors]

        return tokens[perm], rel[perm], labels[perm]

    def forward(self, outputs, labels):
        labels = labels.to(outputs["features"].device)

        losses = {}
        total = None
        count = 0

        # -------------------------------------------------
        # 1. Occluded/query branch -> clean/gallery branch
        # -------------------------------------------------
        if self.use_occ_to_clean:
            q_tokens = self._get_tokens(
                outputs,
                prefix="occ",
                source=self.occ_token_source,
            )

            g_tokens = self._get_tokens(
                outputs,
                prefix="",
                source=self.clean_token_source,
            )

            q_rel = outputs.get("occ_reliability", None)
            g_rel = outputs.get("reliability", None)

            if q_tokens is not None and g_tokens is not None and q_rel is not None and g_rel is not None:
                q_tokens, q_rel, q_labels = self._sample_anchors(q_tokens, q_rel, labels)

                distmat = self._qg_distance_matrix(
                    q_tokens=q_tokens,
                    g_tokens=g_tokens,
                    q_rel=q_rel,
                    g_rel=g_rel,
                    q_labels=q_labels,
                    g_labels=labels,
                    exclude_diagonal=False,
                )

                loss, stats = self._batch_hard_loss(
                    distmat=distmat,
                    q_labels=q_labels,
                    g_labels=labels,
                    exclude_diagonal=False,
                )

                if loss is not None:
                    total = loss if total is None else total + loss
                    count += 1

                    losses["loss_qg_metric_occ_clean"] = loss

                    for k, v in stats.items():
                        losses[f"{k}_occ_clean"] = v

        # -------------------------------------------------
        # 2. Clean branch -> clean branch
        # -------------------------------------------------
        if self.use_clean_to_clean:
            tokens = self._get_tokens(
                outputs,
                prefix="",
                source=self.clean_token_source,
            )

            rel = outputs.get("reliability", None)

            if tokens is not None and rel is not None:
                q_tokens, q_rel, q_labels = self._sample_anchors(tokens, rel, labels)

                distmat = self._qg_distance_matrix(
                    q_tokens=q_tokens,
                    g_tokens=tokens,
                    q_rel=q_rel,
                    g_rel=rel,
                    q_labels=q_labels,
                    g_labels=labels,
                    exclude_diagonal=False,
                )

                loss, stats = self._batch_hard_loss(
                    distmat=distmat,
                    q_labels=q_labels,
                    g_labels=labels,
                    exclude_diagonal=False,
                )

                if loss is not None:
                    total = loss if total is None else total + loss
                    count += 1

                    losses["loss_qg_metric_clean"] = loss

                    for k, v in stats.items():
                        losses[f"{k}_clean"] = v

        if total is None or count == 0:
            return None, {}

        total = total / float(count)
        losses["loss_qg_metric"] = total

        return total, losses