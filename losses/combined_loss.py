import torch
import torch.nn as nn

from losses.id_loss import CrossEntropyLabelSmooth
from losses.triplet_loss import TripletLoss
from losses.occlusion_token_loss import OcclusionTokenLoss
from losses.semantic_consistency_loss import SemanticConsistencyLoss
from losses.sparsity_loss import SparsityLoss
import torch.nn.functional as F
from models.modules.internal_body_parser import internal_parser_regularization
from losses.subcenter_arcface_loss import SubCenterArcFaceLoss
from losses.qg_metric_loss import QueryGuidedTokenMetricLoss

class CombinedLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.id_loss = CrossEntropyLabelSmooth(
            epsilon=float(cfg.loss.id.label_smoothing)
        ) if cfg.loss.id.enabled else None

        self.triplet_loss = TripletLoss(
            margin=float(cfg.loss.triplet.margin)
        ) if cfg.loss.triplet.enabled else None

        self.occlusion_loss = OcclusionTokenLoss() if cfg.loss.occlusion.enabled else None
        self.semantic_loss = SemanticConsistencyLoss() if cfg.loss.semantic.enabled else None
        self.sparsity_loss = SparsityLoss(
            target_mean=float(cfg.loss.sparsity.target_mean)
        ) if cfg.loss.sparsity.enabled else None

        self.subcenter_arcface_loss = None

        if hasattr(cfg.loss, "subcenter_arcface") and cfg.loss.subcenter_arcface.enabled:
            self.subcenter_arcface_loss = SubCenterArcFaceLoss(
                scale=float(getattr(cfg.loss.subcenter_arcface, "scale", 30.0)),
                margin=float(getattr(cfg.loss.subcenter_arcface, "margin", 0.25)),
                label_smoothing=float(
                    getattr(cfg.loss.subcenter_arcface, "label_smoothing", 0.0)
                ),
                easy_margin=bool(getattr(cfg.loss.subcenter_arcface, "easy_margin", False)),
            )
        self.qg_metric_loss = None

        qg_metric_cfg = getattr(cfg.loss, "qg_metric", None)

        if qg_metric_cfg is not None and getattr(qg_metric_cfg, "enabled", False):
            self.qg_metric_loss = QueryGuidedTokenMetricLoss(qg_metric_cfg)


    def _get_current_epoch(self, batch):
        """
        Optional epoch value passed from Trainer. If missing, return a large
        value so warm-start losses are active instead of silently disabled.
        """
        epoch = batch.get("epoch", None)
        if epoch is None:
            return 10 ** 9
        if torch.is_tensor(epoch):
            return int(epoch.detach().cpu().item())
        return int(epoch)

    def _make_clean_prototypes(self, clean_feat, labels, normalize=True, detach=True):
        """
        Build one clean-branch prototype per identity in the current mini-batch.
        Returns:
            prototypes: [P, C]
            unique_labels: [P]
        """
        if normalize:
            clean_feat = F.normalize(clean_feat, p=2, dim=1)

        if detach:
            clean_feat_for_proto = clean_feat.detach()
        else:
            clean_feat_for_proto = clean_feat

        unique_labels = torch.unique(labels)

        proto_list = []
        for pid in unique_labels:
            mask = labels == pid
            proto = clean_feat_for_proto[mask].mean(dim=0)
            if normalize:
                proto = F.normalize(proto, p=2, dim=0)
            proto_list.append(proto)

        prototypes = torch.stack(proto_list, dim=0)
        return prototypes, unique_labels

    def _labels_to_proto_indices(self, labels, unique_labels):
        """
        Convert original PID labels to compact prototype indices [0, P-1].
        """
        target = torch.empty_like(labels, dtype=torch.long)
        for idx, pid in enumerate(unique_labels):
            target[labels == pid] = idx
        return target

    def _clean_occ_proto_contrast(self, outputs, labels, proto_cfg):
        """
        Clean-to-occluded/completed prototype contrastive alignment.

        Clean branch features create identity prototypes. Occluded and completed
        branch features are trained to classify to their corresponding clean
        identity prototype within the mini-batch. This avoids strict same-index
        token matching and aligns identity-level representations instead.
        """
        feature_source = str(getattr(proto_cfg, "feature_source", "raw")).lower()

        if feature_source in ["raw", "before", "before_bn", "features_raw"]:
            clean_feat = outputs.get("features_raw", None)
            occ_feat = outputs.get("occ_features_raw", None)
            completed_feat = outputs.get("occ_completed_feat_raw", None)
            if completed_feat is None:
                completed_feat = outputs.get("completed_feat_raw", None)
        elif feature_source in ["bn", "after", "after_bn", "features"]:
            clean_feat = outputs.get("features", None)
            occ_feat = outputs.get("occ_features", None)
            completed_feat = outputs.get("occ_completed_feat", None)
            if completed_feat is None:
                completed_feat = outputs.get("completed_feat", None)
        else:
            raise ValueError(
                f"Unknown loss.clean_occ_proto_contrast.feature_source: {feature_source}"
            )

        if clean_feat is None:
            return None, {}

        # Need at least two identities in the batch for contrastive prototype CE.
        unique_check = torch.unique(labels)
        if unique_check.numel() < 2:
            return None, {}

        normalize = bool(getattr(proto_cfg, "normalize", True))
        detach_prototypes = bool(getattr(proto_cfg, "detach_prototypes", True))

        prototypes, unique_labels = self._make_clean_prototypes(
            clean_feat=clean_feat,
            labels=labels,
            normalize=normalize,
            detach=detach_prototypes,
        )

        query_feats = []
        query_labels = []
        stream_names = []

        if bool(getattr(proto_cfg, "use_clean", False)):
            query_feats.append(clean_feat)
            query_labels.append(labels)
            stream_names.append("clean")

        if bool(getattr(proto_cfg, "use_occ", True)) and occ_feat is not None:
            query_feats.append(occ_feat)
            query_labels.append(labels)
            stream_names.append("occ")

        if bool(getattr(proto_cfg, "use_completed", True)) and completed_feat is not None:
            query_feats.append(completed_feat)
            query_labels.append(labels)
            stream_names.append("completed")

        if len(query_feats) == 0:
            return None, {}

        z = torch.cat(query_feats, dim=0)
        y = torch.cat(query_labels, dim=0)

        if normalize:
            z = F.normalize(z, p=2, dim=1)
            prototypes = F.normalize(prototypes, p=2, dim=1)

        temperature = float(getattr(proto_cfg, "temperature", 0.20))
        label_smoothing = float(getattr(proto_cfg, "label_smoothing", 0.0))

        target = self._labels_to_proto_indices(y, unique_labels)
        logits = torch.matmul(z, prototypes.t()) / max(temperature, 1e-6)

        loss_proto = F.cross_entropy(
            logits,
            target,
            label_smoothing=label_smoothing,
        )

        with torch.no_grad():
            pred = torch.argmax(logits, dim=1)
            proto_acc = (pred == target).float().mean()

        aux = {
            "loss_clean_occ_proto_contrast": loss_proto,
            "proto_contrast_acc": proto_acc,
        }

        return loss_proto, aux


    def _supervised_contrastive_loss(
        self,
        features,
        labels,
        temperature=0.07,
        base_temperature=0.07,
        eps=1e-12,
    ):
        """
        Supervised contrastive loss over a mini-batch.

        This is useful when hard triplet becomes saturated and frequently
        returns zero. It uses all same-identity samples in the batch as
        positives, not only the hardest mined triplet.
        """
        if features is None or labels is None:
            return None

        if features.dim() != 2:
            features = features.view(features.size(0), -1)

        if features.size(0) <= 1:
            return None

        labels = labels.view(-1)
        if labels.numel() != features.size(0):
            return None

        unique_labels = torch.unique(labels)
        if unique_labels.numel() < 2:
            return None

        features = F.normalize(features, p=2, dim=1)

        labels_col = labels.contiguous().view(-1, 1)
        positive_mask = torch.eq(labels_col, labels_col.T).float().to(features.device)

        logits = torch.div(
            torch.matmul(features, features.T),
            max(float(temperature), eps),
        )

        # Numerical stability.
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        logits_mask = torch.ones_like(positive_mask)
        logits_mask.fill_diagonal_(0.0)

        positive_mask = positive_mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + eps)

        positive_count = positive_mask.sum(dim=1)
        valid = positive_count > 0

        if valid.sum() == 0:
            return None

        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / (
            positive_count + eps
        )

        loss = -(
            float(temperature) / max(float(base_temperature), eps)
        ) * mean_log_prob_pos[valid]

        return loss.mean()

    def _build_supcon_features(self, outputs, labels, supcon_cfg):
        """
        Collect clean / occluded / completed features for supervised contrastive loss.
        """
        feature_source = str(getattr(supcon_cfg, "feature_source", "raw")).lower()

        def pick(raw_key, bn_key):
            if feature_source in ["bn", "after", "after_bn", "features"]:
                return outputs.get(bn_key, None)
            return outputs.get(raw_key, None)

        feat_list = []
        label_list = []

        if bool(getattr(supcon_cfg, "use_clean", True)):
            clean_feat = pick("features_raw", "features")
            if clean_feat is not None:
                feat_list.append(clean_feat)
                label_list.append(labels)

        if bool(getattr(supcon_cfg, "use_occ", True)):
            occ_feat = pick("occ_features_raw", "occ_features")
            if occ_feat is not None:
                feat_list.append(occ_feat)
                label_list.append(labels)

        if bool(getattr(supcon_cfg, "use_completed", True)):
            completed_feat = pick("occ_completed_feat_raw", "occ_completed_feat")
            if completed_feat is None:
                completed_feat = pick("completed_feat_raw", "completed_feat")
            if completed_feat is not None:
                feat_list.append(completed_feat)
                label_list.append(labels)

        if len(feat_list) == 0:
            return None, None

        features = torch.cat(feat_list, dim=0)
        supcon_labels = torch.cat(label_list, dim=0)

        return features, supcon_labels


    def forward(self, outputs, batch):
        logits = outputs["logits"]

        triplet_feature_source = str(
            getattr(self.cfg.loss.triplet, "feature_source", "raw")
        ).lower()

        if triplet_feature_source in ["raw", "before", "before_bn", "features_raw"]:
            features = outputs.get("features_raw", outputs["features"])
        elif triplet_feature_source in ["bn", "after", "after_bn", "features"]:
            features = outputs["features"]
        else:
            raise ValueError(
                f"Unknown loss.triplet.feature_source: {triplet_feature_source}"
            )
        reliability = outputs.get("reliability", None)
        token_logits = outputs.get("token_logits", None)
        part_feat = outputs.get("part_feat", None)

        labels = batch["pids"]

        losses = {}
        total_loss = 0.0

        if self.id_loss is not None:
            loss_id = self.id_loss(logits, labels)
            losses["loss_id"] = loss_id
            total_loss = total_loss + float(self.cfg.loss.id.weight) * loss_id

        if self.subcenter_arcface_loss is not None:
            arcface_cosine = outputs.get("arcface_cosine", None)

            if arcface_cosine is not None:
                loss_arc = self.subcenter_arcface_loss(arcface_cosine, labels)

                losses["loss_subcenter_arcface"] = loss_arc

                w = float(getattr(self.cfg.loss.subcenter_arcface, "weight", 0.5))
                total_loss = total_loss + w * loss_arc
        if self.triplet_loss is not None:
            loss_tri = self.triplet_loss(features, labels)
            losses["loss_triplet"] = loss_tri
            total_loss = total_loss + float(self.cfg.loss.triplet.weight) * loss_tri

        if self.occlusion_loss is not None:
            token_labels = batch.get("token_labels", None)
            loss_occ = self.occlusion_loss(token_logits, token_labels)
            if loss_occ is not None:
                losses["loss_occ"] = loss_occ
                total_loss = total_loss + float(self.cfg.loss.occlusion.weight) * loss_occ

        if self.semantic_loss is not None:
            loss_sem = self.semantic_loss(part_feat)
            if loss_sem is not None:
                losses["loss_semantic"] = loss_sem
                total_loss = total_loss + float(self.cfg.loss.semantic.weight) * loss_sem

        if self.sparsity_loss is not None:
            loss_sparse = self.sparsity_loss(reliability)
            if loss_sparse is not None:
                losses["loss_sparse"] = loss_sparse
                total_loss = total_loss + float(self.cfg.loss.sparsity.weight) * loss_sparse

        # -------------------------------------------------
        # Internal parser regularization
        # -------------------------------------------------
        if getattr(self.cfg.model.internal_parser, "enabled", False):
            if outputs.get("aux_part_probs", None) is not None and outputs.get("aux_part_feat", None) is not None:

                parser_loss, parser_loss_dict = internal_parser_regularization(
                    part_probs=outputs["aux_part_probs"],
                    part_feat=outputs["aux_part_feat"],
                    image_h=getattr(self.cfg.dataset, "img_height", 256),
                    image_w=getattr(self.cfg.dataset, "img_width", 128),
                    entropy_weight=getattr(self.cfg.loss.internal_parser, "entropy_weight", 0.03),
                    balance_weight=getattr(self.cfg.loss.internal_parser, "balance_weight", 0.10),
                    orth_weight=getattr(self.cfg.loss.internal_parser, "orth_weight", 0.05),
                    vertical_weight=getattr(self.cfg.loss.internal_parser, "vertical_weight", 0.10),
                )

                total_loss = total_loss + parser_loss

                for k, v in parser_loss_dict.items():
                    losses[k] = v

        # -------------------------------------------------
        # Dual-branch occluded ID loss
        # -------------------------------------------------
        occ_id_cfg = getattr(self.cfg.loss, "occluded_id", None)

        if occ_id_cfg is not None and getattr(occ_id_cfg, "enabled", False):
            occ_logits = outputs.get("occ_logits", None)

            if occ_logits is not None and self.id_loss is not None:
                loss_occ_id = self.id_loss(occ_logits, labels)

                w = float(getattr(occ_id_cfg, "weight", 0.3))
                total_loss = total_loss + w * loss_occ_id
                losses["loss_occ_id"] = loss_occ_id

        # -------------------------------------------------
        # Dual-branch occluded triplet loss
        # -------------------------------------------------
        occ_triplet_cfg = getattr(self.cfg.loss, "occluded_triplet", None)

        if occ_triplet_cfg is not None and getattr(occ_triplet_cfg, "enabled", False):
            occ_feature_source = str(
                getattr(occ_triplet_cfg, "feature_source", "raw")
            ).lower()

            if occ_feature_source in ["raw", "before", "before_bn", "features_raw"]:
                occ_feat = outputs.get("occ_features_raw", None)
            elif occ_feature_source in ["bn", "after", "after_bn", "features"]:
                occ_feat = outputs.get("occ_features", None)
            else:
                raise ValueError(
                    f"Unknown loss.occluded_triplet.feature_source: {occ_feature_source}"
                )

            if occ_feat is not None and self.triplet_loss is not None:
                loss_occ_tri = self.triplet_loss(occ_feat, labels)

                w = float(getattr(occ_triplet_cfg, "weight", 0.3))
                total_loss = total_loss + w * loss_occ_tri
                losses["loss_occ_triplet"] = loss_occ_tri

        # -------------------------------------------------
        # Completed feature ID loss
        # -------------------------------------------------
        completed_id_cfg = getattr(self.cfg.loss, "completed_id", None)

        if completed_id_cfg is not None and getattr(completed_id_cfg, "enabled", False):
            completed_logits = outputs.get("occ_completed_logits", None)

            if completed_logits is None:
                completed_logits = outputs.get("completed_logits", None)

            if completed_logits is not None and self.id_loss is not None:
                loss_completed_id = self.id_loss(completed_logits, labels)

                w = float(getattr(completed_id_cfg, "weight", 0.3))
                total_loss = total_loss + w * loss_completed_id
                losses["loss_completed_id"] = loss_completed_id
        # -------------------------------------------------
        # Completed feature triplet loss
        # -------------------------------------------------
        completed_triplet_cfg = getattr(self.cfg.loss, "completed_triplet", None)

        if completed_triplet_cfg is not None and getattr(completed_triplet_cfg, "enabled", False):
            feature_source = str(
                getattr(completed_triplet_cfg, "feature_source", "raw")
            ).lower()

            if feature_source in ["raw", "before", "before_bn", "features_raw"]:
                completed_feat = outputs.get("occ_completed_feat_raw", None)

                if completed_feat is None:
                    completed_feat = outputs.get("completed_feat_raw", None)

            elif feature_source in ["bn", "after", "after_bn", "features"]:
                completed_feat = outputs.get("occ_completed_feat", None)

                if completed_feat is None:
                    completed_feat = outputs.get("completed_feat", None)

            else:
                raise ValueError(
                    f"Unknown loss.completed_triplet.feature_source: {feature_source}"
                )

            if completed_feat is not None and self.triplet_loss is not None:
                loss_completed_tri = self.triplet_loss(completed_feat, labels)

                w = float(getattr(completed_triplet_cfg, "weight", 0.3))
                total_loss = total_loss + w * loss_completed_tri
                losses["loss_completed_triplet"] = loss_completed_tri

        # -------------------------------------------------
        # Holistic-completed feature consistency
        # -------------------------------------------------
        completed_cons_cfg = getattr(self.cfg.loss, "completion_feature_consistency", None)

        if completed_cons_cfg is not None and getattr(completed_cons_cfg, "enabled", False):
            clean_feat = outputs.get("features_raw", None)
            completed_feat = outputs.get("occ_completed_feat_raw", None)

            if completed_feat is None:
                completed_feat = outputs.get("completed_feat_raw", None)

            if clean_feat is not None and completed_feat is not None:
                detach_clean = bool(getattr(completed_cons_cfg, "detach_clean", True))

                if detach_clean:
                    clean_for_loss = clean_feat.detach()
                else:
                    clean_for_loss = clean_feat

                clean_for_loss = F.normalize(clean_for_loss, p=2, dim=1)
                completed_for_loss = F.normalize(completed_feat, p=2, dim=1)

                loss_completion_feat_cons = 1.0 - (
                        clean_for_loss * completed_for_loss
                ).sum(dim=1).mean()

                w = float(getattr(completed_cons_cfg, "weight", 0.2))
                total_loss = total_loss + w * loss_completion_feat_cons
                losses["loss_completion_feature_consistency"] = loss_completion_feat_cons

        # -------------------------------------------------
        # Cross-modal triplet over holistic / occluded / completed features
        # -------------------------------------------------
        cross_modal_cfg = getattr(self.cfg.loss, "cross_modal_triplet", None)

        if cross_modal_cfg is not None and getattr(cross_modal_cfg, "enabled", False):
            feat_list = []

            clean_feat = outputs.get("features_raw", None)
            occ_feat = outputs.get("occ_features_raw", None)
            completed_feat = outputs.get("occ_completed_feat_raw", None)

            if clean_feat is not None:
                feat_list.append(clean_feat)

            if occ_feat is not None:
                feat_list.append(occ_feat)

            if completed_feat is not None:
                feat_list.append(completed_feat)

            if len(feat_list) >= 2 and self.triplet_loss is not None:
                cross_feats = torch.cat(feat_list, dim=0)
                cross_labels = labels.repeat(len(feat_list))

                loss_cross_modal_tri = self.triplet_loss(cross_feats, cross_labels)

                w = float(getattr(cross_modal_cfg, "weight", 0.3))
                total_loss = total_loss + w * loss_cross_modal_tri
                losses["loss_cross_modal_triplet"] = loss_cross_modal_tri

        # -------------------------------------------------
        # Supervised contrastive loss for mAP-oriented metric structure
        # -------------------------------------------------
        supcon_cfg = getattr(self.cfg.loss, "supcon", None)

        if supcon_cfg is not None and getattr(supcon_cfg, "enabled", False):
            current_epoch = self._get_current_epoch(batch)
            start_epoch = int(getattr(supcon_cfg, "start_epoch", 1))

            if current_epoch >= start_epoch:
                supcon_features, supcon_labels = self._build_supcon_features(
                    outputs=outputs,
                    labels=labels,
                    supcon_cfg=supcon_cfg,
                )

                if supcon_features is not None and supcon_labels is not None:
                    loss_supcon = self._supervised_contrastive_loss(
                        features=supcon_features,
                        labels=supcon_labels,
                        temperature=float(getattr(supcon_cfg, "temperature", 0.07)),
                        base_temperature=float(
                            getattr(supcon_cfg, "base_temperature", 0.07)
                        ),
                    )

                    if loss_supcon is not None:
                        w = float(getattr(supcon_cfg, "weight", 0.03))
                        total_loss = total_loss + w * loss_supcon
                        losses["loss_supcon"] = loss_supcon

        # -------------------------------------------------
        # Clean-to-occluded/completed prototype contrastive alignment
        # -------------------------------------------------
        proto_cfg = getattr(self.cfg.loss, "clean_occ_proto_contrast", None)

        if proto_cfg is not None and getattr(proto_cfg, "enabled", False):
            current_epoch = self._get_current_epoch(batch)
            start_epoch = int(getattr(proto_cfg, "start_epoch", 1))

            if current_epoch >= start_epoch:
                loss_proto, proto_dict = self._clean_occ_proto_contrast(
                    outputs=outputs,
                    labels=labels,
                    proto_cfg=proto_cfg,
                )

                if loss_proto is not None:
                    w = float(getattr(proto_cfg, "weight", 0.10))
                    total_loss = total_loss + w * loss_proto

                    for k, v in proto_dict.items():
                        losses[k] = v

        # -------------------------------------------------
        # Clean-occluded feature consistency
        # -------------------------------------------------
        cons_cfg = getattr(self.cfg.loss, "clean_occ_consistency", None)

        if cons_cfg is not None and getattr(cons_cfg, "enabled", False):
            clean_feat = outputs.get("features_raw", None)
            occ_feat = outputs.get("occ_features_raw", None)

            if clean_feat is not None and occ_feat is not None:
                clean_norm = F.normalize(clean_feat.detach(), p=2, dim=1)
                occ_norm = F.normalize(occ_feat, p=2, dim=1)

                loss_cons = 1.0 - (clean_norm * occ_norm).sum(dim=1).mean()

                w = float(getattr(cons_cfg, "weight", 0.2))
                total_loss = total_loss + w * loss_cons
                losses["loss_clean_occ_consistency"] = loss_cons

        # -------------------------------------------------
        # Reliability-guided visible identity losses
        # -------------------------------------------------
        # These losses train a visible-token descriptor directly.
        # This is different from visible_part_aux: it does not require
        # semantic part probabilities, only patch tokens + reliability.
        # -------------------------------------------------

        # -----------------------------
        # Clean visible ID loss
        # -----------------------------
        visible_id_cfg = getattr(self.cfg.loss, "visible_id", None)

        if visible_id_cfg is not None and getattr(visible_id_cfg, "enabled", False):
            visible_logits = outputs.get("visible_logits", None)

            if visible_logits is not None and self.id_loss is not None:
                loss_visible_id = self.id_loss(visible_logits, labels)

                w = float(getattr(visible_id_cfg, "weight", 0.3))
                total_loss = total_loss + w * loss_visible_id
                losses["loss_visible_id"] = loss_visible_id

        # -----------------------------
        # Clean visible triplet loss
        # -----------------------------
        visible_tri_cfg = getattr(self.cfg.loss, "visible_triplet", None)

        if visible_tri_cfg is not None and getattr(visible_tri_cfg, "enabled", False):
            visible_feature_source = str(
                getattr(visible_tri_cfg, "feature_source", "raw")
            ).lower()

            if visible_feature_source in ["raw", "before", "before_bn", "features_raw"]:
                visible_feat = outputs.get("visible_features_raw", None)
            elif visible_feature_source in ["bn", "after", "after_bn", "features"]:
                visible_feat = outputs.get("visible_features", None)
            else:
                raise ValueError(
                    f"Unknown loss.visible_triplet.feature_source: {visible_feature_source}"
                )

            if visible_feat is not None and self.triplet_loss is not None:
                loss_visible_tri = self.triplet_loss(visible_feat, labels)

                w = float(getattr(visible_tri_cfg, "weight", 0.3))
                total_loss = total_loss + w * loss_visible_tri
                losses["loss_visible_triplet"] = loss_visible_tri

        # -----------------------------
        # Occluded visible ID loss
        # -----------------------------
        occ_visible_id_cfg = getattr(self.cfg.loss, "occ_visible_id", None)

        if (
            occ_visible_id_cfg is not None
            and getattr(occ_visible_id_cfg, "enabled", False)
        ):
            occ_visible_logits = outputs.get("occ_visible_logits", None)

            if occ_visible_logits is not None and self.id_loss is not None:
                loss_occ_visible_id = self.id_loss(occ_visible_logits, labels)

                w = float(getattr(occ_visible_id_cfg, "weight", 0.2))
                total_loss = total_loss + w * loss_occ_visible_id
                losses["loss_occ_visible_id"] = loss_occ_visible_id

        # -----------------------------
        # Occluded visible triplet loss
        # -----------------------------
        occ_visible_tri_cfg = getattr(self.cfg.loss, "occ_visible_triplet", None)

        if (
            occ_visible_tri_cfg is not None
            and getattr(occ_visible_tri_cfg, "enabled", False)
        ):
            occ_visible_feature_source = str(
                getattr(occ_visible_tri_cfg, "feature_source", "raw")
            ).lower()

            if occ_visible_feature_source in ["raw", "before", "before_bn", "features_raw"]:
                occ_visible_feat = outputs.get("occ_visible_features_raw", None)
            elif occ_visible_feature_source in ["bn", "after", "after_bn", "features"]:
                occ_visible_feat = outputs.get("occ_visible_features", None)
            else:
                raise ValueError(
                    f"Unknown loss.occ_visible_triplet.feature_source: "
                    f"{occ_visible_feature_source}"
                )

            if occ_visible_feat is not None and self.triplet_loss is not None:
                loss_occ_visible_tri = self.triplet_loss(occ_visible_feat, labels)

                w = float(getattr(occ_visible_tri_cfg, "weight", 0.2))
                total_loss = total_loss + w * loss_occ_visible_tri
                losses["loss_occ_visible_triplet"] = loss_occ_visible_tri

        # -----------------------------
        # Clean-occluded visible consistency
        # -----------------------------
        visible_cons_cfg = getattr(self.cfg.loss, "visible_clean_occ_consistency", None)

        if (
            visible_cons_cfg is not None
            and getattr(visible_cons_cfg, "enabled", False)
        ):
            clean_visible = outputs.get("features_raw", None)
            occ_visible = outputs.get("occ_visible_features_raw", None)

            if clean_visible is not None and occ_visible is not None:
                detach_clean = bool(getattr(visible_cons_cfg, "detach_clean", True))

                if detach_clean:
                    clean_visible_for_loss = clean_visible.detach()
                else:
                    clean_visible_for_loss = clean_visible

                clean_visible_for_loss = F.normalize(
                    clean_visible_for_loss,
                    p=2,
                    dim=1,
                )
                occ_visible_for_loss = F.normalize(
                    occ_visible,
                    p=2,
                    dim=1,
                )

                loss_visible_cons = 1.0 - (
                    clean_visible_for_loss * occ_visible_for_loss
                ).sum(dim=1).mean()

                w = float(getattr(visible_cons_cfg, "weight", 0.15))
                total_loss = total_loss + w * loss_visible_cons
                losses["loss_visible_clean_occ_consistency"] = loss_visible_cons

        # -------------------------------------------------
        # Query-guided token metric loss
        # -------------------------------------------------
        qg_metric_cfg = getattr(self.cfg.loss, "qg_metric", None)

        if (
            self.qg_metric_loss is not None
            and qg_metric_cfg is not None
            and getattr(qg_metric_cfg, "enabled", False)
        ):
            loss_qg_metric, qg_metric_dict = self.qg_metric_loss(outputs, labels)

            if loss_qg_metric is not None:
                w = float(getattr(qg_metric_cfg, "weight", 0.05))

                total_loss = total_loss + w * loss_qg_metric

                for k, v in qg_metric_dict.items():
                    losses[k] = v

        # -------------------------------------------------
        # Reliability-aware visible-part auxiliary losses
        # -------------------------------------------------
        visible_part_cfg = getattr(self.cfg.loss, "visible_part_aux", None)

        if visible_part_cfg is not None and getattr(visible_part_cfg, "enabled", False):

            # -----------------------------
            # Clean visible-part ID loss
            # -----------------------------
            part_logits = outputs.get("visible_part_logits", None)

            if part_logits is not None and self.id_loss is not None:
                loss_part_id = self.id_loss(part_logits, labels)

                w = float(getattr(visible_part_cfg, "id_weight", 0.3))
                total_loss = total_loss + w * loss_part_id
                losses["loss_visible_part_id"] = loss_part_id

            # -----------------------------
            # Clean visible-part triplet loss
            # -----------------------------
            part_feat = outputs.get("visible_part_feat", None)

            if part_feat is not None and self.triplet_loss is not None:
                loss_part_tri = self.triplet_loss(part_feat, labels)

                w = float(getattr(visible_part_cfg, "triplet_weight", 0.3))
                total_loss = total_loss + w * loss_part_tri
                losses["loss_visible_part_triplet"] = loss_part_tri

            # -----------------------------
            # Occluded branch visible-part ID loss
            # -----------------------------
            occ_part_logits = outputs.get("occ_visible_part_logits", None)

            if occ_part_logits is not None and self.id_loss is not None:
                loss_occ_part_id = self.id_loss(occ_part_logits, labels)

                w = float(getattr(visible_part_cfg, "occ_id_weight", 0.15))
                total_loss = total_loss + w * loss_occ_part_id
                losses["loss_occ_visible_part_id"] = loss_occ_part_id

            # -----------------------------
            # Occluded branch visible-part triplet loss
            # -----------------------------
            occ_part_feat = outputs.get("occ_visible_part_feat", None)

            if occ_part_feat is not None and self.triplet_loss is not None:
                loss_occ_part_tri = self.triplet_loss(occ_part_feat, labels)

                w = float(getattr(visible_part_cfg, "occ_triplet_weight", 0.15))
                total_loss = total_loss + w * loss_occ_part_tri
                losses["loss_occ_visible_part_triplet"] = loss_occ_part_tri

            # -----------------------------
            # Clean-occluded visible-part consistency
            # -----------------------------
            if bool(getattr(visible_part_cfg, "consistency_enabled", True)):
                clean_part_raw = outputs.get("visible_part_feat_raw", None)
                occ_part_raw = outputs.get("occ_visible_part_feat_raw", None)

                if clean_part_raw is not None and occ_part_raw is not None:
                    detach_clean = bool(getattr(visible_part_cfg, "detach_clean", True))

                    if detach_clean:
                        clean_part_for_loss = clean_part_raw.detach()
                    else:
                        clean_part_for_loss = clean_part_raw

                    clean_part_for_loss = F.normalize(clean_part_for_loss, p=2, dim=1)
                    occ_part_for_loss = F.normalize(occ_part_raw, p=2, dim=1)

                    loss_part_cons = 1.0 - (
                            clean_part_for_loss * occ_part_for_loss
                    ).sum(dim=1).mean()

                    w = float(getattr(visible_part_cfg, "consistency_weight", 0.1))
                    total_loss = total_loss + w * loss_part_cons
                    losses["loss_visible_part_consistency"] = loss_part_cons

        # -------------------------------------------------
        # Occluded-student / clean-teacher distillation
        # -------------------------------------------------
        teacher_cfg = getattr(self.cfg.loss, "teacher_distillation", None)

        if teacher_cfg is not None and getattr(teacher_cfg, "enabled", False):

            # ---------------------------------------------
            # Feature distillation
            # ---------------------------------------------
            if bool(getattr(teacher_cfg, "feature_enabled", True)):
                feature_source = str(
                    getattr(teacher_cfg, "feature_source", "raw")
                ).lower()

                if feature_source == "bn":
                    teacher_feat = outputs.get("teacher_features", None)
                    student_feat = outputs.get("occ_features", None)
                else:
                    teacher_feat = outputs.get("teacher_features_raw", None)
                    student_feat = outputs.get("occ_features_raw", None)

                if teacher_feat is None:
                    # fallback if teacher only returned final feature tensor
                    teacher_feat = outputs.get("teacher_features", None)

                if student_feat is None:
                    # fallback for non-dual branch
                    student_feat = outputs.get("features_raw", None)

                if teacher_feat is not None and student_feat is not None:
                    teacher_feat = teacher_feat.detach()

                    teacher_feat = F.normalize(teacher_feat, p=2, dim=1)
                    student_feat = F.normalize(student_feat, p=2, dim=1)

                    loss_teacher_feat = 1.0 - (
                        teacher_feat * student_feat
                    ).sum(dim=1).mean()

                    w = float(getattr(teacher_cfg, "feature_weight", 0.3))
                    total_loss = total_loss + w * loss_teacher_feat
                    losses["loss_teacher_feature"] = loss_teacher_feat

            # ---------------------------------------------
            # Logit distillation
            # ---------------------------------------------
            if bool(getattr(teacher_cfg, "logit_enabled", True)):
                teacher_logits = outputs.get("teacher_logits", None)
                student_logits = outputs.get("occ_logits", None)

                if student_logits is None:
                    student_logits = outputs.get("logits", None)

                if teacher_logits is not None and student_logits is not None:
                    teacher_logits = teacher_logits.detach()

                    T = float(getattr(teacher_cfg, "temperature", 4.0))

                    loss_teacher_logit = F.kl_div(
                        F.log_softmax(student_logits / T, dim=1),
                        F.softmax(teacher_logits / T, dim=1),
                        reduction="batchmean",
                    ) * (T * T)

                    w = float(getattr(teacher_cfg, "logit_weight", 0.05))
                    total_loss = total_loss + w * loss_teacher_logit
                    losses["loss_teacher_logit"] = loss_teacher_logit

            # ---------------------------------------------
            # Token distillation
            # ---------------------------------------------
            if bool(getattr(teacher_cfg, "token_enabled", True)):
                teacher_tokens = outputs.get("teacher_patch_tokens", None)

                token_source = str(
                    getattr(teacher_cfg, "student_token_source", "completed")
                ).lower()

                if token_source == "raw":
                    student_tokens = outputs.get("occ_patch_tokens", None)
                else:
                    student_tokens = outputs.get("occ_completed_patch_tokens", None)

                if student_tokens is None:
                    student_tokens = outputs.get("patch_tokens", None)

                if teacher_tokens is not None and student_tokens is not None:
                    teacher_tokens = teacher_tokens.detach()

                    if teacher_tokens.shape == student_tokens.shape:
                        teacher_tokens = F.normalize(teacher_tokens, p=2, dim=-1)
                        student_tokens = F.normalize(student_tokens, p=2, dim=-1)

                        token_dist = 1.0 - (
                            teacher_tokens * student_tokens
                        ).sum(dim=-1)

                        visible_target = outputs.get("occ_token_visible_target", None)

                        if visible_target is not None:
                            visible_target = visible_target.to(student_tokens.device).float()

                            occluded_weight = float(
                                getattr(teacher_cfg, "token_occluded_weight", 1.0)
                            )
                            visible_weight = float(
                                getattr(teacher_cfg, "token_visible_weight", 0.2)
                            )

                            token_weight = (
                                (1.0 - visible_target) * occluded_weight
                                + visible_target * visible_weight
                            )

                            loss_teacher_token = (
                                token_dist * token_weight
                            ).sum() / (token_weight.sum() + 1e-6)

                        else:
                            loss_teacher_token = token_dist.mean()

                        w = float(getattr(teacher_cfg, "token_weight", 0.1))
                        total_loss = total_loss + w * loss_teacher_token
                        losses["loss_teacher_token"] = loss_teacher_token
        # -------------------------------------------------
        # Feature completion reconstruction loss
        # -------------------------------------------------
        completion_cfg = getattr(self.cfg.loss, "feature_completion", None)

        if completion_cfg is not None and getattr(completion_cfg, "enabled", False):
            clean_tokens = outputs.get("patch_tokens", None)
            occ_completed_tokens = outputs.get("occ_completed_patch_tokens", None)
            visible_target = outputs.get("occ_token_visible_target", None)

            if (
                    clean_tokens is not None
                    and occ_completed_tokens is not None
                    and visible_target is not None
            ):
                visible_target = visible_target.to(occ_completed_tokens.device).float()

                if clean_tokens.shape != occ_completed_tokens.shape:
                    raise ValueError(
                        f"Feature completion shape mismatch: "
                        f"clean_tokens={clean_tokens.shape}, "
                        f"occ_completed_tokens={occ_completed_tokens.shape}"
                    )

                detach_clean = bool(getattr(completion_cfg, "detach_clean", True))

                if detach_clean:
                    clean_tokens_for_loss = clean_tokens.detach()
                else:
                    clean_tokens_for_loss = clean_tokens

                clean_tokens_for_loss = F.normalize(clean_tokens_for_loss, p=2, dim=-1)
                occ_completed_tokens = F.normalize(occ_completed_tokens, p=2, dim=-1)

                token_dist = 1.0 - (
                        clean_tokens_for_loss * occ_completed_tokens
                ).sum(dim=-1)

                occluded_weight = float(getattr(completion_cfg, "occluded_weight", 1.0))
                visible_weight = float(getattr(completion_cfg, "visible_weight", 0.1))

                token_weight = (
                        (1.0 - visible_target) * occluded_weight
                        + visible_target * visible_weight
                )

                loss_completion = (token_dist * token_weight).sum() / (
                        token_weight.sum() + 1e-6
                )

                w = float(getattr(completion_cfg, "weight", 0.2))

                total_loss = total_loss + w * loss_completion
                losses["loss_feature_completion"] = loss_completion
        # -------------------------------------------------
        # Token-level clean-occluded consistency
        # -------------------------------------------------
        token_cons_cfg = getattr(self.cfg.loss, "token_consistency", None)

        if token_cons_cfg is not None and getattr(token_cons_cfg, "enabled", False):
            clean_tokens = outputs.get("patch_tokens", None)
            occ_tokens = outputs.get("occ_patch_tokens", None)
            visible_target = outputs.get("occ_token_visible_target", None)

            if clean_tokens is not None and occ_tokens is not None and visible_target is not None:
                visible_target = visible_target.to(occ_tokens.device).float()

                if clean_tokens.shape != occ_tokens.shape:
                    raise ValueError(
                        f"Token consistency shape mismatch: "
                        f"clean_tokens={clean_tokens.shape}, occ_tokens={occ_tokens.shape}"
                    )

                if visible_target.shape[:2] != occ_tokens.shape[:2]:
                    raise ValueError(
                        f"Visible target shape mismatch: "
                        f"visible_target={visible_target.shape}, occ_tokens={occ_tokens.shape}"
                    )

                detach_clean = bool(getattr(token_cons_cfg, "detach_clean", True))

                if detach_clean:
                    clean_tokens_for_loss = clean_tokens.detach()
                else:
                    clean_tokens_for_loss = clean_tokens

                clean_tokens_for_loss = F.normalize(clean_tokens_for_loss, p=2, dim=-1)
                occ_tokens_for_loss = F.normalize(occ_tokens, p=2, dim=-1)

                # cosine distance per token: [B, N]
                token_dist = 1.0 - (clean_tokens_for_loss * occ_tokens_for_loss).sum(dim=-1)

                # apply loss only on visible tokens in the occluded image
                loss_token_cons = (token_dist * visible_target).sum() / (
                        visible_target.sum() + 1e-6
                )

                w = float(getattr(token_cons_cfg, "weight", 0.05))
                total_loss = total_loss + w * loss_token_cons
                losses["loss_token_consistency"] = loss_token_cons

        # -------------------------------------------------
        # Self-occlusion reliability supervision
        # -------------------------------------------------
        if getattr(self.cfg.model.self_occlusion, "enabled", False):
            dual_branch = getattr(self.cfg.model.self_occlusion, "dual_branch", False)

            if dual_branch:
                token_logits_for_rel = outputs.get("occ_token_logits", None)
                target = outputs.get("occ_token_visible_target", None)
            else:
                token_logits_for_rel = outputs.get("token_logits", None)
                target = outputs.get("token_visible_target", None)

            if token_logits_for_rel is not None and target is not None:
                target = target.to(token_logits_for_rel.device).float()

                if token_logits_for_rel.dim() == 3 and token_logits_for_rel.size(-1) > 1:
                    visible_logits = token_logits_for_rel[..., 0] - torch.logsumexp(
                        token_logits_for_rel[..., 1:],
                        dim=-1
                    )

                elif token_logits_for_rel.dim() == 3 and token_logits_for_rel.size(-1) == 1:
                    visible_logits = token_logits_for_rel[..., 0]

                elif token_logits_for_rel.dim() == 2:
                    visible_logits = token_logits_for_rel

                else:
                    raise ValueError(
                        f"Unexpected token_logits shape for self-occlusion loss: {token_logits_for_rel.shape}"
                    )

                reliability_loss = F.binary_cross_entropy_with_logits(
                    visible_logits,
                    target,
                )

                w = float(getattr(self.cfg.loss.self_occlusion, "weight", 0.05))

                total_loss = total_loss + w * reliability_loss
                losses["loss_self_occ_reliability"] = reliability_loss
        losses["total_loss"] = total_loss
        return losses