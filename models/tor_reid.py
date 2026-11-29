import torch
import torch.nn as nn

from models.backbones.backbone import Backbone
from models.modules.semantic_token_align import SemanticTokenAlign
from models.modules.occlusion_reliability_head import OcclusionReliabilityHead
from models.modules.occlusion_reasoning_block import OcclusionReasoningBlock
from models.modules.reliable_token_pool import ReliableTokenPool
from models.modules.fusion_head import FusionHead
from models.heads import BNNeck
from models.modules.camera_token import CameraToken
from models.modules.internal_body_parser import InternalBodyParser
from models.modules.self_occlusion import SelfOcclusionGenerator, pixel_mask_to_token_visible
from models.heads.subcenter_arcface import SubCenterArcFaceHead
from models.modules.reliability_guided_completion import ReliabilityGuidedTokenCompletion
from models.modules.visible_part_descriptor import VisiblePartDescriptorHead
from models.modules.real_occluder_generator import RealOccluderGenerator
from models.modules.geometry_aware_oia import GeometryAwareOIA
from models.modules.freestyle_occlusion import ShapePriorFreestyleOcclusion
from models.modules.hybrid_occlusion import HybridOcclusionGenerator
from models.modules.cross_attention_completion import CrossAttentionTokenCompletion
from models.modules.visible_part_aux_head import VisiblePartAuxHead
import torch.nn.functional as F
from models.modules.completion_feature_head import CompletionFeatureHead
from models.modules.reliability_visible_pool import ReliabilityVisiblePool
from models.modules.visible_identity_head import VisibleIdentityHead

class TORReID(nn.Module):

    def __init__(self, cfg, num_classes):

        super().__init__()

        self.cfg = cfg
        self.num_classes = num_classes

        self.backbone = Backbone(cfg)

        embed_dim = cfg.model.embed_dim

        self.semantic_align = (
            SemanticTokenAlign(cfg)
            if cfg.model.semantic_align.enabled else None
        )

        self.reliability_head = (
            OcclusionReliabilityHead(cfg)
            if cfg.model.reliability_head.enabled else None
        )

        self.reasoning = (
            OcclusionReasoningBlock(cfg)
            if cfg.model.reasoning.enabled else None
        )

        self.pool = (
            ReliableTokenPool(cfg)
            if cfg.model.token_pool.enabled else None
        )

        self.fusion = (
            FusionHead(cfg)
            if cfg.model.fusion.enabled else None
        )

        self.bnneck = BNNeck(embed_dim, num_classes)
        self.arcface_head = None

        if hasattr(cfg.model, "subcenter_arcface") and cfg.model.subcenter_arcface.enabled:
            self.arcface_head = SubCenterArcFaceHead(
                in_features=embed_dim,
                num_classes=num_classes,
                num_subcenters=int(getattr(cfg.model.subcenter_arcface, "num_subcenters", 3)),
            )
        if cfg.model.camera_embed.enabled:

            self.camera_token = CameraToken(
                cfg.model.camera_embed.num_cameras,
                cfg.model.embed_dim
            )

        else:
            self.camera_token = None
        self.use_internal_parser = getattr(cfg.model.internal_parser, "enabled", False)

        if self.use_internal_parser:
            self.internal_parser = InternalBodyParser(cfg)
        else:
            self.internal_parser = None

        self.self_occlusion = None

        if hasattr(cfg.model, "self_occlusion"):
            occ_mode = str(
                getattr(cfg.model.self_occlusion, "mode", "rectangle")
            ).lower()

            if occ_mode in [
                "freestyle",
                "freestyle_shape",
                "shape_prior",
                "shape_prior_freestyle",
            ]:
                self.self_occlusion = ShapePriorFreestyleOcclusion(cfg)

            elif occ_mode in [
                "hybrid",
                "hybrid_occlusion",
                "rectangle_oia_hybrid",
            ]:
                self.self_occlusion = HybridOcclusionGenerator(cfg)

            elif occ_mode in [
                "realistic_oia",
                "geometry_oia",
                "geometry_aware_oia",
                "lower_body_oia",
            ]:
                self.self_occlusion = GeometryAwareOIA(cfg)

            elif occ_mode in ["real_object", "real_objects", "object_bank"]:
                self.self_occlusion = RealOccluderGenerator(cfg)

            else:
                self.self_occlusion = SelfOcclusionGenerator(cfg)

        self.feature_completion = None


        if hasattr(cfg.model, "feature_completion") and cfg.model.feature_completion.enabled:
            completion_type = str(
                getattr(cfg.model.feature_completion, "type", "self_attention")
            ).lower()

            if completion_type in ["cross_attention", "cross_attn", "visible_cross_attention"]:
                self.feature_completion = CrossAttentionTokenCompletion(cfg)
            else:
                self.feature_completion = ReliabilityGuidedTokenCompletion(cfg)

        self.completed_feature_head = None

        if (
                hasattr(cfg.model, "completed_feature")
                and cfg.model.completed_feature.enabled
        ):
            self.completed_feature_head = CompletionFeatureHead(cfg, num_classes)

        self.visible_part_descriptor = None
        if (
                hasattr(cfg.model, "visible_part_descriptor")
                and cfg.model.visible_part_descriptor.enabled
        ):
            self.visible_part_descriptor = VisiblePartDescriptorHead(cfg)

        self.visible_part_aux_head = None

        if (
                hasattr(cfg.model, "visible_part_aux")
                and cfg.model.visible_part_aux.enabled
        ):
            self.visible_part_aux_head = VisiblePartAuxHead(cfg, num_classes)

        self.visible_pool = ReliabilityVisiblePool(cfg)
        self.visible_matching_enabled = self.visible_pool.enabled
        self.visible_identity_head = None

        if hasattr(cfg.model, "visible_identity") and cfg.model.visible_identity.enabled:
            self.visible_identity_head = VisibleIdentityHead(cfg, num_classes)

    def _forward_single(self, images, camids=None, pixel_occ_mask=None):
        token_visible_target = None

        tokens = self.backbone(images)

        # Every downstream module (ORB, STA, RTP, completion and parser) treats
        # index 0 as a non-spatial camera/special token. ConvNeXt does not
        # produce such a token. Keep the historical path by default so that
        # previously reported results remain reproducible; the opt-in corrected
        # path preserves *all* ConvNeXt spatial tokens when no camera ID is used.
        token_layout_cfg = getattr(self.cfg.model, "token_layout", None)
        token_layout_mode = str(getattr(token_layout_cfg, "mode", "legacy")).lower()
        if token_layout_mode not in ("legacy", "neutral_placeholder"):
            raise ValueError(
                "model.token_layout.mode must be 'legacy' or 'neutral_placeholder'"
            )

        if self.camera_token is not None and camids is not None:
            tokens = self.camera_token(tokens, camids)
        elif token_layout_mode == "neutral_placeholder":
            # Use a parameter-free placeholder, *not* a learned camera embedding.
            # Existing downstream [:, 1:] slices then retain N true spatial
            # tokens instead of incorrectly consuming the first ConvNeXt cell.
            neutral = torch.zeros_like(tokens[:, :1, :])
            tokens = torch.cat((neutral, tokens), dim=1)

        # The first token is reserved by the downstream TOR-ReID modules.
        patch_tokens = tokens[:, 1:]

        if pixel_occ_mask is not None:
            token_visible_target = pixel_mask_to_token_visible(
                pixel_occ_mask,
                num_tokens=patch_tokens.shape[1],
                image_h=getattr(self.cfg.dataset, "img_height", 256),
                image_w=getattr(self.cfg.dataset, "img_width", 128),
            )

        parser_aux = {}

        # ------------------------------------------------
        # reliability prediction
        # ------------------------------------------------
        if self.reliability_head is not None:
            reliability, token_logits, token_probs = self.reliability_head(patch_tokens)
        else:
            reliability = torch.ones_like(patch_tokens[..., 0])
            token_logits = None
            token_probs = None

        # ------------------------------------------------
        # occlusion reasoning
        # ------------------------------------------------
        if self.reasoning is not None:
            tokens = self.reasoning(tokens, reliability, None)
            patch_tokens = tokens[:, 1:]

        # ------------------------------------------------
        # reliability-guided token feature completion
        # ------------------------------------------------
        completion_aux = {}

        # Save tokens before completion.
        # These represent the normal holistic/occluded stream.
        tokens_before_completion = tokens
        patch_tokens_before_completion = tokens_before_completion[:, 1:]

        completed_patch_tokens = patch_tokens_before_completion
        tokens_after_completion = tokens_before_completion

        feature_completion_cfg = getattr(self.cfg.model, "feature_completion", None)

        if feature_completion_cfg is not None:
            use_completed_as_main = bool(
                getattr(feature_completion_cfg, "use_completed_as_main", True)
            )
        else:
            use_completed_as_main = True

        feature_completion_runtime_enabled = True
        if feature_completion_cfg is not None:
            feature_completion_runtime_enabled = bool(
                getattr(feature_completion_cfg, "runtime_enabled", True)
            )

        if self.feature_completion is not None and feature_completion_runtime_enabled:
            if self.training:
                apply_completion = (
                        token_visible_target is not None
                        or bool(getattr(feature_completion_cfg, "apply_to_clean", False))
                )
            else:
                apply_completion = bool(
                    getattr(feature_completion_cfg, "apply_in_eval", True)
                )

            if apply_completion:
                tokens_after_completion, completed_patch_tokens, completion_aux = self.feature_completion(
                    tokens=tokens_before_completion,
                    reliability=reliability,
                    token_visible_target=token_visible_target,
                    force_apply=True,
                )

            else:
                completion_aux = {
                    "completion_visible": None,
                    "completion_applied": False,
                    "completed_patch_tokens": completed_patch_tokens,
                }

        else:
            completion_aux = {
                "completion_visible": None,
                "completion_applied": False,
                "completed_patch_tokens": completed_patch_tokens,
            }

        # Old dual_completion:
        #   use_completed_as_main = true
        #
        # New tri-feature completion:
        #   use_completed_as_main = false
        #
        # This keeps the normal stream and completed stream separate.
        if use_completed_as_main:
            tokens = tokens_after_completion
        else:
            tokens = tokens_before_completion

        patch_tokens = tokens[:, 1:]

        # ------------------------------------------------
        # reliability-guided visible descriptor
        # Parameter-free descriptor used for old/eval-only visible matching.
        # ------------------------------------------------
        visible_features = None
        visible_scores = None

        if self.visible_matching_enabled:
            visible_features, visible_scores = self.visible_pool(
                patch_tokens,
                reliability,
            )

        # ------------------------------------------------
        # trainable visible identity branch
        # Produces visible_logits / visible_features_raw / visible_features.
        # If enabled, it will override the parameter-free visible_features.
        # ------------------------------------------------
        visible_identity_aux = {}

        if self.visible_identity_head is not None:
            visible_identity_aux = self.visible_identity_head(
                patch_tokens=patch_tokens,
                reliability=reliability,
            )

        # ------------------------------------------------
        # semantic alignment / optional internal parser
        # ------------------------------------------------
        parser_mode = "replace"

        if hasattr(self.cfg.model, "internal_parser"):
            parser_mode = getattr(self.cfg.model.internal_parser, "mode", "replace")

        if self.internal_parser is not None and parser_mode == "replace":
            part_feat, part_probs, parser_aux = self.internal_parser(tokens, reliability)

        else:
            if self.semantic_align is not None:
                part_feat, part_probs = self.semantic_align(tokens)
            else:
                part_feat = None
                part_probs = None

            if self.internal_parser is not None and parser_mode == "auxiliary":
                aux_part_feat, aux_part_probs, aux_parser_aux = self.internal_parser(
                    tokens,
                    reliability
                )

                parser_aux.update(aux_parser_aux)
                parser_aux["aux_part_feat"] = aux_part_feat
                parser_aux["aux_part_probs"] = aux_part_probs

        # ------------------------------------------------
        # reliable token pooling
        # ------------------------------------------------
        if self.pool is not None:
            global_feat, pooled_part_feat = self.pool(
                tokens,
                reliability,
                part_probs
            )

            if pooled_part_feat is not None:
                part_feat = pooled_part_feat
        else:
            global_feat = patch_tokens.mean(dim=1)
        # ------------------------------------------------
        # visible-part auxiliary representation
        # ------------------------------------------------
        visible_part_aux = {}

        if (
                self.visible_part_aux_head is not None
                and part_feat is not None
                and part_probs is not None
                and reliability is not None
        ):
            visible_part_aux = self.visible_part_aux_head(
                part_feat=part_feat,
                part_probs=part_probs,
                reliability=reliability,
            )

        # ------------------------------------------------
        # visible-part descriptor enhancement
        # ------------------------------------------------
        visible_part_desc_aux = {}

        if (
                self.visible_part_descriptor is not None
                and part_feat is not None
                and part_probs is not None
                and reliability is not None
        ):
            global_feat, visible_part_desc_aux = self.visible_part_descriptor(
                global_feat=global_feat,
                part_feat=part_feat,
                part_probs=part_probs,
                reliability=reliability,
            )
        # ------------------------------------------------
        # fusion
        # ------------------------------------------------
        if self.fusion is not None and part_feat is not None:
            feat = self.fusion(global_feat, part_feat)
        else:
            feat = global_feat

        # ------------------------------------------------
        # BNNeck
        # ------------------------------------------------
        feat_bn, logits = self.bnneck(feat)
        arcface_cosine = None
        arcface_subcosine = None

        if self.arcface_head is not None:
            feature_source = str(
                getattr(self.cfg.model.subcenter_arcface, "feature_source", "raw")
            ).lower()

            if feature_source == "bn":
                arc_feat = feat_bn
            else:
                arc_feat = feat

            arcface_cosine, arcface_subcosine = self.arcface_head(arc_feat)

        # ------------------------------------------------
        # completed retrieval feature branch
        # ------------------------------------------------
        completed_feature_aux = {}
        completed_feature_cfg = getattr(self.cfg.model, "completed_feature", None)
        completed_feature_runtime_enabled = True

        if completed_feature_cfg is not None:
            completed_feature_runtime_enabled = bool(
                getattr(completed_feature_cfg, "runtime_enabled", True)
            )

        if (
                self.completed_feature_head is not None
                and completed_feature_runtime_enabled
                and completed_patch_tokens is not None
        ):
            completed_feature_aux = self.completed_feature_head(
                completed_patch_tokens=completed_patch_tokens,
                reliability=reliability,
            )

        # ------------------------------------------------
        # optional inference fusion: main BN feature + completed BN feature
        # ------------------------------------------------
        if (
                not self.training
                and self.completed_feature_head is not None
                and completed_feature_runtime_enabled
                and hasattr(self.cfg.model, "completed_feature")
                and bool(getattr(self.cfg.model.completed_feature, "fuse_in_eval", False))
        ):
            completed_eval_feat = completed_feature_aux.get("completed_feat", None)

            if completed_eval_feat is not None:
                beta = float(
                    getattr(self.cfg.model.completed_feature, "eval_fusion_beta", 0.5)
                )

                feat_bn = F.normalize(
                    F.normalize(feat_bn, p=2, dim=1)
                    + beta * F.normalize(completed_eval_feat, p=2, dim=1),
                    p=2,
                    dim=1,
                )

        outputs = {
            "features": feat_bn,
            "features_raw": feat,
            "patch_tokens": patch_tokens,
            "completed_patch_tokens": completed_patch_tokens,
            "logits": logits,
            "arcface_cosine": arcface_cosine,
            "arcface_subcosine": arcface_subcosine,
            "reliability": reliability,
            "token_logits": token_logits,
            "token_probs": token_probs,
            "part_feat": part_feat,
            "global_feat": global_feat,
            "part_probs": part_probs,
            "token_visible_target": token_visible_target,

            # visible matching outputs
            "visible_features": visible_features,
            "visible_scores": visible_scores,
            "token_hw": getattr(self.backbone, "last_token_hw", None),
        }

        outputs.update(completion_aux)
        outputs.update(completed_feature_aux)
        outputs.update(visible_part_aux)

        # Trainable visible identity branch.
        # This may override visible_features from ReliabilityVisiblePool
        # when model.visible_identity.enabled = true.
        outputs.update(visible_identity_aux)

        if "visible_part_desc_aux" in locals():
            outputs.update(visible_part_desc_aux)

        outputs.update(parser_aux)

        return outputs

    def set_epoch(self, epoch, max_epochs=None):
        if hasattr(self, "self_occlusion") and self.self_occlusion is not None:
            if hasattr(self.self_occlusion, "set_epoch"):
                self.self_occlusion.set_epoch(epoch, max_epochs)
    def forward(self, images, camids=None):
        self_occ_enabled = (
                hasattr(self.cfg.model, "self_occlusion")
                and getattr(self.cfg.model.self_occlusion, "enabled", False)
        )

        dual_branch = (
                self_occ_enabled
                and getattr(self.cfg.model.self_occlusion, "dual_branch", False)
        )

        # ------------------------------------------------
        # Dual-branch training:
        # clean branch for main ReID learning,
        # occluded branch for reliability and consistency.
        # ------------------------------------------------
        if self.training and dual_branch:
            clean_outputs = self._forward_single(
                images,
                camids=camids,
                pixel_occ_mask=None,
            )

            if self.self_occlusion is None:
                raise RuntimeError(
                    "self_occlusion is enabled, but self.self_occlusion was not initialized."
                )

            occ_images, pixel_occ_mask = self.self_occlusion(images)

            occ_outputs = self._forward_single(
                occ_images,
                camids=camids,
                pixel_occ_mask=pixel_occ_mask,
            )

            clean_outputs["occ_features"] = occ_outputs["features"]
            clean_outputs["occ_features_raw"] = occ_outputs["features_raw"]
            clean_outputs["occ_logits"] = occ_outputs["logits"]
            clean_outputs["occ_reliability"] = occ_outputs["reliability"]
            clean_outputs["occ_token_logits"] = occ_outputs["token_logits"]
            clean_outputs["occ_token_probs"] = occ_outputs["token_probs"]
            clean_outputs["occ_token_visible_target"] = occ_outputs["token_visible_target"]
            clean_outputs["occ_patch_tokens"] = occ_outputs["patch_tokens"]
            clean_outputs["occ_completed_patch_tokens"] = occ_outputs["completed_patch_tokens"]

            if "visible_features_raw" in occ_outputs:
                clean_outputs["occ_visible_features_raw"] = occ_outputs["visible_features_raw"]

            if "visible_features" in occ_outputs:
                clean_outputs["occ_visible_features"] = occ_outputs["visible_features"]

            if "visible_logits" in occ_outputs:
                clean_outputs["occ_visible_logits"] = occ_outputs["visible_logits"]

            if "visible_scores" in occ_outputs:
                clean_outputs["occ_visible_scores"] = occ_outputs["visible_scores"]
            if "completed_feat_raw" in occ_outputs:
                clean_outputs["occ_completed_feat_raw"] = occ_outputs["completed_feat_raw"]

            if "completed_feat" in occ_outputs:
                clean_outputs["occ_completed_feat"] = occ_outputs["completed_feat"]

            if "completed_logits" in occ_outputs:
                clean_outputs["occ_completed_logits"] = occ_outputs["completed_logits"]
            clean_outputs["occ_global_feat"] = occ_outputs["global_feat"]
            clean_outputs["occ_part_feat"] = occ_outputs["part_feat"]
            clean_outputs["occ_part_probs"] = occ_outputs["part_probs"]
            if "visible_part_feat_raw" in occ_outputs:
                clean_outputs["occ_visible_part_feat_raw"] = occ_outputs["visible_part_feat_raw"]

            if "visible_part_feat" in occ_outputs:
                clean_outputs["occ_visible_part_feat"] = occ_outputs["visible_part_feat"]

            if "visible_part_logits" in occ_outputs:
                clean_outputs["occ_visible_part_logits"] = occ_outputs["visible_part_logits"]

            if "part_reliability" in occ_outputs:
                clean_outputs["occ_part_reliability"] = occ_outputs["part_reliability"]

            if "enhanced_global_feat" in occ_outputs:
                clean_outputs["occ_enhanced_global_feat"] = occ_outputs["enhanced_global_feat"]
            return clean_outputs

        # ------------------------------------------------
        # Old single-branch self-occlusion behavior.
        # This keeps earlier experiments compatible.
        # ------------------------------------------------
        if self.training and self_occ_enabled:
            images, pixel_occ_mask = self.self_occlusion(images)

            return self._forward_single(
                images,
                camids=camids,
                pixel_occ_mask=pixel_occ_mask,
            )

        # ------------------------------------------------
        # Normal train/eval behavior.
        # ------------------------------------------------
        outputs = self._forward_single(
            images,
            camids=camids,
            pixel_occ_mask=None,
        )

        if self.training:
            return outputs

        if getattr(self.cfg.evaluation, "return_dict", False):
            return outputs

        neck_feat = str(self.cfg.model.neck_feat).lower()
        return outputs["features"] if neck_feat == "after" else outputs["features_raw"]