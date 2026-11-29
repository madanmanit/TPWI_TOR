import torch
import torch.nn as nn
import timm


class Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg

        raw_backbone_type = getattr(cfg.model, "backbone_type", "legacy")

        # Backward compatibility:
        # older configs may have backbone_type: none/null.
        if raw_backbone_type is None:
            raw_backbone_type = "legacy"

        self.backbone_type = str(raw_backbone_type).lower()

        if self.backbone_type in ["none", "null", ""]:
            self.backbone_type = "legacy"

        model_name = cfg.model.backbone
        pretrained = bool(getattr(cfg.model, "pretrained", True))

        self.last_token_hw = None

        # ------------------------------------------------------------
        # Legacy mode:
        # Keeps existing ConvNeXt behavior and also supports ViT-B/16.
        # For ViT, img_size must be passed so 256x128 inputs produce
        # 16x8 = 128 patch tokens + 1 CLS token.
        # ------------------------------------------------------------
        if self.backbone_type in ["legacy", "timm", "default"]:
            img_size = getattr(cfg.model, "img_size", None)

            create_kwargs = dict(
                pretrained=pretrained,
                num_classes=0,
                global_pool="",
            )

            if img_size is not None:
                if isinstance(img_size, (list, tuple)):
                    img_size = tuple(img_size)

                try:
                    self.model = timm.create_model(
                        model_name,
                        img_size=img_size,
                        **create_kwargs,
                    )
                except TypeError:
                    # Some timm models do not accept img_size.
                    # Fall back safely for ConvNeXt and other CNN-style models.
                    self.model = timm.create_model(
                        model_name,
                        **create_kwargs,
                    )
            else:
                self.model = timm.create_model(
                    model_name,
                    **create_kwargs,
                )

            self.input_dim = int(self.model.num_features)

            # Usually:
            #   ConvNeXt-Base -> 1024
            #   ViT-B/16      -> 768
            self.output_dim = int(getattr(cfg.model, "embed_dim", self.input_dim))
            self.embed_dim = self.output_dim

            if self.input_dim != self.output_dim:
                self.proj = nn.Linear(self.input_dim, self.output_dim)
            else:
                self.proj = nn.Identity()

            # Legacy ViT already has CLS token from timm.
            # ConvNeXt keeps old behavior unchanged.
            self.add_global_token = False
            self.features_only = False
            return

        # ------------------------------------------------------------
        # Swin mode:
        # Use hierarchical feature maps and select an intermediate stage.
        # ------------------------------------------------------------
        if self.backbone_type in ["swin", "timm_swin", "swin_timm"]:
            img_size = getattr(cfg.model, "img_size", [256, 128])

            if isinstance(img_size, (list, tuple)):
                img_size = tuple(img_size)

            self.features_only = bool(
                getattr(cfg.model, "swin_features_only", True)
            )

            self.add_global_token = bool(
                getattr(cfg.model, "add_global_token", True)
            )

            self.output_dim = int(getattr(cfg.model, "embed_dim", 768))

            if self.features_only:
                out_indices = getattr(cfg.model, "swin_out_indices", [0, 1, 2, 3])
                out_indices = tuple(int(x) for x in out_indices)

                try:
                    self.model = timm.create_model(
                        model_name,
                        pretrained=pretrained,
                        img_size=img_size,
                        features_only=True,
                        out_indices=out_indices,
                    )
                except TypeError:
                    self.model = timm.create_model(
                        model_name,
                        pretrained=pretrained,
                        features_only=True,
                        out_indices=out_indices,
                    )

                channels = self.model.feature_info.channels()

                self.swin_token_stage_index = int(
                    getattr(cfg.model, "swin_token_stage_index", 2)
                )

                if self.swin_token_stage_index < 0:
                    self.swin_token_stage_index = len(channels) + self.swin_token_stage_index

                if self.swin_token_stage_index >= len(channels):
                    raise ValueError(
                        f"swin_token_stage_index={self.swin_token_stage_index} "
                        f"but only {len(channels)} feature stages are available. "
                        f"channels={channels}"
                    )

                self.input_dim = int(channels[self.swin_token_stage_index])

            else:
                try:
                    self.model = timm.create_model(
                        model_name,
                        pretrained=pretrained,
                        img_size=img_size,
                        num_classes=0,
                        global_pool="",
                    )
                except TypeError:
                    self.model = timm.create_model(
                        model_name,
                        pretrained=pretrained,
                        num_classes=0,
                        global_pool="",
                    )

                self.input_dim = int(getattr(self.model, "num_features", self.output_dim))
                self.swin_token_stage_index = None

            self.embed_dim = self.output_dim

            if self.input_dim != self.output_dim:
                self.proj = nn.Linear(self.input_dim, self.output_dim)
            else:
                self.proj = nn.Identity()

            return

        raise ValueError(
            f"Unsupported backbone_type={self.backbone_type}. "
            f"Use 'legacy' or 'timm_swin'."
        )

    def _feature_map_to_tokens(self, feat):
        """
        Converts timm feature output to [B, N, C].

        Handles:
          NCHW: [B, C, H, W]
          NHWC: [B, H, W, C]
          token sequence: [B, N, C]
        """
        if feat.ndim == 3:
            self.last_token_hw = None
            return feat

        if feat.ndim != 4:
            raise ValueError(f"Unsupported backbone feature shape: {feat.shape}")

        # NHWC, common for Swin in timm.
        if feat.shape[-1] == self.input_dim:
            b, h, w, c = feat.shape
            self.last_token_hw = (h, w)
            return feat.reshape(b, h * w, c).contiguous()

        # NCHW.
        b, c, h, w = feat.shape

        if c != self.input_dim:
            # If feature map looks NHWC despite shape check failing, fail loudly.
            raise ValueError(
                f"Unexpected feature channels. shape={feat.shape}, "
                f"expected input_dim={self.input_dim}"
            )

        self.last_token_hw = (h, w)
        return feat.flatten(2).transpose(1, 2).contiguous()

    def forward(self, x):
        # ------------------------------------------------------------
        # Legacy behavior.
        # ConvNeXt:
        #   forward_features -> [B, C, H, W], converted to [B, N, C]
        #
        # ViT:
        #   forward_features -> [B, 1 + N, C]
        #   where token 0 is CLS and tokens[:, 1:] are patch tokens.
        # ------------------------------------------------------------
        if self.backbone_type in ["legacy", "timm", "default"]:
            feat = self.model.forward_features(x)

            if feat.ndim == 4:
                # ConvNeXt-style feature map: [B, C, H, W] -> [B, N, C]
                b, c, h, w = feat.shape
                self.last_token_hw = (h, w)
                feat = feat.flatten(2).transpose(1, 2).contiguous()

            elif feat.ndim == 3:
                # ViT-style token sequence: [B, 1 + N, C]
                # For ViT-B/16 at 256x128, this should be [B, 129, 768].
                num_tokens = feat.shape[1]

                if num_tokens > 1:
                    patch_tokens = num_tokens - 1
                    image_h = int(getattr(self.cfg.dataset, "img_height", 256))
                    image_w = int(getattr(self.cfg.dataset, "img_width", 128))
                    patch_size = int(getattr(self.cfg.model, "patch_size", 16))

                    grid_h = image_h // patch_size
                    grid_w = image_w // patch_size

                    if grid_h * grid_w == patch_tokens:
                        self.last_token_hw = (grid_h, grid_w)
                    else:
                        self.last_token_hw = None
                else:
                    self.last_token_hw = None

            else:
                raise ValueError(
                    f"Unsupported legacy backbone output shape: {feat.shape}"
                )

            feat = self.proj(feat)

            return feat

        # ------------------------------------------------------------
        # Swin hierarchical behavior.
        # ------------------------------------------------------------
        if self.features_only:
            feats = self.model(x)
            feat = feats[self.swin_token_stage_index]
        else:
            feat = self.model.forward_features(x)

        tokens = self._feature_map_to_tokens(feat)
        tokens = self.proj(tokens)

        if self.add_global_token:
            global_token = tokens.mean(dim=1, keepdim=True)
            tokens = torch.cat([global_token, tokens], dim=1)

        return tokens