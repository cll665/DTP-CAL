import torch
import torch.nn as nn
import torch.nn.functional as F

from .segformer_head import SegFormerHead, HLAAdapter
from .decoder.TransDecoder import DecoderTransformer

import clip
from datasets.clip_text import (
    new_class_names,
    BACKGROUND_CATEGORY,
    new_class_names_coco,
    BACKGROUND_CATEGORY_COCO
)
from .load_attr import (
    load_attr_bank,
    attr_aggregate_from_bank,
    AdaptiveAttributeRouter
)


class ExCEL_model(nn.Module):
    def __init__(
        self,
        clip_model=None,
        embedding_dim=256,
        in_channels=512,
        dataset_name='pascal_voc',
        num_classes=21,
        num_atrr_clusters=112,
        json_file='./gpt4.0_cluster_a_photo_of4.json',
        img_size=320,
        mode='train',
        device='cuda',
        use_tpe=True,
        use_lac=True,
        use_aar=False,
        aar_topk=12,
        aar_tau=1.0,
        aar_lambda=1.0
    ):
        super().__init__()

        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.use_tpe = bool(use_tpe)
        self.use_lac = bool(use_lac)
        self.use_aar = bool(self.use_tpe and use_aar)

        self.encoder, _ = clip.load(clip_model, device=device)
        self.encoder.visual.reload_self_attn(
            layers=6,
            feat_size=img_size // 16,
            mode=mode
        )
        self.encoder.eval()

        self.in_channels = in_channels

        # ------------------------------------------------------------------
        # Original Adapter:
        #
        # self.decoder_fts_fuse = SegFormerHead(
        #     in_channels=self.in_channels,
        #     embedding_dim=self.embedding_dim,
        #     num_classes=self.num_classes,
        #     index=12
        # )
        #
        # New Adapter:
        # HLA-Adapter: Hierarchical Layer-Adaptive Adapter.
        #
        # Input:
        #     all_img_tokens: [12, B, 512, H/16, W/16]
        #
        # Output:
        #     fts / Fd: [B, 256, H/16, W/16]
        # ------------------------------------------------------------------
        if self.use_lac:
            self.decoder_fts_fuse = HLAAdapter(
                in_channels=self.in_channels,
                embedding_dim=self.embedding_dim,
                num_classes=self.num_classes,
                index=12,
                dropout_ratio=0.1,
                use_deep_residual=True,
                init_alpha=0.1
            )
        else:
            # LAC-off baseline: preserve the decoder and affinity-loss paths,
            # but replace hierarchical adaptive fusion with original fixed fusion.
            self.decoder_fts_fuse = SegFormerHead(
                in_channels=self.in_channels,
                embedding_dim=self.embedding_dim,
                num_classes=self.num_classes,
                index=12
            )

        self.decoder = DecoderTransformer(
            width=self.embedding_dim,
            layers=3,
            heads=8,
            output_dim=self.num_classes
        )

        text_prompts = (
            new_class_names + BACKGROUND_CATEGORY
            if num_classes <= 21
            else new_class_names_coco + BACKGROUND_CATEGORY_COCO
        )

        # Raw class text.
        integral_text_features = clip.encode_text_with_prompt_ensemble(
            self.encoder,
            text_prompts,
            device,
            prompt_templates=['a clean origami {}.']
        )  # [C_all, D]

        # Register buffers.
        self.register_buffer(
            "integral_text_features",
            integral_text_features
        )  # [C_all, D]

        if self.use_tpe:
            # Full TPE: static attribute prior plus optional dynamic AAR.
            attr_features, attr_flag = load_attr_bank(
                dataset_name=dataset_name,
                num_atrr_clusters=num_atrr_clusters,
                json_file=json_file,
                device=integral_text_features.device
            )  # attr_features: [D, A], attr_flag: [C_fg, A]

            text_attr = attr_aggregate_from_bank(
                text_features=integral_text_features,
                attr_features=attr_features,
                num_classes=num_classes - 1,
                topK=0.9
            )  # [D, C_all]

            self.register_buffer("attr_features", attr_features)  # [D, A]
            self.register_buffer("attr_flag", attr_flag)          # [C_fg, A]

            self.router = AdaptiveAttributeRouter(
                text_dim=self.integral_text_features.shape[1],
                topk=aar_topk,
                tau=aar_tau,
                lambda_attr=aar_lambda
            )
        else:
            # TPE-off baseline: raw CLIP class text; no attribute bank or router.
            text_attr = F.normalize(integral_text_features, dim=1).permute(1, 0)
            self.router = None

        self.register_buffer("text_attr", text_attr)  # [D, C_all]

    def get_param_groups(self):
        param_groups = [[], [], [], []]

        for param in list(self.decoder.parameters()):
            param_groups[3].append(param)

        for param in list(self.decoder_fts_fuse.parameters()):
            param_groups[3].append(param)

        if self.use_aar:
            for param in list(self.router.parameters()):
                param_groups[3].append(param)

        return param_groups

    def _masked_proto_pool(self, patch_features, coarse_maps, cls_labels=None, eps=1e-6):
        raise NotImplementedError

    def _dynamic_attr_maps(self, image_features, cls_labels=None):
        raise NotImplementedError

    def forward(self, img, ex_feats=None, cls_labels=None):

        # ------------------------------------------------------------------
        # Inference branch with external features.
        # ------------------------------------------------------------------
        if ex_feats is not None:
            image_features_, attn_weights_, all_feats_ = clip.generate_clip_fts(
                img,
                self.encoder,
                return_weights=True,
                ex_feats=ex_feats
            )

            if self.use_aar:
                attr_maps_raw_ = self._dynamic_attr_maps(
                    image_features_,
                    cls_labels=cls_labels
                )
            else:
                attr_maps_raw_ = clip.clip_feature_surgery(
                    image_features_,
                    self.text_attr.permute(1, 0)
                )[:, 1:, :self.num_classes - 1]

            return attr_maps_raw_

        # ------------------------------------------------------------------
        # Normal training / validation branch.
        # ------------------------------------------------------------------
        b, c, h, w = img.shape

        self.encoder.eval()

        image_features, attn_weights, all_feats = clip.generate_clip_fts(
            img,
            self.encoder,
            return_weights=True
        )

        if self.use_aar:
            attr_maps_raw = self._dynamic_attr_maps(
                image_features,
                cls_labels=cls_labels
            )
        else:
            attr_maps_raw = clip.clip_feature_surgery(
                image_features,
                self.text_attr.permute(1, 0)
            )[:, 1:, :self.num_classes - 1]

        # ------------------------------------------------------------------
        # Prepare CLIP multi-layer patch features.
        #
        # all_feats original expected shape:
        #     [12, B, 1 + HW, C]
        #
        # Remove CLS token:
        #     [12, B, HW, C]
        #
        # Permute:
        #     [12, B, C, HW]
        #
        # Reshape:
        #     [12, B, C, H/16, W/16]
        # ------------------------------------------------------------------
        all_img_tokens = all_feats[:, :, 1:, ...]
        all_img_tokens = all_img_tokens.permute(0, 1, 3, 2)
        all_img_tokens = all_img_tokens.reshape(
            12,
            b,
            all_img_tokens.size(-2),
            h // 16,
            w // 16
        )

        # ------------------------------------------------------------------
        # HLA-Adapter:
        #     [12, B, 512, H/16, W/16] -> [B, 256, H/16, W/16]
        # ------------------------------------------------------------------
        fts = self.decoder_fts_fuse(all_img_tokens)

        # fts is the dynamic feature Fd.
        attn_fts = fts.clone()

        # Segmentation decoder.
        seg, seg_attn_weight_list = self.decoder(fts)

        # ------------------------------------------------------------------
        # Dynamic relation prediction.
        #
        # attn_fts:
        #     [B, C, Hf, Wf]
        #
        # attn_pred:
        #     [B, Hf*Wf, Hf*Wf]
        # ------------------------------------------------------------------
        f_b, f_c, f_h, f_w = attn_fts.shape

        attn_fts_flatten = attn_fts.reshape(f_b, f_c, f_h * f_w)
        attn_fts_flatten = F.normalize(attn_fts_flatten, dim=1)

        attn_pred = attn_fts_flatten.transpose(2, 1).bmm(attn_fts_flatten)

        attn_pred = (attn_pred - torch.mean(attn_pred) * 1.) * 3.0
        attn_pred = torch.sigmoid(attn_pred)

        return (
            seg,
            attn_fts.clone().detach(),
            attr_maps_raw,
            attn_weights,
            attn_pred
        )
