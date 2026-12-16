# ---------------------------------------------------------------
# Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# ---------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """
    Linear Embedding.

    Input:
        x: [B, C, H, W]

    Output:
        x: [B, HW, embed_dim]
    """
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)
        self.proj_2 = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # [B, C, H, W] -> [B, HW, C]
        x = self.proj(x)
        x = F.relu(x)
        x = self.proj_2(x)
        return x


class Conv_Linear(nn.Module):
    """
    Conv Linear Embedding.

    Input:
        x: [B, C, H, W]

    Output:
        x: [B, embed_dim, H, W]
    """
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(input_dim, embed_dim, kernel_size=1)
        self.proj_2 = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)

    def forward(self, x):
        x = self.proj(x)
        x = F.relu(x)
        x = self.proj_2(x)
        return x


class SegFormerHead(nn.Module):
    """
    Original ExCEL Adapter / SegFormer-like fusion head.

    This is kept for baseline and ablation.

    Input:
        x_all: [12, B, C, H, W]

    Output:
        x: [B, embedding_dim, H, W]
    """
    def __init__(self, in_channels=128, embedding_dim=256, num_classes=20, index=11, **kwargs):
        super(SegFormerHead, self).__init__()

        self.in_channels = in_channels
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.indexes = index

        self.linears_modulelist = nn.ModuleList([
            MLP(input_dim=self.in_channels, embed_dim=self.embedding_dim)
            for _ in range(self.indexes)
        ])

        self.linear_fuse = nn.Conv2d(
            self.embedding_dim * self.indexes,
            self.embedding_dim,
            kernel_size=1
        )

        self.dropout = nn.Dropout2d(0.1)

    def forward(self, x_all):
        """
        x_all: [L, B, C, H, W]
        """
        x_list = []

        for ind in range(x_all.shape[0]):
            x = x_all[ind, :, :, :, :]  # [B, C, H, W]
            n, _, h, w = x.shape

            _x = self.linears_modulelist[ind](x.float())       # [B, HW, D]
            _x = _x.permute(0, 2, 1).reshape(n, -1, h, w)      # [B, D, H, W]

            x_list.append(_x)

        x_list = torch.cat(x_list, dim=1)  # [B, L*D, H, W]
        x = self.linear_fuse(x_list)       # [B, D, H, W]
        x = self.dropout(x)

        return x


class HLAAdapter(nn.Module):
    """
    HLA-Adapter: Hierarchical Layer-Adaptive Adapter.

    It replaces the original concat-conv Adapter.

    Motivation:
        Original Adapter:
            F1-F12 -> per-layer MLP -> concat -> 1x1 conv -> Fd

        HLA-Adapter:
            F1-F4   -> shallow feature Zs
            F5-F8   -> middle feature Zm
            F9-F12  -> deep feature Zd

            Then learn patch-wise gates:
                Gs, Gm, Gd = softmax(gate([Zs, Zm, Zd]))

            Final:
                Fd = Gs * Zs + Gm * Zm + Gd * Zd

    Input:
        x_all: [12, B, C, H, W]

    Output:
        x: [B, embedding_dim, H, W]
    """
    def __init__(
        self,
        in_channels=512,
        embedding_dim=256,
        num_classes=20,
        index=12,
        dropout_ratio=0.1,
        use_deep_residual=True,
        init_alpha=0.1,
        **kwargs
    ):
        super(HLAAdapter, self).__init__()

        assert index == 12, "HLAAdapter currently assumes 12 CLIP visual layers."

        self.in_channels = in_channels
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.indexes = index
        self.use_deep_residual = use_deep_residual

        # Same per-layer projection as the original SegFormerHead.
        # Each CLIP layer:
        #   [B, 512, H, W] -> [B, 256, H, W]
        self.linears_modulelist = nn.ModuleList([
            MLP(input_dim=self.in_channels, embed_dim=self.embedding_dim)
            for _ in range(self.indexes)
        ])

        # Shallow group: F1-F4
        self.shallow_fuse = nn.Sequential(
            nn.Conv2d(self.embedding_dim * 4, self.embedding_dim, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.embedding_dim, self.embedding_dim, kernel_size=1, bias=True)
        )

        # Middle group: F5-F8
        self.middle_fuse = nn.Sequential(
            nn.Conv2d(self.embedding_dim * 4, self.embedding_dim, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.embedding_dim, self.embedding_dim, kernel_size=1, bias=True)
        )

        # Deep group: F9-F12
        self.deep_fuse = nn.Sequential(
            nn.Conv2d(self.embedding_dim * 4, self.embedding_dim, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.embedding_dim, self.embedding_dim, kernel_size=1, bias=True)
        )

        # Patch-wise hierarchical gate.
        # Output:
        #   gate: [B, 3, H, W]
        #   gate[:, 0] -> shallow gate
        #   gate[:, 1] -> middle gate
        #   gate[:, 2] -> deep gate
        self.gate = nn.Sequential(
            nn.Conv2d(self.embedding_dim * 3, self.embedding_dim, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.embedding_dim, 3, kernel_size=1, bias=True)
        )

        # Final feature refinement.
        self.out_proj = nn.Sequential(
            nn.Conv2d(self.embedding_dim, self.embedding_dim, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.embedding_dim, self.embedding_dim, kernel_size=1, bias=True)
        )

        self.dropout = nn.Dropout2d(dropout_ratio)

        # Deep semantic residual.
        # This helps preserve high-level CLIP semantics and stabilize early training.
        if self.use_deep_residual:
            self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        else:
            self.register_parameter("alpha", None)

        # Store latest gate for visualization.
        self.last_gate = None

    def _project_layers(self, x_all):
        raise NotImplementedError

    def forward(self, x_all):
        raise NotImplementedError


class Cascade_fusion(nn.Module):
    """
    Kept for compatibility with the original code.

    Input:
        x_all: [L, B, C, H, W]

    Output:
        x: [B, embedding_dim, H, W]
    """
    def __init__(self, in_channels=128, embedding_dim=256, num_classes=20, index=11, **kwargs):
        super(Cascade_fusion, self).__init__()

        self.in_channels = in_channels
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.indexes = index

        self.linears_modulelist = nn.ModuleList([
            MLP(input_dim=self.in_channels, embed_dim=self.embedding_dim)
            for _ in range(self.indexes)
        ])

        self.linear_fuse = nn.Conv2d(
            self.embedding_dim * self.indexes,
            self.embedding_dim,
            kernel_size=1
        )

        self.dropout = nn.Dropout2d(0.1)

    def forward(self, x_all):
        x_list = []

        for ind in range(x_all.shape[0]):
            x = x_all[ind, :, :, :, :]
            n, _, h, w = x.shape

            _x = self.linears_modulelist[ind](x.float())
            _x = _x.permute(0, 2, 1).reshape(n, -1, h, w)

            x_list.append(_x)

        x_list = torch.cat(x_list, dim=1)
        x = self.linear_fuse(x_list)
        x = self.dropout(x)

        return x
