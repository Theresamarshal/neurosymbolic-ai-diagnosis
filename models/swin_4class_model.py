"""
Swin Transformer 4-Class Brain Disease Classification Model
Extracted from your training script
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition_3d(x, window_size):
    """
    Partition input into non-overlapping windows

    Args:
        x: (B, D, H, W, C)
        window_size: (window_d, window_h, window_w)
    Returns:
        windows: (B*num_windows, window_d, window_h, window_w, C)
    """
    B, D, H, W, C = x.shape
    wd, wh, ww = window_size

    x = x.view(B, D // wd, wd, H // wh, wh, W // ww, ww, C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
    windows = windows.view(-1, wd, wh, ww, C)

    return windows


def window_reverse_3d(windows, window_size, D, H, W):
    """
    Reverse window partition

    Args:
        windows: (B*num_windows, window_d, window_h, window_w, C)
        window_size: (window_d, window_h, window_w)
        D, H, W: Original spatial dimensions
    Returns:
        x: (B, D, H, W, C)
    """
    wd, wh, ww = window_size
    B = int(windows.shape[0] / (D * H * W / wd / wh / ww))

    x = windows.view(B, D // wd, H // wh, W // ww, wd, wh, ww, -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
    x = x.view(B, D, H, W, -1)

    return x


class WindowAttention3D(nn.Module):
    """
    Window-based multi-head self-attention for 3D volumes
    """
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, dropout=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1), num_heads)
        )

        # Get pair-wise relative position index
        coords_d = torch.arange(self.window_size[0])
        coords_h = torch.arange(self.window_size[1])
        coords_w = torch.arange(self.window_size[2])
        coords = torch.stack(torch.meshgrid([coords_d, coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1
        relative_coords[:, :, 0] *= (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
        relative_coords[:, :, 1] *= (2 * self.window_size[2] - 1)

        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: (B*num_windows, N, C) where N = window_d * window_h * window_w
            mask: (num_windows, N, N) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1] * self.window_size[2],
            self.window_size[0] * self.window_size[1] * self.window_size[2], -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class SwinTransformerBlock3D(nn.Module):
    """
    Swin Transformer Block for 3D volumes
    """
    def __init__(self, dim, num_heads, window_size=(3, 3, 3), shift_size=(0, 0, 0),
                 mlp_ratio=4., qkv_bias=True, dropout=0., attn_dropout=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention3D(
            dim, window_size=window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, dropout=attn_dropout
        )

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        """
        Args:
            x: (B, D, H, W, C)
        """
        B, D, H, W, C = x.shape

        shortcut = x
        x = self.norm1(x)

        # Cyclic shift
        if any(s > 0 for s in self.shift_size):
            shifted_x = torch.roll(x, shifts=(-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]),
                                  dims=(1, 2, 3))
        else:
            shifted_x = x

        # Partition windows
        x_windows = window_partition_3d(shifted_x, self.window_size)  # (B*nW, wd, wh, ww, C)
        x_windows = x_windows.view(-1, self.window_size[0] * self.window_size[1] * self.window_size[2], C)

        # Window attention
        attn_windows = self.attn(x_windows)

        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size[0], self.window_size[1], self.window_size[2], C)
        shifted_x = window_reverse_3d(attn_windows, self.window_size, D, H, W)

        # Reverse cyclic shift
        if any(s > 0 for s in self.shift_size):
            x = torch.roll(shifted_x, shifts=(self.shift_size[0], self.shift_size[1], self.shift_size[2]),
                          dims=(1, 2, 3))
        else:
            x = shifted_x

        # FFN
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))

        return x


class PatchMerging3D(nn.Module):
    """
    Patch Merging Layer for downsampling
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(8 * dim)

    def forward(self, x):
        """
        Args:
            x: (B, D, H, W, C)
        """
        B, D, H, W, C = x.shape

        # Pad if needed
        pad_d = (2 - D % 2) % 2
        pad_h = (2 - H % 2) % 2
        pad_w = (2 - W % 2) % 2

        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            x = F.pad(x.permute(0, 4, 1, 2, 3), (0, pad_w, 0, pad_h, 0, pad_d))
            x = x.permute(0, 2, 3, 4, 1)
            D, H, W = D + pad_d, H + pad_h, W + pad_w

        # Merge 2x2x2 patches
        x0 = x[:, 0::2, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, 0::2, :]
        x3 = x[:, 1::2, 1::2, 0::2, :]
        x4 = x[:, 0::2, 0::2, 1::2, :]
        x5 = x[:, 1::2, 0::2, 1::2, :]
        x6 = x[:, 0::2, 1::2, 1::2, :]
        x7 = x[:, 1::2, 1::2, 1::2, :]

        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], -1)  # (B, D/2, H/2, W/2, 8*C)
        x = self.norm(x)
        x = self.reduction(x)  # (B, D/2, H/2, W/2, 2*C)

        return x


class SwinEncoder3D(nn.Module):
    """
    3D Swin Transformer Encoder for medical image feature extraction
    """
    def __init__(self, out_dim=512, embed_dim=48, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=(3, 3, 3), dropout=0.1):
        super().__init__()

        self.num_layers = len(depths)
        self.embed_dim = embed_dim

        # Patch embedding: 192x192x96 → 48x48x24
        self.patch_embed = nn.Sequential(
            nn.Conv3d(1, embed_dim, kernel_size=4, stride=4),
            nn.LayerNorm([embed_dim, 48, 48, 24])
        )

        # Build stages
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer_dim = int(embed_dim * 2 ** i_layer)

            # Swin blocks
            blocks = nn.ModuleList([
                SwinTransformerBlock3D(
                    dim=layer_dim,
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    shift_size=(0, 0, 0) if (i % 2 == 0) else tuple(w // 2 for w in window_size),
                    mlp_ratio=4.,
                    qkv_bias=True,
                    dropout=dropout,
                    attn_dropout=dropout
                )
                for i in range(depths[i_layer])
            ])

            # Patch merging (except last layer)
            if i_layer < self.num_layers - 1:
                downsample = PatchMerging3D(dim=layer_dim)
            else:
                downsample = None

            self.layers.append(nn.ModuleDict({
                'blocks': blocks,
                'downsample': downsample
            }))

        # Final layers
        self.norm = nn.LayerNorm(int(embed_dim * 2 ** (self.num_layers - 1)))
        self.avgpool = nn.AdaptiveAvgPool3d(1)

        # Project to output dimension
        final_dim = int(embed_dim * 2 ** (self.num_layers - 1))
        self.fc = nn.Sequential(
            nn.Linear(final_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        """
        Args:
            x: [B, 1, D, H, W] input volume
        Returns:
            features: [B, out_dim] feature vector
        """
        # Patch embedding
        x = self.patch_embed(x)  # [B, C, D, H, W]
        x = x.permute(0, 2, 3, 4, 1)  # [B, D, H, W, C]

        # Swin stages
        for layer in self.layers:
            for block in layer['blocks']:
                x = block(x)

            if layer['downsample'] is not None:
                x = layer['downsample'](x)

        # Global pooling
        x = self.norm(x)
        x = x.permute(0, 4, 1, 2, 3)  # [B, C, D, H, W]
        x = self.avgpool(x)  # [B, C, 1, 1, 1]
        x = x.flatten(1)  # [B, C]

        # Project
        x = self.fc(x)  # [B, out_dim]

        return x


class FusionTransformer(nn.Module):
    """
    Transformer-based fusion of multimodal features
    """
    def __init__(self, feat_dim=512, num_heads=8, num_layers=2, dropout=0.3):
        super().__init__()
        self.feat_dim = feat_dim

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim,
            nhead=num_heads,
            dim_feedforward=feat_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(feat_dim)

    def forward(self, t1=None, flair=None, dwi=None):
        batch_size = None
        device = None
        for feat in [t1, flair, dwi]:
            if feat is not None:
                batch_size = feat.shape[0]
                device = feat.device
                break

        if batch_size is None:
            raise ValueError("At least one modality must be provided")

        features = []
        mask = []

        for feat in [t1, flair, dwi]:
            if feat is None:
                features.append(torch.zeros(batch_size, self.feat_dim, device=device))
                mask.append(True)
            else:
                features.append(feat)
                mask.append(False)

        features = torch.stack(features, dim=1)
        attention_mask = torch.tensor(mask, device=device).unsqueeze(0).expand(batch_size, -1)

        transformed = self.transformer(features, src_key_padding_mask=attention_mask)

        weight_mask = (~attention_mask).float().unsqueeze(-1)
        fused = (transformed * weight_mask).sum(dim=1) / weight_mask.sum(dim=1).clamp(min=1)
        fused = self.norm(fused)

        return fused


class SwinBased4ClassBrainClassifier(nn.Module):
    """
    Complete 4-class brain disease classifier with Swin Transformer encoders
    """
    def __init__(self, feat_dim=512, dropout=0.3, embed_dim=48):
        super().__init__()

        # Three modality-specific Swin encoders
        self.t1_encoder = SwinEncoder3D(out_dim=feat_dim, embed_dim=embed_dim, dropout=dropout)
        self.flair_encoder = SwinEncoder3D(out_dim=feat_dim, embed_dim=embed_dim, dropout=dropout)
        self.dwi_encoder = SwinEncoder3D(out_dim=feat_dim, embed_dim=embed_dim, dropout=dropout)

        # Fusion transformer
        self.fusion = FusionTransformer(feat_dim=feat_dim, dropout=dropout)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 4)
        )

    def forward(self, t1=None, flair=None, dwi=None, return_features=False):
        # Feature extraction
        t1_feat = self.t1_encoder(t1) if t1 is not None else None
        flair_feat = self.flair_encoder(flair) if flair is not None else None
        dwi_feat = self.dwi_encoder(dwi) if dwi is not None else None

        # Fusion
        fused_feat = self.fusion(t1_feat, flair_feat, dwi_feat)

        # Classification
        logits = self.classifier(fused_feat)

        if return_features:
            features = {
                't1_features': t1_feat,
                'flair_features': flair_feat,
                'dwi_features': dwi_feat,
                'fused_features': fused_feat
            }
            return logits, features

        return logits
