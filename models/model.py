"""
Swin Transformer 4-Class Brain Disease Classifier — v3 FIXED
Key fixes over v2:
  1. Modality embeddings in FusionTransformer — model now knows T1 vs FLAIR vs DWI
  2. (class, modality) combo weighted sampler — Alz T1 sampled as often as MS T1
  3. Much stronger Alzheimer's class weight [1.0, 15.0, 1.0, 1.0]
  4. Inference pads to multiples of 4 only (not 96) — matches training exactly
  5. TTA inference for robustness
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.amp import autocast, GradScaler

import numpy as np
from pathlib import Path
from collections import defaultdict
import random
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score
)
import json
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================================
# PART 1: AUGMENTATION
# ============================================================================

class MRIAugmentation:
    def __call__(self, img):
        if random.random() > 0.5:
            img = torch.flip(img, dims=[-1])
        if random.random() > 0.5:
            img = torch.flip(img, dims=[-2])
        if random.random() > 0.5:
            img = torch.flip(img, dims=[-3])
        if random.random() > 0.5:
            noise = torch.randn_like(img) * 0.02
            img = torch.clamp(img + noise, 0, 1)
        if random.random() > 0.5:
            scale = random.uniform(0.9, 1.1)
            img = torch.clamp(img * scale, 0, 1)
        if random.random() > 0.5:
            gamma = random.uniform(0.8, 1.2)
            img = torch.clamp(img ** gamma, 0, 1)
        return img


# ============================================================================
# PART 2: DATASET
# ============================================================================

class Unified4ClassDataset(Dataset):
    """
    Subject-level split to prevent data leakage.

    Structure:
    project/
        healthy/
            t1/   flair/   dwi/
        preprocessed_alz/alz/alz/
            t1/
        preprocessed_ms/ms/ms/
            t1/   flair/
        preprocessed_stroke/
            dwi/   flair/
    """

    def __init__(self, data_root, split="train",
                 split_ratio=(0.7, 0.15, 0.15),
                 seed=42, transform=None):

        self.data_root = Path(data_root)
        self.split     = split
        self.transform = transform

        self.class_to_idx = {
            "healthy":    0,
            "alzheimers": 1,
            "ms":         2,
            "stroke":     3
        }

        self.class_paths = {
            "healthy":    self.data_root / "healthy",
            "alzheimers": self.data_root / "preprocessed_alz/alz/alz",
            "ms":         self.data_root / "preprocessed_ms/ms/ms",
            "stroke":     self.data_root / "preprocessed_stroke"
        }

        self.samples = []
        self._load_samples(split_ratio, seed)

        print(f"\n{'='*60}")
        print(f"Dataset [{split.upper()}]")
        print(f"{'='*60}")
        print(f"Total samples: {len(self.samples)}")
        self._print_distribution()

    def _load_samples(self, split_ratio, seed):
        random.seed(seed)
        np.random.seed(seed)

        all_samples = []

        for disease_name, disease_path in self.class_paths.items():
            if not disease_path.exists():
                print(f"Warning: {disease_path} not found")
                continue

            for modality_folder in disease_path.iterdir():
                if not modality_folder.is_dir():
                    continue
                modality = modality_folder.name.lower()
                if modality not in ["t1", "flair", "dwi"]:
                    continue

                for file_path in modality_folder.glob("*.npy"):
                    all_samples.append({
                        "path":       file_path,
                        "modality":   modality,
                        "class_idx":  self.class_to_idx[disease_name],
                        "class_name": disease_name,
                        "subject_id": file_path.stem
                    })

        # Debug: show counts before split
        class_counts_debug = defaultdict(int)
        for s in all_samples:
            class_counts_debug[s["class_name"]] += 1
        print("\nTotal samples found per class (before split):")
        for k, v in class_counts_debug.items():
            print(f"  {k}: {v}")

        # Show T1 breakdown — key diagnostic
        t1_per_class = defaultdict(int)
        for s in all_samples:
            if s["modality"] == "t1":
                t1_per_class[s["class_name"]] += 1
        print("\nT1 samples per class (important for Alz vs MS confusion):")
        for k, v in t1_per_class.items():
            print(f"  {k}: {v}")

        # Subject-level split
        class_subject_groups = defaultdict(lambda: defaultdict(list))
        for sample in all_samples:
            class_subject_groups[sample["class_name"]][sample["subject_id"]].append(sample)

        print("\nUnique subjects per class:")
        for cls, subj_dict in class_subject_groups.items():
            print(f"  {cls:12s}: {len(subj_dict)} subjects")

        split_idx = {"train": 0, "val": 1, "test": 2}[self.split]

        for class_name, subject_dict in class_subject_groups.items():
            subjects = list(subject_dict.keys())
            random.shuffle(subjects)
            n = len(subjects)

            train_end = int(n * split_ratio[0])
            val_end   = train_end + int(n * split_ratio[1])

            splits = [
                subjects[:train_end],
                subjects[train_end:val_end],
                subjects[val_end:]
            ]

            for subject_id in splits[split_idx]:
                self.samples.extend(class_subject_groups[class_name][subject_id])

        random.shuffle(self.samples)

    def _print_distribution(self):
        class_counts    = defaultdict(int)
        modality_counts = defaultdict(int)
        combo_counts    = defaultdict(int)

        for sample in self.samples:
            class_counts[sample["class_name"]] += 1
            modality_counts[sample["modality"]] += 1
            combo_counts[(sample["class_name"], sample["modality"])] += 1

        print("\nClass distribution:")
        for k in sorted(class_counts.keys()):
            print(f"  {k:12s}: {class_counts[k]}")

        print("\nModality distribution:")
        for k in sorted(modality_counts.keys()):
            print(f"  {k:8s}: {modality_counts[k]}")

        print("\n(class, modality) breakdown:")
        for (cls, mod), cnt in sorted(combo_counts.items()):
            print(f"  {cls:12s} + {mod:5s}: {cnt}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        img = np.load(sample["path"]).astype(np.float32)
        img = self._normalize(img)

        if img.ndim == 3:
            img = img[np.newaxis, ...]
        elif img.ndim == 4:
            img = img[:1]

        img = torch.from_numpy(img).float()

        if self.transform:
            img = self.transform(img)

        output = {
            "label":    torch.tensor(sample["class_idx"], dtype=torch.long),
            "modality": sample["modality"],
            "t1":    None,
            "flair": None,
            "dwi":   None
        }
        output[sample["modality"]] = img
        return output

    def _normalize(self, img):
        nonzero = img[img > 0]
        if len(nonzero) > 0:
            p_low, p_high = np.percentile(nonzero, [1, 99])
            img = np.clip(img, p_low, p_high)
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        return img


# ============================================================================
# COLLATE
# ============================================================================

def pad_to_max(images):
    if len(images) == 0:
        return None
    shapes  = torch.tensor([i.shape[-3:] for i in images])
    max_d, max_h, max_w = shapes.max(0).values
    padded = []
    for img in images:
        _, d, h, w = img.shape
        pad = (0, max_w - w, 0, max_h - h, 0, max_d - d)
        padded.append(F.pad(img, pad))
    return torch.stack(padded)


def custom_collate_fn(batch):
    B      = len(batch)
    labels = torch.stack([b["label"] for b in batch])
    modalities = [b["modality"] for b in batch]

    def collect(mod):
        return [b[mod] for b in batch]

    def pad_and_fill(imgs):
        valid = [i for i in imgs if i is not None]
        if len(valid) == 0:
            return None
        padded = pad_to_max(valid)
        out    = torch.zeros((B, *padded.shape[1:]), dtype=padded.dtype)
        idx = 0
        for i in range(B):
            if imgs[i] is not None:
                out[i] = padded[idx]
                idx += 1
        return out

    mod_names       = ["t1", "flair", "dwi"]
    sample_mod_mask = torch.zeros(B, 3, dtype=torch.bool)
    for i, mod in enumerate(modalities):
        j = mod_names.index(mod)
        sample_mod_mask[i, j] = True

    return {
        "t1":              pad_and_fill(collect("t1")),
        "flair":           pad_and_fill(collect("flair")),
        "dwi":             pad_and_fill(collect("dwi")),
        "labels":          labels,
        "sample_mod_mask": sample_mod_mask
    }


# ============================================================================
# FIX 1: (class, modality) COMBO WEIGHTED SAMPLER
# ============================================================================

def make_weighted_sampler(dataset):
    combo_counts = defaultdict(int)
    for s in dataset.samples:
        key = (s["class_idx"], s["modality"])
        combo_counts[key] += 1

    print("\nWeighted sampler — (class, modality) combo counts:")
    for (idx, mod), cnt in sorted(combo_counts.items()):
        class_name = [k for k, v in dataset.class_to_idx.items() if v == idx][0]
        print(f"  {class_name:12s} + {mod:5s}: n={cnt}, weight={1/cnt:.5f}")

    sample_weights = [
        1.0 / combo_counts[(s["class_idx"], s["modality"])]
        for s in dataset.samples
    ]

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )


# ============================================================================
# CREATE DATALOADERS
# ============================================================================

def create_dataloaders(data_root, batch_size=4, num_workers=0,
                       split_ratio=(0.7, 0.15, 0.15), seed=42,
                       use_augmentation=True, use_weighted_sampler=True):
    loaders = {}

    for split in ["train", "val", "test"]:
        transform = MRIAugmentation() if (split == "train" and use_augmentation) else None

        dataset = Unified4ClassDataset(
            data_root=data_root,
            split=split,
            split_ratio=split_ratio,
            seed=seed,
            transform=transform
        )

        if split == "train" and use_weighted_sampler:
            sampler = make_weighted_sampler(dataset)
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=num_workers,
                collate_fn=custom_collate_fn,
                pin_memory=True
            )
        else:
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split == "train"),
                num_workers=num_workers,
                collate_fn=custom_collate_fn,
                pin_memory=True
            )

    return loaders


# ============================================================================
# PART 3: 3D SWIN TRANSFORMER ENCODER
# ============================================================================

def window_partition_3d(x, window_size):
    B, D, H, W, C = x.shape
    wd, wh, ww = window_size
    x       = x.view(B, D // wd, wd, H // wh, wh, W // ww, ww, C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
    windows = windows.view(-1, wd, wh, ww, C)
    return windows


def window_reverse_3d(windows, window_size, D, H, W):
    wd, wh, ww = window_size
    B = int(windows.shape[0] / (D * H * W / wd / wh / ww))
    x = windows.view(B, D // wd, H // wh, W // ww, wd, wh, ww, -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
    x = x.view(B, D, H, W, -1)
    return x


class WindowAttention3D(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, dropout=0.):
        super().__init__()
        self.dim         = dim
        self.window_size = window_size
        self.num_heads   = num_heads
        head_dim         = dim // num_heads
        self.scale       = head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                (2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1),
                num_heads
            )
        )

        coords_d = torch.arange(self.window_size[0])
        coords_h = torch.arange(self.window_size[1])
        coords_w = torch.arange(self.window_size[2])
        coords   = torch.stack(torch.meshgrid([coords_d, coords_h, coords_w], indexing='ij'))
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

        self.qkv       = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(dropout)
        self.proj      = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q    = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1] * self.window_size[2],
            self.window_size[0] * self.window_size[1] * self.window_size[2], -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW   = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x    = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x    = self.proj(x)
        x    = self.proj_drop(x)
        return x


class SwinTransformerBlock3D(nn.Module):
    def __init__(self, dim, num_heads, window_size=(3, 3, 3), shift_size=(0, 0, 0),
                 mlp_ratio=4., qkv_bias=True, dropout=0., attn_dropout=0.):
        super().__init__()
        self.dim         = dim
        self.num_heads   = num_heads
        self.window_size = window_size
        self.shift_size  = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn  = WindowAttention3D(
            dim, window_size=window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, dropout=attn_dropout
        )
        self.norm2    = nn.LayerNorm(dim)
        mlp_hidden    = int(dim * mlp_ratio)
        self.mlp      = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        B, D, H, W, C = x.shape
        shortcut = x
        x = self.norm1(x)

        if any(s > 0 for s in self.shift_size):
            shifted_x = torch.roll(
                x,
                shifts=(-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]),
                dims=(1, 2, 3)
            )
        else:
            shifted_x = x

        x_windows    = window_partition_3d(shifted_x, self.window_size)
        x_windows    = x_windows.view(-1, self.window_size[0] * self.window_size[1] * self.window_size[2], C)
        attn_windows = self.attn(x_windows)
        attn_windows = attn_windows.view(-1, self.window_size[0], self.window_size[1], self.window_size[2], C)
        shifted_x    = window_reverse_3d(attn_windows, self.window_size, D, H, W)

        if any(s > 0 for s in self.shift_size):
            x = torch.roll(
                shifted_x,
                shifts=(self.shift_size[0], self.shift_size[1], self.shift_size[2]),
                dims=(1, 2, 3)
            )
        else:
            x = shifted_x

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class PatchMerging3D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim       = dim
        self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
        self.norm      = nn.LayerNorm(8 * dim)

    def forward(self, x):
        B, D, H, W, C = x.shape
        pad_d = (2 - D % 2) % 2
        pad_h = (2 - H % 2) % 2
        pad_w = (2 - W % 2) % 2
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            x = F.pad(x.permute(0, 4, 1, 2, 3), (0, pad_w, 0, pad_h, 0, pad_d))
            x = x.permute(0, 2, 3, 4, 1)
            D, H, W = D + pad_d, H + pad_h, W + pad_w

        x0 = x[:, 0::2, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, 0::2, :]
        x3 = x[:, 1::2, 1::2, 0::2, :]
        x4 = x[:, 0::2, 0::2, 1::2, :]
        x5 = x[:, 1::2, 0::2, 1::2, :]
        x6 = x[:, 0::2, 1::2, 1::2, :]
        x7 = x[:, 1::2, 1::2, 1::2, :]

        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], -1)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class SwinEncoder3D(nn.Module):
    def __init__(self, out_dim=512, embed_dim=48, depths=[2, 2, 2, 2],
                 num_heads=[2, 4, 8, 16], window_size=(3, 3, 3), dropout=0.1):
        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim  = embed_dim
        self.patch_embed = nn.Conv3d(1, embed_dim, kernel_size=4, stride=4)
        self.patch_norm  = nn.LayerNorm(embed_dim)

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer_dim = int(embed_dim * 2 ** i_layer)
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
            downsample = PatchMerging3D(dim=layer_dim) if i_layer < self.num_layers - 1 else None
            self.layers.append(nn.ModuleDict({'blocks': blocks, 'downsample': downsample}))

        self.norm    = nn.LayerNorm(int(embed_dim * 2 ** (self.num_layers - 1)))
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        final_dim    = int(embed_dim * 2 ** (self.num_layers - 1))
        self.fc      = nn.Sequential(
            nn.Linear(final_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.patch_norm(x)
        for layer in self.layers:
            for block in layer['blocks']:
                x = block(x)
            if layer['downsample'] is not None:
                x = layer['downsample'](x)
        x = self.norm(x)
        x = x.permute(0, 4, 1, 2, 3)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x


# ============================================================================
# PART 4: FUSION TRANSFORMER — FIX 2: MODALITY EMBEDDINGS
# ============================================================================

class FusionTransformer(nn.Module):
    def __init__(self, feat_dim=512, num_heads=8, num_layers=2, dropout=0.3):
        super().__init__()
        self.feat_dim = feat_dim
        self.modality_embed = nn.Embedding(3, feat_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim,
            nhead=num_heads,
            dim_feedforward=feat_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation='gelu',
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(feat_dim)

    def forward(self, t1=None, flair=None, dwi=None, sample_mod_mask=None):
        batch_size, device = None, None
        for feat in [t1, flair, dwi]:
            if feat is not None:
                batch_size = feat.shape[0]
                device     = feat.device
                break

        if batch_size is None:
            raise ValueError("At least one modality must be provided")

        mod_ids    = torch.arange(3, device=device)
        mod_embeds = self.modality_embed(mod_ids)

        feats = []
        for i, feat in enumerate([t1, flair, dwi]):
            base = feat if feat is not None else torch.zeros(batch_size, self.feat_dim, device=device)
            feats.append(base + mod_embeds[i].unsqueeze(0))

        features = torch.stack(feats, dim=1)

        if sample_mod_mask is not None:
            attention_mask = ~sample_mod_mask.to(device)
        else:
            present        = torch.tensor([t1 is not None, flair is not None, dwi is not None], device=device)
            attention_mask = (~present).unsqueeze(0).expand(batch_size, -1)

        transformed = self.transformer(features, src_key_padding_mask=attention_mask)
        weight_mask = (~attention_mask).float().unsqueeze(-1)
        fused       = (transformed * weight_mask).sum(dim=1) / weight_mask.sum(dim=1).clamp(min=1)
        fused       = self.norm(fused)
        return fused


# ============================================================================
# PART 5: COMPLETE MODEL
# ============================================================================

class SwinBased4ClassBrainClassifier(nn.Module):
    def __init__(self, feat_dim=512, dropout=0.3, embed_dim=48, fusion_heads=8):
        super().__init__()

        print("\n" + "="*60)
        print("Building Swin-Based 4-Class Brain Classifier v3 FIXED")
        print("="*60)

        assert feat_dim % fusion_heads == 0, \
            f"feat_dim ({feat_dim}) must be divisible by fusion_heads ({fusion_heads})"

        self.t1_encoder    = SwinEncoder3D(out_dim=feat_dim, embed_dim=embed_dim, dropout=dropout)
        self.flair_encoder = SwinEncoder3D(out_dim=feat_dim, embed_dim=embed_dim, dropout=dropout)
        self.dwi_encoder   = SwinEncoder3D(out_dim=feat_dim, embed_dim=embed_dim, dropout=dropout)

        self.fusion = FusionTransformer(feat_dim=feat_dim, num_heads=fusion_heads, dropout=dropout)

        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 4)
        )

        total_params   = sum(p.numel() for p in self.parameters())
        encoder_params = sum(p.numel() for p in self.t1_encoder.parameters())
        print(f"✓ Model created | Total params: {total_params:,} | Per encoder: {encoder_params:,}")
        print(f"✓ Modality embeddings: ENABLED (fixes Alz vs MS T1 confusion)")
        print("="*60 + "\n")

    def forward(self, t1=None, flair=None, dwi=None,
                sample_mod_mask=None, return_features=False):

        t1_feat    = self.t1_encoder(t1)       if t1    is not None else None
        flair_feat = self.flair_encoder(flair) if flair is not None else None
        dwi_feat   = self.dwi_encoder(dwi)     if dwi   is not None else None

        fused_feat = self.fusion(t1_feat, flair_feat, dwi_feat,
                                 sample_mod_mask=sample_mod_mask)
        logits = self.classifier(fused_feat)

        if return_features:
            return logits, {
                't1_features':    t1_feat,
                'flair_features': flair_feat,
                'dwi_features':   dwi_feat,
                'fused_features': fused_feat
            }
        return logits

    def predict(self, t1=None, flair=None, dwi=None, sample_mod_mask=None):
        self.eval()
        with torch.no_grad():
            logits     = self.forward(t1, flair, dwi, sample_mod_mask=sample_mod_mask)
            probs      = F.softmax(logits, dim=1)
            class_pred = logits.argmax(dim=1)
            confidence = probs.max(dim=1)[0]
        return class_pred, probs, confidence


# ============================================================================
# PART 6: FOCAL LOSS
# ============================================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss    = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt         = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


# ============================================================================
# PART 7: TRAINING
# ============================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch,
                    scaler=None, use_amp=False):
    model.train()
    running_loss = 0.0
    all_preds, all_targets = [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1} [Train]')

    for batch_idx, batch in enumerate(pbar):
        t1    = batch['t1'].to(device)    if batch['t1']    is not None else None
        flair = batch['flair'].to(device) if batch['flair'] is not None else None
        dwi   = batch['dwi'].to(device)   if batch['dwi']   is not None else None
        labels          = batch['labels'].to(device)
        sample_mod_mask = batch['sample_mod_mask'].to(device)

        optimizer.zero_grad()

        with autocast('cuda', enabled=use_amp):
            logits = model(t1=t1, flair=flair, dwi=dwi, sample_mod_mask=sample_mod_mask)
            loss   = criterion(logits, labels)

        preds = logits.argmax(dim=1)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        running_loss += loss.item()
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(labels.detach().cpu().numpy())

        pbar.set_postfix({
            'loss': running_loss / (batch_idx + 1),
            'acc':  accuracy_score(all_targets, all_preds)
        })

    avg_loss = running_loss / len(dataloader)
    acc = accuracy_score(all_targets, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average='macro', zero_division=0
    )
    return {'loss': avg_loss, 'accuracy': acc,
            'precision': precision, 'recall': recall, 'f1': f1}


# ============================================================================
# PART 8: VALIDATION
# ============================================================================

@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch):
    model.eval()
    running_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []

    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1} [Val]')

    for batch_idx, batch in enumerate(pbar):
        t1    = batch['t1'].to(device)    if batch['t1']    is not None else None
        flair = batch['flair'].to(device) if batch['flair'] is not None else None
        dwi   = batch['dwi'].to(device)   if batch['dwi']   is not None else None
        labels          = batch['labels'].to(device)
        sample_mod_mask = batch['sample_mod_mask'].to(device)

        logits = model(t1=t1, flair=flair, dwi=dwi, sample_mod_mask=sample_mod_mask)
        loss   = criterion(logits, labels)
        preds  = logits.argmax(dim=1)
        probs  = F.softmax(logits, dim=1)

        running_loss += loss.item()
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(labels.detach().cpu().numpy())
        all_probs.extend(probs.detach().cpu().numpy())

        pbar.set_postfix({
            'loss': running_loss / (batch_idx + 1),
            'acc':  accuracy_score(all_targets, all_preds)
        })

    avg_loss = running_loss / len(dataloader)
    acc      = accuracy_score(all_targets, all_preds)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average='macro', zero_division=0
    )
    per_class_p, per_class_r, per_class_f1, per_class_support = precision_recall_fscore_support(
        all_targets, all_preds, average=None, zero_division=0
    )
    cm = confusion_matrix(all_targets, all_preds)

    try:
        targets_onehot = np.eye(4)[all_targets]
        auc_score = roc_auc_score(
            targets_onehot, np.array(all_probs),
            average='macro', multi_class='ovr'
        )
    except Exception:
        auc_score = None

    return {
        'loss': avg_loss, 'accuracy': acc,
        'precision': precision, 'recall': recall, 'f1': f1,
        'per_class_precision': per_class_p,
        'per_class_recall':    per_class_r,
        'per_class_f1':        per_class_f1,
        'per_class_support':   per_class_support,
        'confusion_matrix':    cm,
        'auc':                 auc_score
    }


# ============================================================================
# UTILITIES
# ============================================================================

def print_metrics(metrics, phase='Train'):
    class_names = ['Healthy', 'Alzheimers', 'MS', 'Stroke']
    print(f"\n{phase} Metrics:")
    print(f"  Loss:       {metrics['loss']:.4f}")
    print(f"  Accuracy:   {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Macro F1:   {metrics['f1']:.4f}")
    print(f"  Precision:  {metrics['precision']:.4f}")
    print(f"  Recall:     {metrics['recall']:.4f}")
    if metrics.get('auc'):
        print(f"  AUC:        {metrics['auc']:.4f}")

    if 'per_class_f1' in metrics:
        print(f"\n  Per-class F1:")
        for name, f1, support in zip(class_names, metrics['per_class_f1'], metrics['per_class_support']):
            bar = '█' * int(f1 * 20)
            print(f"    {name:12s}: {f1:.4f}  {bar}  (n={int(support)})")


def save_checkpoint(model, optimizer, scheduler, epoch, metrics,
                    checkpoint_dir, is_best=False, scaler=None):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    safe_metrics = {}
    for k, v in metrics.items():
        safe_metrics[k] = v.tolist() if isinstance(v, np.ndarray) else v

    checkpoint = {
        'epoch':                epoch,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'scaler_state_dict':    scaler.state_dict() if scaler else None,
        'metrics':              safe_metrics
    }

    torch.save(checkpoint, checkpoint_dir / 'checkpoint_latest.pth')
    if is_best:
        torch.save(checkpoint, checkpoint_dir / 'checkpoint_best.pth')
        print(f"  ✓ Saved best model (F1: {metrics['f1']:.4f})")


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None,
                    scaler=None, device='cuda'):
    print(f"\n{'='*80}")
    print(f"RESUMING FROM: {checkpoint_path}")
    print(f"{'='*80}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded model state")

    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"✓ Loaded optimizer state")

    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print(f"✓ Loaded scheduler state")

    if scaler and checkpoint.get('scaler_state_dict'):
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        print(f"✓ Loaded GradScaler state")

    start_epoch = checkpoint['epoch'] + 1
    metrics     = checkpoint.get('metrics', {})
    print(f"\nResuming from epoch {start_epoch} | F1: {metrics.get('f1', 'N/A')}")

    history = None
    history_path = Path(checkpoint_path).parent / 'history.json'
    if history_path.exists():
        with open(history_path, 'r') as f:
            history = json.load(f)
        print(f"✓ Loaded history ({len(history['train_loss'])} epochs)")

    return start_epoch, metrics, history


def plot_confusion_matrix(cm, epoch, save_dir):
    class_names = ['Healthy', 'Alzheimers', 'MS', 'Stroke']
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - Epoch {epoch+1}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_dir / f'confusion_matrix_epoch_{epoch+1}.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_training_history(history, save_dir):
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    axes[0, 0].plot(history['train_loss'], label='Train', marker='o', markersize=4)
    axes[0, 0].plot(history['val_loss'],   label='Val',   marker='s', markersize=4)
    axes[0, 0].set_title('Loss'); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(history['train_acc'], label='Train', marker='o', markersize=4)
    axes[0, 1].plot(history['val_acc'],   label='Val',   marker='s', markersize=4)
    axes[0, 1].set_title('Accuracy'); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(history['train_f1'], label='Train', marker='o', markersize=4)
    axes[1, 0].plot(history['val_f1'],   label='Val',   marker='s', markersize=4)
    axes[1, 0].set_title('F1 Score'); axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].text(0.5, 0.5, 'Swin Transformer\nBrain Classifier v3\n(Modality Embeddings Fixed)',
                    ha='center', va='center', fontsize=12)
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(save_dir / 'training_history.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# MAIN  ←  KEY CHANGE: auto-resume from checkpoint_latest.pth if it exists
# ============================================================================

def main():
    print("\n" + "="*80)
    print("SWIN TRANSFORMER 4-CLASS BRAIN DISEASE CLASSIFICATION  v3 FIXED")
    print("FIXES: Modality Embeddings | Combo Sampler | Stronger Alz Weight")
    print("="*80)

    config = {
        # Data
        'data_root':   "/content/drive/MyDrive/project",
        'batch_size':  2,
        'num_workers': 0,
        'split_ratio': (0.7, 0.15, 0.15),

        # Augmentation & Sampling
        'use_augmentation':     True,
        'use_weighted_sampler': True,

        # Model
        'feat_dim':     256,
        'dropout':      0.3,
        'embed_dim':    24,
        'fusion_heads': 8,

        # Training
        'num_epochs':    40,
        'learning_rate': 1e-4,
        'weight_decay':  0.05,
        'use_amp':       False,

        # Loss
        'loss_type':     'focal',
        'focal_gamma':   2.0,
        'class_weights': [1.0, 6.0, 1.0, 1.0],

        # Checkpointing
        'checkpoint_dir': '/content/drive/MyDrive/project/checkpoints_v5',
        'save_plots':     True,

        # Device
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'seed':   42
    }

    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  {key:25s}: {value}")

    checkpoint_dir  = Path(config['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    latest_ckpt = checkpoint_dir / 'checkpoint_latest.pth'
    best_ckpt   = checkpoint_dir / 'checkpoint_best.pth'

    # ── Auto-detect whether a v3 checkpoint already exists ──────────────────
    resume_path = None
    if latest_ckpt.exists():
        resume_path = latest_ckpt
        print(f"\n⚡ Found existing checkpoint — resuming from: {resume_path}")
    else:
        print("\n🆕 No checkpoint found — starting from scratch")
    # ────────────────────────────────────────────────────────────────────────

    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    random.seed(config['seed'])

    print("\n" + "="*80)
    print("Loading Data")
    print("="*80)

    loaders = create_dataloaders(
        data_root=config['data_root'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        split_ratio=config['split_ratio'],
        seed=config['seed'],
        use_augmentation=config['use_augmentation'],
        use_weighted_sampler=config['use_weighted_sampler']
    )

    model = SwinBased4ClassBrainClassifier(
        feat_dim=config['feat_dim'],
        dropout=config['dropout'],
        embed_dim=config['embed_dim'],
        fusion_heads=config['fusion_heads']
    ).to(config['device'])

    if config['device'] == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    class_weights = torch.tensor(config['class_weights'], dtype=torch.float).to(config['device'])
    criterion     = FocalLoss(alpha=class_weights, gamma=config['focal_gamma'])
    print(f"Loss: Focal (gamma={config['focal_gamma']}) | weights={config['class_weights']}")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-7)
    scaler    = GradScaler('cuda') if config['use_amp'] else None

    # ── Resume or start fresh ───────────────────────────────────────────────
    start_epoch = 0
    best_val_f1 = 0.0
    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'val_loss':   [], 'val_acc':   [], 'val_f1':   []
    }

    if resume_path is not None:
        start_epoch, last_metrics, loaded_history = load_checkpoint(
            resume_path, model, optimizer, scheduler, scaler,
            device=config['device']
        )
        if loaded_history is not None:
            history = loaded_history
        # Restore best F1 seen so far (use best checkpoint metrics if available)
        if best_ckpt.exists():
            best_meta = torch.load(best_ckpt, map_location='cpu', weights_only=False)
            best_val_f1 = best_meta.get('metrics', {}).get('f1', 0.0)
            print(f"✓ Best val F1 so far: {best_val_f1:.4f}")
    # ────────────────────────────────────────────────────────────────────────

    print("\n" + "="*80)
    if start_epoch == 0:
        print("Training from scratch")
    else:
        print(f"Resuming training from epoch {start_epoch + 1} / {config['num_epochs']}")
    print("="*80)

    for epoch in range(start_epoch, config['num_epochs']):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{config['num_epochs']}")
        print(f"{'='*80}")

        train_metrics = train_one_epoch(
            model, loaders['train'], criterion, optimizer,
            config['device'], epoch, scaler, config['use_amp']
        )
        print_metrics(train_metrics, 'Train')

        val_metrics = validate(model, loaders['val'], criterion, config['device'], epoch)
        print_metrics(val_metrics, 'Validation')

        scheduler.step()
        print(f"\nLearning Rate: {optimizer.param_groups[0]['lr']:.2e}")

        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])

        is_best = val_metrics['f1'] > best_val_f1
        if is_best:
            best_val_f1 = val_metrics['f1']

        save_checkpoint(model, optimizer, scheduler, epoch, val_metrics,
                        checkpoint_dir, is_best, scaler)

        if config['save_plots'] and (epoch + 1) % 10 == 0:
            plot_confusion_matrix(val_metrics['confusion_matrix'], epoch, checkpoint_dir)

        with open(checkpoint_dir / 'history.json', 'w') as f:
            json.dump(history, f, indent=2)

        if config['save_plots'] and (epoch + 1) % 5 == 0:
            plot_training_history(history, checkpoint_dir)

    # Final test
    print("\n" + "="*80)
    print("Final Evaluation on Test Set (best checkpoint)")
    print("="*80)

    best_ckpt_data = torch.load(
        checkpoint_dir / 'checkpoint_best.pth',
        map_location=config['device'], weights_only=False
    )
    model.load_state_dict(best_ckpt_data['model_state_dict'])

    test_metrics = validate(model, loaders['test'], criterion, config['device'], config['num_epochs'])
    print_metrics(test_metrics, 'Test')

    if config['save_plots']:
        plot_confusion_matrix(test_metrics['confusion_matrix'], config['num_epochs'], checkpoint_dir)
        plot_training_history(history, checkpoint_dir)

    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print(f"Best Val F1:   {best_val_f1:.4f}")
    print(f"Test F1:       {test_metrics['f1']:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print("="*80 + "\n")


# ============================================================================
# INFERENCE
# ============================================================================

def normalize_for_inference(img):
    nonzero = img[img > 0]
    if len(nonzero) > 0:
        p_low, p_high = np.percentile(nonzero, [1, 99])
        img = np.clip(img, p_low, p_high)
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
    return img


def load_for_inference(path, device):
    raw = np.load(path).astype(np.float32)
    raw = normalize_for_inference(raw)

    if raw.ndim == 3:
        raw = raw[np.newaxis, np.newaxis, ...]
    elif raw.ndim == 4:
        raw = raw[:1][np.newaxis, ...]

    tensor = torch.from_numpy(raw).float().to(device)

    _, _, D, H, W = tensor.shape
    pad_d = (4 - D % 4) % 4
    pad_h = (4 - H % 4) % 4
    pad_w = (4 - W % 4) % 4
    if pad_d or pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h, 0, pad_d))

    return tensor


def predict_with_tta(model, tensor, modality, device, class_names):
    mod_idx = {'t1': 0, 'flair': 1, 'dwi': 2}[modality]
    mask    = torch.zeros(1, 3, dtype=torch.bool, device=device)
    mask[0, mod_idx] = True

    flip_combos = [
        [],
        [-1], [-2], [-3],
        [-1, -2], [-1, -3], [-2, -3],
        [-1, -2, -3],
    ]

    all_probs = []
    model.eval()
    with torch.no_grad():
        for dims in flip_combos:
            aug = torch.flip(tensor, dims=[d + 2 for d in dims]) if dims else tensor
            t1    = aug if modality == 't1'    else None
            flair = aug if modality == 'flair' else None
            dwi   = aug if modality == 'dwi'   else None
            logits = model(t1=t1, flair=flair, dwi=dwi, sample_mod_mask=mask)
            all_probs.append(F.softmax(logits, dim=1))

    avg_probs  = torch.stack(all_probs).mean(0)
    pred_idx   = avg_probs.argmax(dim=1).item()
    confidence = avg_probs.max(dim=1)[0].item()
    return pred_idx, avg_probs, confidence



if __name__ == '__main__':
    main()
    # After training completes, run:
    # run_adni_inference()