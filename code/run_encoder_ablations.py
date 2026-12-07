#!/usr/bin/env python3
# run_encoder_ablations.py
#
# Focused encoder ablation study for retrieval-based ECG embeddings.
#
# Runs ONLY:
#   1) conv_only
#   2) conv_lstm
#   3) conv_transformer
#
# The full V3 (conv + BiLSTM + Transformer) is intentionally NOT trained here;
# use your already reported paper result for that row.
#
# Outputs:
#   - per-variant checkpoints
#   - per-variant training history CSV
#   - per-variant final retrieval evaluation NPZ
#   - unified ablation_report.csv
#   - unified ablation_report.json
#   - unified ablation_report_macro.md

from __future__ import annotations

import os
import json
import time
import copy
import argparse
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler

try:
    import faiss  # type: ignore
except Exception as e:
    raise ImportError("faiss is required. Install: pip install faiss-cpu (or faiss-gpu).") from e

try:
    from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
except Exception as e:
    raise ImportError("scikit-learn is required. Install: pip install scikit-learn") from e

from utils.augmentations import ECGTwoViewAugment, AugConfig
from utils.embedding_model import (
    InceptionStem1D,
    ResBlockDown,
    ResBlock1D_SE,
    ResBlockDilated_SE,
    MHAttnPool1D,
)

VARIANTS = ["conv_only", "conv_lstm", "conv_transformer"]

DISPLAY_NAME = {
    "conv_only": "Conv only",
    "conv_lstm": "Conv + BiLSTM",
    "conv_transformer": "Conv + Transformer",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_int_tuple(s: str) -> Tuple[int, ...]:
    vals = tuple(int(x) for x in s.split(",") if x.strip())
    if len(vals) == 0:
        raise ValueError(f"Could not parse any integers from: {s}")
    return vals


def json_safe(x: Any):
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    return x


def save_json(path: str, obj: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(json_safe(obj), f, indent=2, sort_keys=True)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def subsample_indices(indices: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    if max_n <= 0 or len(indices) <= max_n:
        return np.asarray(indices, dtype=np.int64)
    rng = np.random.default_rng(seed)
    out = rng.choice(indices, size=max_n, replace=False)
    return np.sort(out.astype(np.int64))


class RefinedBeatTwoViewDataset(Dataset):
    def __init__(self, prefix: str, aug, copy_numpy: bool = True):
        super().__init__()
        self.X = np.load(f"{prefix}_X.npy", mmap_mode="r")
        self.y = np.load(f"{prefix}_y.npy", mmap_mode="r")
        self.ecg_id = np.load(f"{prefix}_ecg_id.npy", mmap_mode="r")
        self.tags = np.load(f"{prefix}_tags.npy", allow_pickle=True).tolist()
        self.copy_numpy = bool(copy_numpy)
        self.aug = aug

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        x_np = self.X[idx]
        y_np = self.y[idx]
        eid = int(self.ecg_id[idx])

        if self.copy_numpy:
            x = torch.from_numpy(np.array(x_np, dtype=np.float32, copy=True))
            y = torch.from_numpy(np.array(y_np, dtype=np.uint8, copy=True))
        else:
            x = torch.from_numpy(np.asarray(x_np, dtype=np.float32))
            y = torch.from_numpy(np.asarray(y_np, dtype=np.uint8))

        x1 = self.aug(x) if self.aug is not None else x.clone()
        x2 = self.aug(x) if self.aug is not None else x.clone()
        return x1, x2, y, eid


class BeatMemmapDataset(Dataset):
    def __init__(self, X_path: str, indices: np.ndarray, copy_x: bool = True):
        self.X = np.load(X_path, mmap_mode="r")
        self.indices = indices.astype(np.int64)
        self.copy_x = bool(copy_x)

    def __len__(self):
        return self.indices.shape[0]

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        if self.copy_x:
            x = np.array(self.X[idx], dtype=np.float32, copy=True)
        else:
            x = np.asarray(self.X[idx], dtype=np.float32)
        return torch.from_numpy(x)


def load_strat_folds(ptbxl_database_csv: str) -> Dict[int, int]:
    df = pd.read_csv(ptbxl_database_csv)
    if "ecg_id" not in df.columns or "strat_fold" not in df.columns:
        raise ValueError("ptbxl_database.csv must contain ecg_id and strat_fold columns.")
    return {int(r.ecg_id): int(r.strat_fold) for r in df.itertuples(index=False)}


def make_split_indices(
    refined_prefix: str,
    ptbxl_database_csv: str,
    train_folds=(1, 2, 3, 4, 5, 6, 7, 8),
    val_folds=(9,),
    test_folds=(10,),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ecg_id = np.load(f"{refined_prefix}_ecg_id.npy", mmap_mode="r")
    fold_map = load_strat_folds(ptbxl_database_csv)

    folds = np.zeros((ecg_id.shape[0],), dtype=np.int16)
    for i in range(ecg_id.shape[0]):
        eid = int(ecg_id[i])
        f = fold_map.get(eid, -1)
        if f == -1:
            raise RuntimeError(f"ecg_id={eid} not found in ptbxl_database.csv fold map.")
        folds[i] = f

    all_idx = np.arange(ecg_id.shape[0], dtype=np.int64)
    train_idx = all_idx[np.isin(folds, np.array(train_folds, dtype=np.int16))]
    val_idx = all_idx[np.isin(folds, np.array(val_folds, dtype=np.int16))]
    test_idx = all_idx[np.isin(folds, np.array(test_folds, dtype=np.int16))]
    return train_idx, val_idx, test_idx


class MultiLabelSupConLossWeighted(nn.Module):
    def __init__(
        self,
        temperature: float = 0.1,
        ignore_index: Optional[int] = None,
        p: float = 2.0,
        min_jacc: float = 0.10,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.ignore_index = ignore_index
        self.p = float(p)
        self.min_jacc = float(min_jacc)

    def forward(self, z: torch.Tensor, y: torch.Tensor, return_stats: bool = False):
        device = z.device
        b = z.shape[0]

        sim = (z @ z.t()) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        y = y.float()
        if self.ignore_index is not None:
            y = y.clone()
            y[:, self.ignore_index] = 0.0

        anchor_ok = (y.sum(dim=1) > 0)

        inter = (y @ y.t())
        y_sum = y.sum(dim=1, keepdim=True)
        union = (y_sum + y_sum.t() - inter).clamp_min(1e-6)
        jacc = inter / union

        eye = torch.eye(b, dtype=torch.bool, device=device)
        w = jacc.masked_fill(eye, 0.0)

        if self.min_jacc > 0:
            w = torch.where(w >= self.min_jacc, w, torch.zeros_like(w))
        if self.p != 1.0:
            w = w.pow(self.p)

        exp_sim = torch.exp(sim) * (~eye).float()
        denom = exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12)
        log_prob = sim - torch.log(denom)

        w_sum = w.sum(dim=1)
        valid = (w_sum > 0) & anchor_ok

        if valid.sum() == 0:
            loss = torch.zeros((), device=device, dtype=z.dtype)
        else:
            loss_per_anchor = -(log_prob * w).sum(dim=1) / w_sum.clamp_min(1e-12)
            loss = loss_per_anchor[valid].mean()

        if not return_stats:
            return loss

        avg_pos_weight = w_sum.mean()

        eligible = anchor_ok
        if eligible.any():
            pct_no_pos = ((eligible & (~(w_sum > 0))).float().sum() /
                          eligible.float().sum().clamp_min(1.0))
        else:
            pct_no_pos = torch.zeros((), device=device, dtype=z.dtype)

        denom_pos = (w > 0).float().sum().clamp_min(1.0)
        avg_jacc_pos = (jacc * (w > 0).float()).sum() / denom_pos

        return loss, avg_pos_weight, pct_no_pos, avg_jacc_pos


class RecordSupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, z: torch.Tensor, ecg_id: torch.Tensor) -> torch.Tensor:
        device = z.device

        z = F.normalize(z, p=2, dim=1)
        sim = (z @ z.t()) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        eye = torch.eye(z.shape[0], dtype=torch.bool, device=device)
        exp_sim = torch.exp(sim) * (~eye).float()
        denom = exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12)
        log_prob = sim - torch.log(denom)

        eid = ecg_id.view(-1, 1)
        pos = (eid == eid.t()) & (~eye)

        pos_cnt = pos.float().sum(dim=1)
        valid = pos_cnt > 0

        if valid.sum() == 0:
            return torch.zeros((), device=device, dtype=z.dtype)

        loss_per_anchor = -(log_prob * pos.float()).sum(dim=1) / pos_cnt.clamp_min(1.0)
        return loss_per_anchor[valid].mean()


class TagBalancedBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        y_multihot: np.ndarray,
        indices_pool: np.ndarray,
        tags: List[str],
        ecg_id_full: np.ndarray,
        batch_size: int,
        tags_per_batch: int = 3,
        samples_per_tag: int = 32,
        exclude_tag: Optional[str] = None,
        always_include_tag: Optional[str] = "HYP",
        norm_tag: str = "NORM",
        norm_cap_frac: float = 0.35,
        record_pair_frac: float = 0.25,
        seed: int = 0,
        drop_last: bool = True,
    ):
        self.y_full = y_multihot
        self.ecg_id_full = ecg_id_full
        self.pool = indices_pool.astype(np.int64)
        self.tags = tags
        self.batch_size = int(batch_size)
        self.tags_per_batch = int(tags_per_batch)
        self.samples_per_tag = int(samples_per_tag)
        self.exclude_tag = exclude_tag
        self.always_include_tag = always_include_tag
        self.norm_tag = str(norm_tag)
        self.norm_cap_frac = float(norm_cap_frac)
        self.record_pair_frac = float(record_pair_frac)
        self.drop_last = bool(drop_last)

        assert self.tags_per_batch * self.samples_per_tag == self.batch_size, \
            "Require batch_size == tags_per_batch*samples_per_tag."

        self.rng = random.Random(seed)

        tag_to_i = {t: i for i, t in enumerate(tags)}
        self.tag_to_i = tag_to_i

        valid_tag_ids = list(range(len(tags)))
        if exclude_tag is not None and exclude_tag in tag_to_i:
            ex_id = tag_to_i[exclude_tag]
            valid_tag_ids = [i for i in valid_tag_ids if i != ex_id]

        self.by_tag: Dict[int, List[int]] = {tid: [] for tid in valid_tag_ids}
        for idx in self.pool:
            yy = self.y_full[idx]
            for tid in valid_tag_ids:
                if yy[tid] == 1:
                    self.by_tag[tid].append(int(idx))

        self.valid_tag_ids = [tid for tid in valid_tag_ids if len(self.by_tag[tid]) > 0]
        if len(self.valid_tag_ids) == 0:
            raise RuntimeError("No samples for tags in this split.")

        self.always_tid = None
        if self.always_include_tag is not None and self.always_include_tag in tag_to_i:
            tid = tag_to_i[self.always_include_tag]
            if tid in self.valid_tag_ids:
                self.always_tid = tid

        self.norm_tid = tag_to_i.get(self.norm_tag, None)

        if self.norm_tid is not None:
            norm_present = []
            non_norm_present = []
            for idx in self.pool:
                yy = self.y_full[idx]
                if yy[self.norm_tid] == 1:
                    norm_present.append(int(idx))
                else:
                    non_norm_present.append(int(idx))
            self.norm_pool = norm_present
            self.non_norm_pool = non_norm_present
        else:
            self.norm_pool = []
            self.non_norm_pool = [int(i) for i in self.pool.tolist()]

        if len(self.non_norm_pool) == 0:
            self.non_norm_pool = [int(i) for i in self.pool.tolist()]

        self.ecg_to_indices: Dict[int, List[int]] = {}
        for idx in self.pool:
            eid = int(self.ecg_id_full[idx])
            self.ecg_to_indices.setdefault(eid, []).append(int(idx))

        self.pairable_records = [eid for eid, inds in self.ecg_to_indices.items() if len(inds) >= 2]
        self._num_batches = max(1, len(self.pool) // self.batch_size)

    def __len__(self):
        return self._num_batches

    def _count_norm(self, batch: List[int]) -> int:
        if self.norm_tid is None:
            return 0
        return sum(int(self.y_full[idx][self.norm_tid] == 1) for idx in batch)

    def _inject_record_pairs(self, batch: List[int], used: set):
        if not self.pairable_records:
            return batch

        n_pairs = int(round(self.batch_size * self.record_pair_frac))
        n_pairs = max(0, min(n_pairs, self.batch_size // 2))
        if n_pairs == 0:
            return batch

        positions = list(range(self.batch_size))
        self.rng.shuffle(positions)
        positions = positions[:n_pairs]

        for pos in positions:
            anchor_idx = batch[pos]
            eid = int(self.ecg_id_full[anchor_idx])
            cand_list = self.ecg_to_indices.get(eid, None)
            if not cand_list or len(cand_list) < 2:
                continue

            repl = self.rng.choice(cand_list)
            tries = 0
            while (repl in used or repl == anchor_idx) and tries < 25:
                repl = self.rng.choice(cand_list)
                tries += 1

            if repl in used or repl == anchor_idx:
                continue

            tgt_pos = self.rng.randrange(self.batch_size)
            tries2 = 0
            while tgt_pos == pos and tries2 < 10:
                tgt_pos = self.rng.randrange(self.batch_size)
                tries2 += 1
            if tgt_pos == pos:
                continue

            old = batch[tgt_pos]
            used.discard(old)
            batch[tgt_pos] = int(repl)
            used.add(int(repl))

        return batch

    def __iter__(self):
        norm_cap = int(round(self.batch_size * self.norm_cap_frac))
        norm_cap = max(0, min(norm_cap, self.batch_size))

        for _ in range(self._num_batches):
            k = min(self.tags_per_batch, len(self.valid_tag_ids))

            if self.always_tid is None or k == 1:
                chosen_tags = self.rng.sample(self.valid_tag_ids, k=k)
            else:
                rest = [t for t in self.valid_tag_ids if t != self.always_tid]
                chosen_tags = [self.always_tid] + self.rng.sample(rest, k=k - 1)

            batch: List[int] = []
            used = set()

            for tid in chosen_tags:
                src = self.by_tag[tid]
                for _ in range(self.samples_per_tag):
                    cand = self.rng.choice(src)
                    tries = 0
                    while cand in used and tries < 10:
                        cand = self.rng.choice(src)
                        tries += 1
                    batch.append(cand)
                    used.add(cand)

            if self.norm_tid is not None and norm_cap < self.batch_size:
                attempts = 0
                while attempts < 200:
                    n_norm = self._count_norm(batch)
                    if n_norm <= norm_cap:
                        break
                    norm_positions = [i for i, idx in enumerate(batch) if self.y_full[idx][self.norm_tid] == 1]
                    if not norm_positions:
                        break
                    pos = self.rng.choice(norm_positions)

                    repl = self.rng.choice(self.non_norm_pool)
                    tries = 0
                    while repl in used and tries < 25:
                        repl = self.rng.choice(self.non_norm_pool)
                        tries += 1
                    if repl in used:
                        break

                    used.discard(batch[pos])
                    batch[pos] = int(repl)
                    used.add(int(repl))
                    attempts += 1

            batch = self._inject_record_pairs(batch, used)
            yield batch


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
):
    warmup_steps = int(max(0, warmup_steps))
    total_steps = int(max(1, total_steps))
    min_lr_ratio = float(min_lr_ratio)

    def lr_lambda(step: int):
        if step < warmup_steps and warmup_steps > 0:
            return float(step + 1) / float(warmup_steps)
        if step >= total_steps:
            return min_lr_ratio
        t = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cos = 0.5 * (1.0 + np.cos(np.pi * t))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cos

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


class FocusedEncoderAblation(nn.Module):
    """
    V3-style encoder ablation with a shared convolutional trunk and one of:
      - conv_only
      - conv_lstm
      - conv_transformer
    """
    def __init__(
        self,
        variant: str,
        in_leads: int = 12,
        in_ch_per_lead: int = 6,
        seq_len: int = 256,
        emb_dim: int = 128,
        conv_widths: Tuple[int, ...] = (128, 192, 256),
        lstm_hidden: int = 192,
        lstm_layers: int = 2,
        p_drop: float = 0.15,
        norm: str = "group",
        act: str = "silu",
        se_ratio: float = 0.25,
        kernel_size: int = 9,
        tf_layers: int = 2,
        tf_heads: int = 4,
        tf_ff_mult: float = 4.0,
        pool_heads: int = 4,
        proj_hidden: int = 512,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")

        self.variant = variant
        self.in_leads = int(in_leads)
        self.in_ch_per_lead = int(in_ch_per_lead)
        self.seq_len = int(seq_len)
        self.in_channels = self.in_leads * self.in_ch_per_lead
        self.dropout = float(p_drop)

        base_channels = int(conv_widths[0])
        channel_mults = []
        for w in conv_widths:
            m = int(round(float(w) / float(base_channels)))
            channel_mults.append(max(1, m))

        self.stem = InceptionStem1D(
            in_ch=self.in_channels,
            out_ch=base_channels,
            ks=(5, 9, 15),
            norm=norm,
            act=act,
            dropout=self.dropout,
        )

        blocks: List[nn.Module] = []
        in_ch = base_channels
        for i, m in enumerate(channel_mults):
            out_ch = base_channels * m
            blocks.append(
                ResBlockDown(
                    in_ch, out_ch,
                    stride=2,
                    norm=norm,
                    act=act,
                    dropout=self.dropout,
                    k=kernel_size,
                )
            )
            blocks.append(
                ResBlock1D_SE(
                    out_ch,
                    k=kernel_size,
                    norm=norm,
                    act=act,
                    dropout=self.dropout,
                    se_ratio=se_ratio,
                )
            )
            if i >= 1:
                blocks.append(
                    ResBlockDilated_SE(
                        out_ch,
                        k=kernel_size,
                        dilation=2,
                        norm=norm,
                        act=act,
                        dropout=self.dropout,
                        se_ratio=se_ratio,
                    )
                )
            in_ch = out_ch

        self.conv_enc = nn.Sequential(*blocks)
        self.conv_out_ch = in_ch
        self.seq_dim = 2 * int(lstm_hidden)

        if variant == "conv_lstm":
            self.pre_seq = None
            self.lstm = nn.LSTM(
                input_size=self.conv_out_ch,
                hidden_size=int(lstm_hidden),
                num_layers=int(lstm_layers),
                dropout=self.dropout if int(lstm_layers) > 1 else 0.0,
                bidirectional=True,
                batch_first=True,
            )
            self.transformer = nn.Identity()

        elif variant == "conv_transformer":
            self.pre_seq = nn.Linear(self.conv_out_ch, self.seq_dim)
            self.lstm = None
            ff_dim = int(round(self.seq_dim * float(tf_ff_mult)))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=self.seq_dim,
                nhead=int(tf_heads),
                dim_feedforward=ff_dim,
                dropout=self.dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=int(tf_layers))

        elif variant == "conv_only":
            self.pre_seq = nn.Linear(self.conv_out_ch, self.seq_dim)
            self.lstm = None
            self.transformer = nn.Identity()

        self.pool = MHAttnPool1D(self.seq_dim, num_heads=int(pool_heads), dropout=self.dropout)
        self.proj = nn.Sequential(
            nn.Linear(self.seq_dim, int(proj_hidden)),
            nn.SiLU(inplace=True),
            nn.Dropout(self.dropout) if self.dropout > 0 else nn.Identity(),
            nn.Linear(int(proj_hidden), int(emb_dim)),
        )

    def forward(self, x: torch.Tensor):
        if x.ndim == 4:
            b, l, c, t = x.shape
            if l != self.in_leads or c != self.in_ch_per_lead or t != self.seq_len:
                raise ValueError(
                    f"Expected (B,{self.in_leads},{self.in_ch_per_lead},{self.seq_len}), got {tuple(x.shape)}"
                )
            x = x.reshape(b, l * c, t)
        elif x.ndim == 3:
            if x.shape[1] != self.in_channels:
                raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")
        else:
            raise ValueError(f"Unexpected input shape: {tuple(x.shape)}")

        h = self.stem(x)
        h = self.conv_enc(h)
        h = h.transpose(1, 2).contiguous()

        if self.variant == "conv_lstm":
            feat_seq, _ = self.lstm(h)
        else:
            feat_seq = self.pre_seq(h)
            feat_seq = self.transformer(feat_seq)

        pooled = self.pool(feat_seq)
        emb = self.proj(pooled)
        emb = F.normalize(emb, p=2, dim=1)
        return emb, feat_seq


def build_model(variant: str, args) -> nn.Module:
    return FocusedEncoderAblation(
        variant=variant,
        in_leads=12,
        in_ch_per_lead=int(args.in_ch_per_lead),
        seq_len=256,
        emb_dim=int(args.emb_dim),
        conv_widths=parse_int_tuple(args.model_widths),
        lstm_hidden=int(args.lstm_hidden),
        lstm_layers=int(args.lstm_layers),
        p_drop=float(args.p_drop),
        norm=args.norm,
        act=args.act,
        se_ratio=float(args.se_ratio),
        kernel_size=int(args.kernel_size),
        tf_layers=int(args.tf_layers),
        tf_heads=int(args.tf_heads),
        tf_ff_mult=float(args.tf_ff_mult),
        pool_heads=int(args.pool_heads),
        proj_hidden=int(args.proj_hidden),
    )


def _l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, eps, None)


@torch.inference_mode()
def embed_indices(
    model: torch.nn.Module,
    X_path: str,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 2,
    amp: bool = True,
    force_l2_normalize: bool = False,
    copy_x: bool = True,
) -> np.ndarray:
    ds = BeatMemmapDataset(X_path, indices, copy_x=copy_x)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    sample0 = ds[0]
    dummy = sample0.unsqueeze(0).to(device)
    z0, _ = model(dummy)
    d = int(z0.shape[1])

    embs = np.empty((len(ds), d), dtype=np.float32)
    k0 = 0

    for xb in tqdm(loader, desc="Embedding", leave=False):
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
            z, _ = model(xb)
        z = z.detach().float().cpu().numpy()
        if force_l2_normalize:
            z = _l2_normalize_np(z)
        embs[k0:k0 + z.shape[0]] = z
        k0 += z.shape[0]

    return embs


def build_hnsw_index(train_emb: np.ndarray, M: int = 32, ef_construction: int = 200, metric: str = "ip"):
    d = train_emb.shape[1]
    if metric == "ip":
        index = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)
    elif metric == "l2":
        index = faiss.IndexHNSWFlat(d, M, faiss.METRIC_L2)
    else:
        raise ValueError("metric must be 'ip' or 'l2'")

    index.hnsw.efConstruction = ef_construction
    index.add(train_emb.astype(np.float32, copy=False))
    return index


def knn_vote_scores(
    index,
    query_emb: np.ndarray,
    train_y: np.ndarray,
    k: int = 75,
    weight_mode: str = "softmax",
    temperature: float = 0.1,
    ef_search: int = 256,
) -> np.ndarray:
    if hasattr(index, "hnsw"):
        index.hnsw.efSearch = ef_search

    sims, neigh = index.search(query_emb.astype(np.float32, copy=False), k)
    neigh_y = train_y[neigh]

    if weight_mode == "uniform":
        w = np.ones_like(sims, dtype=np.float32)
    elif weight_mode == "relu":
        w = np.maximum(0.0, sims).astype(np.float32)
    elif weight_mode == "softmax":
        s = sims.astype(np.float32) / float(temperature)
        s = s - s.max(axis=1, keepdims=True)
        w = np.exp(s).astype(np.float32)
    else:
        raise ValueError("weight_mode must be softmax|uniform|relu")

    w_sum = w.sum(axis=1, keepdims=True) + 1e-12
    w = (w / w_sum)[:, :, None]
    scores = (w * neigh_y.astype(np.float32)).sum(axis=1)
    return scores.astype(np.float32)


def aggregate_to_records(
    beat_scores: np.ndarray,
    beat_ecg_id: np.ndarray,
    agg: str = "mean",
) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(beat_ecg_id)
    beat_scores = beat_scores[order]
    beat_ecg_id = beat_ecg_id[order]

    rec_ids = []
    rec_scores = []

    start = 0
    n = beat_ecg_id.shape[0]
    while start < n:
        eid = int(beat_ecg_id[start])
        end = start + 1
        while end < n and int(beat_ecg_id[end]) == eid:
            end += 1

        chunk = beat_scores[start:end]

        if agg == "mean":
            s = chunk.mean(axis=0)
        elif agg == "max":
            s = chunk.max(axis=0)
        elif agg == "top20":
            m = chunk.shape[0]
            kk = max(1, int(round(m * 0.2)))
            s = np.sort(chunk, axis=0)[-kk:].mean(axis=0)
        else:
            raise ValueError("agg must be mean|max|top20")

        rec_ids.append(eid)
        rec_scores.append(s)
        start = end

    return np.asarray(rec_ids, dtype=np.int32), np.asarray(rec_scores, dtype=np.float32)


def record_labels_from_beats(
    beat_y: np.ndarray,
    beat_ecg_id: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(beat_ecg_id)
    beat_y = beat_y[order]
    beat_ecg_id = beat_ecg_id[order]

    rec_ids = []
    rec_y = []
    start = 0
    n = beat_ecg_id.shape[0]
    while start < n:
        eid = int(beat_ecg_id[start])
        end = start + 1
        while end < n and int(beat_ecg_id[end]) == eid:
            end += 1
        y = (beat_y[start:end].max(axis=0) > 0).astype(np.uint8)
        rec_ids.append(eid)
        rec_y.append(y)
        start = end

    return np.asarray(rec_ids, dtype=np.int32), np.asarray(rec_y, dtype=np.uint8)


def tune_thresholds_max_f1(y_true: np.ndarray, y_score: np.ndarray, n_grid: int = 200) -> np.ndarray:
    K = y_true.shape[1]
    thr = np.zeros((K,), dtype=np.float32)
    grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float32)

    for k in range(K):
        best_f = -1.0
        best_t = 0.5
        yt = y_true[:, k]
        ys = y_score[:, k]
        if yt.min() == yt.max():
            thr[k] = 0.5
            continue
        for t in grid:
            yp = (ys >= t).astype(np.uint8)
            f = f1_score(yt, yp, zero_division=0)
            if f > best_f:
                best_f = f
                best_t = float(t)
        thr[k] = best_t
    return thr


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thr: Optional[np.ndarray] = None,
):
    K = y_true.shape[1]
    valid = (y_true.min(axis=0) != y_true.max(axis=0))

    aucs = np.full((K,), np.nan, dtype=np.float32)
    aps = np.full((K,), np.nan, dtype=np.float32)

    for k in range(K):
        if not valid[k]:
            continue
        yt = y_true[:, k]
        ys = y_score[:, k]
        aucs[k] = float(roc_auc_score(yt, ys))
        aps[k] = float(average_precision_score(yt, ys))

    out = {
        "valid_mask": valid.astype(bool),
        "auc_per_tag": aucs,
        "auc_macro_valid": float(np.nanmean(aucs)),
        "ap_per_tag": aps,
        "ap_macro_valid": float(np.nanmean(aps)),
    }

    if thr is not None:
        y_pred = (y_score >= thr[None, :]).astype(np.uint8)
        f1s = np.full((K,), np.nan, dtype=np.float32)
        for k in range(K):
            if not valid[k]:
                continue
            f1s[k] = float(f1_score(y_true[:, k], y_pred[:, k], zero_division=0))
        out["f1_per_tag"] = f1s
        out["f1_macro_valid"] = float(np.nanmean(f1s))

    return out


def fmax_single_threshold_macro(y_true: np.ndarray, y_score: np.ndarray, n_grid: int = 200) -> Tuple[float, float]:
    valid = (y_true.min(axis=0) != y_true.max(axis=0))
    grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float32)
    best_f = -1.0
    best_t = 0.5

    for t in grid:
        y_pred = (y_score >= float(t)).astype(np.uint8)
        f1s = []
        for k in range(y_true.shape[1]):
            if not valid[k]:
                continue
            f1s.append(f1_score(y_true[:, k], y_pred[:, k], zero_division=0))
        f = float(np.mean(f1s)) if len(f1s) else float("nan")
        if f > best_f:
            best_f = f
            best_t = float(t)
    return best_f, best_t


def evaluate_retrieval(
    model: nn.Module,
    refined_prefix: str,
    train_ref_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: Optional[np.ndarray],
    tags: List[str],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    amp: bool,
    hnsw_m: int,
    ef_construction: int,
    ef_search: int,
    k: int,
    weight_mode: str,
    softmax_temp: float,
    agg: str,
    force_l2_normalize: bool,
    copy_x: bool,
    save_npz_path: Optional[str] = None,
):
    X_path = f"{refined_prefix}_X.npy"
    y_path = f"{refined_prefix}_y.npy"
    ecg_id_path = f"{refined_prefix}_ecg_id.npy"

    beat_y = np.load(y_path, mmap_mode="r")
    beat_ecg = np.load(ecg_id_path, mmap_mode="r")

    print("Embedding train reference beats...")
    train_emb = embed_indices(model, X_path, train_ref_idx, device, batch_size, num_workers, amp, force_l2_normalize, copy_x)
    print("Embedding val beats...")
    val_emb = embed_indices(model, X_path, val_idx, device, batch_size, num_workers, amp, force_l2_normalize, copy_x)

    test_emb = None
    if test_idx is not None:
        print("Embedding test beats...")
        test_emb = embed_indices(model, X_path, test_idx, device, batch_size, num_workers, amp, force_l2_normalize, copy_x)

    print("Building FAISS HNSW index...")
    index = build_hnsw_index(train_emb, M=hnsw_m, ef_construction=ef_construction, metric="ip")
    train_y = np.asarray(beat_y[train_ref_idx], dtype=np.uint8)

    print("kNN voting on val beats...")
    val_scores_beat = knn_vote_scores(index, val_emb, train_y, k=k, weight_mode=weight_mode, temperature=softmax_temp, ef_search=ef_search)

    val_ecg = np.asarray(beat_ecg[val_idx], dtype=np.int32)
    val_rec_ids, val_rec_scores = aggregate_to_records(val_scores_beat, val_ecg, agg=agg)
    val_rec_ids2, val_rec_y = record_labels_from_beats(np.asarray(beat_y[val_idx], dtype=np.uint8), val_ecg)
    assert np.array_equal(val_rec_ids, val_rec_ids2), "VAL record id mismatch."

    thr = tune_thresholds_max_f1(val_rec_y, val_rec_scores, n_grid=200)
    val_metrics = compute_metrics(val_rec_y, val_rec_scores, thr=thr)
    val_fmax, val_fmax_thr = fmax_single_threshold_macro(val_rec_y, val_rec_scores, n_grid=250)

    out = {
        "thresholds": thr,
        "val_rec_ids": val_rec_ids,
        "val_rec_scores": val_rec_scores,
        "val_rec_y": val_rec_y,
        "val_metrics": val_metrics,
        "val_fmax_single": float(val_fmax),
        "val_fmax_single_thr": float(val_fmax_thr),
    }

    if test_idx is not None:
        print("kNN voting on test beats...")
        test_scores_beat = knn_vote_scores(index, test_emb, train_y, k=k, weight_mode=weight_mode, temperature=softmax_temp, ef_search=ef_search)

        test_ecg = np.asarray(beat_ecg[test_idx], dtype=np.int32)
        test_rec_ids, test_rec_scores = aggregate_to_records(test_scores_beat, test_ecg, agg=agg)
        test_rec_ids2, test_rec_y = record_labels_from_beats(np.asarray(beat_y[test_idx], dtype=np.uint8), test_ecg)
        assert np.array_equal(test_rec_ids, test_rec_ids2), "TEST record id mismatch."

        test_metrics = compute_metrics(test_rec_y, test_rec_scores, thr=thr)

        out.update({
            "test_rec_ids": test_rec_ids,
            "test_rec_scores": test_rec_scores,
            "test_rec_y": test_rec_y,
            "test_metrics": test_metrics,
        })

    if save_npz_path is not None:
        os.makedirs(os.path.dirname(save_npz_path), exist_ok=True)
        np.savez(
            save_npz_path,
            tags=np.asarray(tags, dtype=object),
            thresholds=thr,
            val_rec_ids=val_rec_ids,
            val_rec_scores=val_rec_scores,
            val_rec_y=val_rec_y,
            val_auc_per_tag=val_metrics["auc_per_tag"],
            val_auc_macro_valid=np.asarray([val_metrics["auc_macro_valid"]], dtype=np.float32),
            val_ap_per_tag=val_metrics["ap_per_tag"],
            val_ap_macro_valid=np.asarray([val_metrics["ap_macro_valid"]], dtype=np.float32),
            val_f1_per_tag=val_metrics["f1_per_tag"],
            val_f1_macro_valid=np.asarray([val_metrics["f1_macro_valid"]], dtype=np.float32),
            val_valid_mask=np.asarray(val_metrics["valid_mask"], dtype=np.uint8),
            val_fmax_single=np.asarray([val_fmax], dtype=np.float32),
            val_fmax_single_thr=np.asarray([val_fmax_thr], dtype=np.float32),
            **({
                "test_rec_ids": out["test_rec_ids"],
                "test_rec_scores": out["test_rec_scores"],
                "test_rec_y": out["test_rec_y"],
                "test_auc_per_tag": out["test_metrics"]["auc_per_tag"],
                "test_auc_macro_valid": np.asarray([out["test_metrics"]["auc_macro_valid"]], dtype=np.float32),
                "test_ap_per_tag": out["test_metrics"]["ap_per_tag"],
                "test_ap_macro_valid": np.asarray([out["test_metrics"]["ap_macro_valid"]], dtype=np.float32),
                "test_f1_per_tag": out["test_metrics"]["f1_per_tag"],
                "test_f1_macro_valid": np.asarray([out["test_metrics"]["f1_macro_valid"]], dtype=np.float32),
                "test_valid_mask": np.asarray(out["test_metrics"]["valid_mask"], dtype=np.uint8),
            } if test_idx is not None else {}),
        )

    return out


def flatten_metrics_for_row(prefix: str, metrics: Dict[str, Any], tags: List[str]) -> Dict[str, Any]:
    row = {
        f"{prefix}_auc_macro_valid": float(metrics["auc_macro_valid"]),
        f"{prefix}_ap_macro_valid": float(metrics["ap_macro_valid"]),
        f"{prefix}_f1_macro_valid": float(metrics["f1_macro_valid"]),
    }
    aucs = metrics["auc_per_tag"]
    aps = metrics["ap_per_tag"]
    f1s = metrics["f1_per_tag"]
    for i, tag in enumerate(tags):
        row[f"{prefix}_auc_{tag}"] = None if np.isnan(aucs[i]) else float(aucs[i])
        row[f"{prefix}_ap_{tag}"] = None if np.isnan(aps[i]) else float(aps[i])
        row[f"{prefix}_f1_{tag}"] = None if np.isnan(f1s[i]) else float(f1s[i])
    return row


def make_macro_markdown_table(df: pd.DataFrame) -> str:
    cols = [
        "variant_display",
        "params_m",
        "best_epoch",
        "best_val_score",
        "val_auc_macro_valid",
        "val_ap_macro_valid",
        "val_f1_macro_valid",
        "test_auc_macro_valid",
        "test_ap_macro_valid",
        "test_f1_macro_valid",
    ]
    return df[cols].to_markdown(index=False)


def train_one_variant(
    variant: str,
    args,
    full_ds: RefinedBeatTwoViewDataset,
    tags: List[str],
    y_full: np.ndarray,
    ecg_id_full: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    eval_train_ref_idx: np.ndarray,
    device: torch.device,
):
    variant_dir = os.path.join(args.out_dir, variant)
    ckpt_dir = os.path.join(variant_dir, "checkpoints")
    eval_dir = os.path.join(variant_dir, "eval")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    print("\n" + "=" * 90)
    print(f"Variant: {variant}  |  {DISPLAY_NAME[variant]}")
    print("=" * 90)

    train_sampler = TagBalancedBatchSampler(
        y_multihot=y_full,
        indices_pool=train_idx,
        tags=tags,
        ecg_id_full=ecg_id_full,
        batch_size=args.batch_size,
        tags_per_batch=args.tags_per_batch,
        samples_per_tag=args.samples_per_tag,
        exclude_tag=(args.exclude_tag.strip() if args.exclude_tag else None),
        always_include_tag=(args.always_include_tag.strip() if args.always_include_tag else None),
        norm_tag="NORM",
        norm_cap_frac=float(args.norm_cap_frac),
        record_pair_frac=float(args.record_pair_frac),
        seed=args.seed,
        drop_last=True,
    )

    train_loader = DataLoader(
        full_ds,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    model = build_model(variant, args).to(device)
    n_params = count_trainable_params(model)
    print(f"Trainable params: {n_params:,} ({n_params / 1e6:.3f} M)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    loss_fn = MultiLabelSupConLossWeighted(
        temperature=args.temperature,
        ignore_index=None,
        p=args.pos_p,
        min_jacc=args.min_jacc,
    )
    rec_loss_fn = RecordSupConLoss(temperature=args.temperature)

    scaler = torch.amp.GradScaler("cuda", enabled=((not args.no_amp) and device.type == "cuda"))

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * max(0, int(args.warmup_epochs))
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=float(args.min_lr_ratio),
    )

    best_score = -1e9
    best_epoch = -1
    best_state = None
    history_rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()

        running_j = 0.0
        running_r = 0.0
        steps = 0
        avg_pos_sum = 0.0
        pct_no_pos_sum = 0.0
        avg_jacc_sum = 0.0

        pbar = tqdm(train_loader, desc=f"{variant} | epoch {epoch}/{args.epochs}", leave=False)
        for x1, x2, y, eid in pbar:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            eid = torch.as_tensor(eid, device=device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=((not args.no_amp) and device.type == "cuda")):
                z1, _ = model(x1)
                z2, _ = model(x2)

                z = torch.cat([z1, z2], dim=0)
                y2 = torch.cat([y, y], dim=0)
                eid2 = torch.cat([eid, eid], dim=0)

                jloss, avg_pos, pct_no_pos, avg_jacc_pos = loss_fn(z, y2, return_stats=True)
                rloss = rec_loss_fn(z, eid2)
                loss = jloss + float(args.lambda_rec) * rloss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_j += float(jloss.item())
            running_r += float(rloss.item())
            steps += 1
            avg_pos_sum += float(avg_pos.item())
            pct_no_pos_sum += float(pct_no_pos.item())
            avg_jacc_sum += float(avg_jacc_pos.item())

            lr_now = optimizer.param_groups[0]["lr"]
            pbar.set_postfix(
                loss=f"{float(loss.item()):.4f}",
                j=f"{(running_j/max(1,steps)):.4f}",
                r=f"{(running_r/max(1,steps)):.4f}",
                pos=f"{(avg_pos_sum/max(1,steps)):.1f}",
                noPos=f"{(pct_no_pos_sum/max(1,steps))*100:.1f}%",
                jpos=f"{(avg_jacc_sum/max(1,steps)):.2f}",
                lr=f"{lr_now:.2e}",
            )

        train_jloss = running_j / max(1, steps)
        train_rloss = running_r / max(1, steps)
        dt = time.time() - t0

        val_score = None
        val_auc = None
        val_ap = None
        val_f1 = None
        val_fmax = None

        if (epoch % int(args.eval_every)) == 0:
            model.eval()
            with torch.no_grad():
                res = evaluate_retrieval(
                    model=model,
                    refined_prefix=args.refined_prefix,
                    train_ref_idx=eval_train_ref_idx,
                    val_idx=val_idx,
                    test_idx=None,
                    tags=tags,
                    device=device,
                    batch_size=args.eval_batch_size,
                    num_workers=args.num_workers,
                    amp=(not args.no_amp),
                    hnsw_m=args.hnsw_m,
                    ef_construction=args.ef_construction,
                    ef_search=args.ef_search,
                    k=args.k,
                    weight_mode=args.weight_mode,
                    softmax_temp=args.softmax_temp,
                    agg=args.agg,
                    force_l2_normalize=args.force_l2_normalize,
                    copy_x=args.copy_x,
                    save_npz_path=None,
                )

            val_auc = float(res["val_metrics"]["auc_macro_valid"])
            val_ap = float(res["val_metrics"]["ap_macro_valid"])
            val_f1 = float(res["val_metrics"]["f1_macro_valid"])
            val_fmax = float(res["val_fmax_single"])

            if args.score_key == "val_f1_macro_valid":
                val_score = val_f1
            elif args.score_key == "val_auc_macro_valid":
                val_score = val_auc
            elif args.score_key == "val_ap_macro_valid":
                val_score = val_ap
            elif args.score_key == "val_fmax_single":
                val_score = val_fmax
            else:
                raise ValueError(f"Unsupported score_key: {args.score_key}")

            print(
                f"[{variant}] epoch={epoch:03d} "
                f"train_j={train_jloss:.4f} train_r={train_rloss:.4f} "
                f"val_auc={val_auc:.4f} val_ap={val_ap:.4f} val_f1={val_f1:.4f} val_fmax={val_fmax:.4f} "
                f"score({args.score_key})={val_score:.4f}"
            )

            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                torch.save(
                    {
                        "variant": variant,
                        "epoch": int(epoch),
                        "best_score": float(best_score),
                        "model_state": best_state,
                        "args": json_safe(vars(args)),
                    },
                    os.path.join(ckpt_dir, "best.pt"),
                )
                print(f"[{variant}] new BEST at epoch {epoch}: {best_score:.4f}")

        history_rows.append({
            "variant": variant,
            "epoch": epoch,
            "train_jloss": train_jloss,
            "train_rloss": train_rloss,
            "avg_pos_weight": avg_pos_sum / max(1, steps),
            "pct_no_pos": pct_no_pos_sum / max(1, steps),
            "avg_jacc_pos": avg_jacc_sum / max(1, steps),
            "seconds": dt,
            "val_score": val_score,
            "val_auc_macro_valid": val_auc,
            "val_ap_macro_valid": val_ap,
            "val_f1_macro_valid": val_f1,
            "val_fmax_single": val_fmax,
            "lr_last": optimizer.param_groups[0]["lr"],
        })

        pd.DataFrame(history_rows).to_csv(os.path.join(variant_dir, "history.csv"), index=False)

    if best_state is None:
        raise RuntimeError(f"No best checkpoint was selected for variant {variant}.")

    model.load_state_dict(best_state, strict=True)
    model.eval()

    final_npz = os.path.join(eval_dir, "best_retrieval_eval.npz")
    with torch.no_grad():
        final_res = evaluate_retrieval(
            model=model,
            refined_prefix=args.refined_prefix,
            train_ref_idx=eval_train_ref_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            tags=tags,
            device=device,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            amp=(not args.no_amp),
            hnsw_m=args.hnsw_m,
            ef_construction=args.ef_construction,
            ef_search=args.ef_search,
            k=args.k,
            weight_mode=args.weight_mode,
            softmax_temp=args.softmax_temp,
            agg=args.agg,
            force_l2_normalize=args.force_l2_normalize,
            copy_x=args.copy_x,
            save_npz_path=final_npz,
        )

    result = {
        "variant": variant,
        "variant_display": DISPLAY_NAME[variant],
        "params": int(n_params),
        "params_m": float(n_params / 1e6),
        "best_epoch": int(best_epoch),
        "best_val_score": float(best_score),
        "history_csv": os.path.join(variant_dir, "history.csv"),
        "best_ckpt": os.path.join(ckpt_dir, "best.pt"),
        "final_eval_npz": final_npz,
        "val_fmax_single": float(final_res["val_fmax_single"]),
        "val_fmax_single_thr": float(final_res["val_fmax_single_thr"]),
        "val_metrics": final_res["val_metrics"],
        "test_metrics": final_res["test_metrics"],
    }

    save_json(os.path.join(variant_dir, "result.json"), result)
    print(
        f"[{variant}] final test AUC={result['test_metrics']['auc_macro_valid']:.4f} "
        f"AP={result['test_metrics']['ap_macro_valid']:.4f} "
        f"F1={result['test_metrics']['f1_macro_valid']:.4f}"
    )

    return result


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--refined-prefix", type=str, required=True)
    ap.add_argument("--ptbxl-database-csv", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="runs/encoder_ablations_focused")

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--tags-per-batch", type=int, default=3)
    ap.add_argument("--samples-per-tag", type=int, default=32)

    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-2)

    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--emb-dim", type=int, default=128)

    ap.add_argument("--model-widths", type=str, default="128,192,256")
    ap.add_argument("--lstm-hidden", type=int, default=192)
    ap.add_argument("--lstm-layers", type=int, default=2)
    ap.add_argument("--p-drop", type=float, default=0.15)
    ap.add_argument("--in-ch-per-lead", type=int, default=6)

    ap.add_argument("--norm", type=str, default="group")
    ap.add_argument("--act", type=str, default="silu")
    ap.add_argument("--se-ratio", type=float, default=0.25)
    ap.add_argument("--kernel-size", type=int, default=9)
    ap.add_argument("--tf-layers", type=int, default=2)
    ap.add_argument("--tf-heads", type=int, default=4)
    ap.add_argument("--tf-ff-mult", type=float, default=4.0)
    ap.add_argument("--pool-heads", type=int, default=4)
    ap.add_argument("--proj-hidden", type=int, default=512)

    ap.add_argument("--pos-p", type=float, default=2.0)
    ap.add_argument("--min-jacc", type=float, default=0.10)
    ap.add_argument("--lambda-rec", type=float, default=0.0)
    ap.add_argument("--record-pair-frac", type=float, default=0.0)
    ap.add_argument("--always-include-tag", type=str, default="HYP")
    ap.add_argument("--norm-cap-frac", type=float, default=0.35)
    ap.add_argument("--exclude-tag", type=str, default="")

    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)

    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument(
        "--score-key",
        type=str,
        default="val_f1_macro_valid",
        choices=["val_f1_macro_valid", "val_auc_macro_valid", "val_ap_macro_valid", "val_fmax_single"],
    )
    ap.add_argument("--eval-max-train-beats", type=int, default=150000)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--k", type=int, default=75)
    ap.add_argument("--weight-mode", type=str, default="softmax", choices=["softmax", "uniform", "relu"])
    ap.add_argument("--softmax-temp", type=float, default=0.1)
    ap.add_argument("--agg", type=str, default="mean", choices=["mean", "max", "top20"])
    ap.add_argument("--hnsw-m", type=int, default=32)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef-search", type=int, default=256)
    ap.add_argument("--force-l2-normalize", action="store_true")
    ap.add_argument("--copy-x", action="store_true")

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-copy-numpy", action="store_true")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    save_json(os.path.join(args.out_dir, "args.json"), vars(args))

    if args.batch_size != args.tags_per_batch * args.samples_per_tag:
        raise ValueError("Require batch_size == tags_per_batch * samples_per_tag.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    aug = ECGTwoViewAugment(AugConfig())
    full_ds = RefinedBeatTwoViewDataset(
        args.refined_prefix,
        aug=aug,
        copy_numpy=(not args.no_copy_numpy),
    )
    tags = full_ds.tags

    train_idx, val_idx, test_idx = make_split_indices(args.refined_prefix, args.ptbxl_database_csv)
    y_full = np.load(f"{args.refined_prefix}_y.npy", mmap_mode="r")
    ecg_id_full = np.load(f"{args.refined_prefix}_ecg_id.npy", mmap_mode="r")
    eval_train_ref_idx = subsample_indices(train_idx, args.eval_max_train_beats, args.seed)

    print(f"Device: {device}")
    print(f"Variants: {VARIANTS}")
    print(f"Beats: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    print(f"Train reference beats for retrieval eval: {len(eval_train_ref_idx)}")

    all_results = []
    for variant in VARIANTS:
        result = train_one_variant(
            variant=variant,
            args=args,
            full_ds=full_ds,
            tags=tags,
            y_full=y_full,
            ecg_id_full=ecg_id_full,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            eval_train_ref_idx=eval_train_ref_idx,
            device=device,
        )

        row = {
            "variant": result["variant"],
            "variant_display": result["variant_display"],
            "params": result["params"],
            "params_m": result["params_m"],
            "best_epoch": result["best_epoch"],
            "best_val_score": result["best_val_score"],
            "val_fmax_single": result["val_fmax_single"],
            "val_fmax_single_thr": result["val_fmax_single_thr"],
            "history_csv": result["history_csv"],
            "best_ckpt": result["best_ckpt"],
            "final_eval_npz": result["final_eval_npz"],
        }
        row.update(flatten_metrics_for_row("val", result["val_metrics"], tags))
        row.update(flatten_metrics_for_row("test", result["test_metrics"], tags))
        all_results.append(row)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(all_results)
    df = df.sort_values(by=["test_f1_macro_valid", "test_auc_macro_valid"], ascending=[False, False]).reset_index(drop=True)

    csv_path = os.path.join(args.out_dir, "ablation_report.csv")
    json_path = os.path.join(args.out_dir, "ablation_report.json")
    md_path = os.path.join(args.out_dir, "ablation_report_macro.md")

    df.to_csv(csv_path, index=False)
    save_json(json_path, df.to_dict(orient="records"))
    with open(md_path, "w") as f:
        f.write(make_macro_markdown_table(df) + "\n")

    print("\n" + "=" * 90)
    print("Unified macro report")
    print("=" * 90)
    print(make_macro_markdown_table(df))
    print(f"\nSaved CSV : {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved MD  : {md_path}")


if __name__ == "__main__":
    main()

# python run_encoder_ablations.py \
#   --refined-prefix datasets/ptbxl_ecg_windows_1536_500hz_12lead_v2stack \
#   --ptbxl-database-csv "$ECG_DATA_ROOT"/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv \
#   --out-dir runs/encoder_ablations_focused \
#   --epochs 10 \
#   --batch-size 320 \
#   --tags-per-batch 5 \
#   --samples-per-tag 64 \
#   --lr 2e-4 \
#   --wd 1e-2 \
#   --temperature 0.1 \
#   --emb-dim 128 \
#   --model-widths 128,192,256 \
#   --lstm-hidden 192 \
#   --lstm-layers 2 \
#   --p-drop 0.15 \
#   --score-key val_f1_macro_valid \
#   --eval-max-train-beats 150000 \
#   --k 75 \
#   --weight-mode softmax \
#   --softmax-temp 0.1 \
#   --agg mean \
#   --hnsw-m 32 \
#   --ef-construction 200 \
#   --ef-search 256 \
#   --copy-x
