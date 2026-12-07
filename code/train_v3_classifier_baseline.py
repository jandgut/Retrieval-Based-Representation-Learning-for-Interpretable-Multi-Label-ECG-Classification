#!/usr/bin/env python3
# train_v3_classifier_baseline.py
#
# V3-like classifier baseline for PTB-XL refined beat dataset.
#
# Trains a discriminative multi-label classifier instead of a retrieval model.
# Uses:
#   - Inception stem
#   - residual conv blocks + SE + dilated context
#   - BiLSTM
#   - Transformer encoder
#   - multi-head attention pooling
#   - classifier head
#
# Evaluation:
#   - beat-level logits -> sigmoid probabilities
#   - aggregate beat probabilities to record level
#   - tune per-class thresholds on validation set (max F1)
#   - report AUC / AP / F1 on val and test
#
# Outputs:
#   - best.pt
#   - history.csv
#   - classifier_report.csv
#   - classifier_report.json
#   - classifier_report_macro.md
#
# Example:
# python train_v3_classifier_baseline.py \
#   --refined-prefix datasets/ptbxl_ecg_windows_1536_500hz_12lead_v2stack \
#   --ptbxl-database-csv "$ECG_DATA_ROOT"/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv \
#   --out-dir runs/v3_classifier_baseline \
#   --epochs 10 \
#   --batch-size 96 \
#   --lr 2e-4 \
#   --wd 1e-2 \
#   --copy-x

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


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------
class RefinedBeatDataset(Dataset):
    """
    Returns one beat and its inherited multi-label target:
      x: (12, C, 256)
      y: (K,)
      ecg_id: int
    """
    def __init__(self, prefix: str, indices: np.ndarray, transform=None, copy_numpy: bool = True):
        super().__init__()
        self.X = np.load(f"{prefix}_X.npy", mmap_mode="r")
        self.y = np.load(f"{prefix}_y.npy", mmap_mode="r")
        self.ecg_id = np.load(f"{prefix}_ecg_id.npy", mmap_mode="r")
        self.tags = np.load(f"{prefix}_tags.npy", allow_pickle=True).tolist()
        self.indices = indices.astype(np.int64)
        self.transform = transform
        self.copy_numpy = bool(copy_numpy)

    def __len__(self):
        return self.indices.shape[0]

    def __getitem__(self, i: int):
        idx = int(self.indices[i])

        if self.copy_numpy:
            x = torch.from_numpy(np.array(self.X[idx], dtype=np.float32, copy=True))
            y = torch.from_numpy(np.array(self.y[idx], dtype=np.float32, copy=True))
        else:
            x = torch.from_numpy(np.asarray(self.X[idx], dtype=np.float32))
            y = torch.from_numpy(np.asarray(self.y[idx], dtype=np.float32))

        if self.transform is not None:
            x = self.transform(x)

        eid = int(self.ecg_id[idx])
        return x, y, eid


# ---------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# Optional tag-balanced sampler
# ---------------------------------------------------------------------
class TagBalancedBatchSampler(Sampler[List[int]]):
    """
    Reuses the same general idea as your retrieval training:
    - choose a few tags per batch
    - draw beats from those tags
    - optionally cap NORM dominance
    """
    def __init__(
        self,
        y_multihot: np.ndarray,
        indices_pool: np.ndarray,
        tags: List[str],
        batch_size: int,
        tags_per_batch: int = 3,
        samples_per_tag: int = 32,
        exclude_tag: Optional[str] = None,
        always_include_tag: Optional[str] = "HYP",
        norm_tag: str = "NORM",
        norm_cap_frac: float = 0.35,
        seed: int = 0,
    ):
        self.y_full = y_multihot
        self.pool = indices_pool.astype(np.int64)
        self.tags = tags
        self.batch_size = int(batch_size)
        self.tags_per_batch = int(tags_per_batch)
        self.samples_per_tag = int(samples_per_tag)
        self.exclude_tag = exclude_tag
        self.always_include_tag = always_include_tag
        self.norm_tag = str(norm_tag)
        self.norm_cap_frac = float(norm_cap_frac)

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
            self.non_norm_pool = [int(idx) for idx in self.pool if self.y_full[idx][self.norm_tid] == 0]
        else:
            self.non_norm_pool = [int(i) for i in self.pool.tolist()]

        if len(self.non_norm_pool) == 0:
            self.non_norm_pool = [int(i) for i in self.pool.tolist()]

        self._num_batches = max(1, len(self.pool) // self.batch_size)

    def __len__(self):
        return self._num_batches

    def _count_norm(self, batch: List[int]) -> int:
        if self.norm_tid is None:
            return 0
        return sum(int(self.y_full[idx][self.norm_tid] == 1) for idx in batch)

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

            yield batch


# ---------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# V3-like classifier
# ---------------------------------------------------------------------
class ECGV3Classifier(nn.Module):
    """
    V3-like classifier:
      input -> inception stem -> SE residual conv trunk -> BiLSTM -> Transformer
      -> multi-head attention pooling -> classifier head
    """
    def __init__(
        self,
        num_classes: int,
        in_leads: int = 12,
        in_ch_per_lead: int = 6,
        seq_len: int = 256,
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
        cls_hidden: int = 512,
    ):
        super().__init__()
        self.in_leads = int(in_leads)
        self.in_ch_per_lead = int(in_ch_per_lead)
        self.seq_len = int(seq_len)
        self.in_channels = self.in_leads * self.in_ch_per_lead
        self.num_classes = int(num_classes)
        self.dropout = float(p_drop)

        conv_widths = tuple(int(x) for x in conv_widths)
        if len(conv_widths) == 0:
            raise ValueError("conv_widths must be non-empty.")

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

        self.bilstm = nn.LSTM(
            input_size=self.conv_out_ch,
            hidden_size=int(lstm_hidden),
            num_layers=int(lstm_layers),
            dropout=self.dropout if int(lstm_layers) > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.seq_dim = 2 * int(lstm_hidden)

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

        self.pool = MHAttnPool1D(self.seq_dim, num_heads=int(pool_heads), dropout=self.dropout)

        self.classifier = nn.Sequential(
            nn.Linear(self.seq_dim, int(cls_hidden)),
            nn.SiLU(inplace=True),
            nn.Dropout(self.dropout) if self.dropout > 0 else nn.Identity(),
            nn.Linear(int(cls_hidden), self.num_classes),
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

        feat_seq, _ = self.bilstm(h)
        feat_seq = self.transformer(feat_seq)

        pooled = self.pool(feat_seq)
        logits = self.classifier(pooled)
        return logits, feat_seq


# ---------------------------------------------------------------------
# Metrics and aggregation
# ---------------------------------------------------------------------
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
        "model",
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


# ---------------------------------------------------------------------
# Eval helpers
# ---------------------------------------------------------------------
@torch.inference_mode()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool = True,
):
    all_probs = []
    all_y = []
    all_eid = []

    model.eval()
    for x, y, eid in tqdm(loader, desc="Predict", leave=False):
        x = x.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
            logits, _ = model(x)
            probs = torch.sigmoid(logits)

        all_probs.append(probs.detach().float().cpu().numpy())
        all_y.append(y.detach().cpu().numpy().astype(np.uint8))
        all_eid.append(np.asarray(eid, dtype=np.int32))

    probs = np.concatenate(all_probs, axis=0)
    y = np.concatenate(all_y, axis=0)
    eid = np.concatenate(all_eid, axis=0)
    return probs, y, eid


def evaluate_classifier(
    model: nn.Module,
    val_loader: DataLoader,
    test_loader: DataLoader,
    tags: List[str],
    device: torch.device,
    agg: str,
    amp: bool,
):
    val_probs_beat, val_y_beat, val_eid = predict_loader(model, val_loader, device, amp=amp)
    test_probs_beat, test_y_beat, test_eid = predict_loader(model, test_loader, device, amp=amp)

    val_rec_ids, val_rec_scores = aggregate_to_records(val_probs_beat, val_eid, agg=agg)
    val_rec_ids2, val_rec_y = record_labels_from_beats(val_y_beat, val_eid)
    assert np.array_equal(val_rec_ids, val_rec_ids2), "VAL record id mismatch."

    test_rec_ids, test_rec_scores = aggregate_to_records(test_probs_beat, test_eid, agg=agg)
    test_rec_ids2, test_rec_y = record_labels_from_beats(test_y_beat, test_eid)
    assert np.array_equal(test_rec_ids, test_rec_ids2), "TEST record id mismatch."

    thr = tune_thresholds_max_f1(val_rec_y, val_rec_scores, n_grid=200)

    val_metrics = compute_metrics(val_rec_y, val_rec_scores, thr=thr)
    test_metrics = compute_metrics(test_rec_y, test_rec_scores, thr=thr)
    val_fmax, val_fmax_thr = fmax_single_threshold_macro(val_rec_y, val_rec_scores, n_grid=250)

    return {
        "thresholds": thr,
        "val_rec_ids": val_rec_ids,
        "val_rec_scores": val_rec_scores,
        "val_rec_y": val_rec_y,
        "test_rec_ids": test_rec_ids,
        "test_rec_scores": test_rec_scores,
        "test_rec_y": test_rec_y,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_fmax_single": float(val_fmax),
        "val_fmax_single_thr": float(val_fmax_thr),
    }


def compute_pos_weight_from_train_beats(y_train: np.ndarray) -> np.ndarray:
    pos = y_train.sum(axis=0).astype(np.float64)
    neg = y_train.shape[0] - pos
    pos_weight = neg / np.clip(pos, 1.0, None)
    return pos_weight.astype(np.float32)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--refined-prefix", type=str, required=True)
    ap.add_argument("--ptbxl-database-csv", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="runs/v3_classifier_baseline")

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--eval-batch-size", type=int, default=256)

    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-2)

    ap.add_argument("--emb-dim-unused", type=int, default=128,
                    help="Unused placeholder, kept only for CLI consistency with other scripts.")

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
    ap.add_argument("--cls-hidden", type=int, default=512)

    ap.add_argument("--use-aug", action="store_true",
                    help="Apply training augmentations using ECGTwoViewAugment(AugConfig()).")
    ap.add_argument("--use-balanced-sampler", action="store_true",
                    help="Use tag-balanced batch sampler instead of plain shuffle.")
    ap.add_argument("--tags-per-batch", type=int, default=3)
    ap.add_argument("--samples-per-tag", type=int, default=32)
    ap.add_argument("--always-include-tag", type=str, default="HYP")
    ap.add_argument("--norm-cap-frac", type=float, default=0.35)
    ap.add_argument("--exclude-tag", type=str, default="")

    ap.add_argument("--use-pos-weight", action="store_true",
                    help="Use BCEWithLogitsLoss(pos_weight=neg/pos) computed from train beats.")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="Optional target smoothing in [0, 0.5).")

    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)

    ap.add_argument(
        "--score-key",
        type=str,
        default="val_f1_macro_valid",
        choices=["val_f1_macro_valid", "val_auc_macro_valid", "val_ap_macro_valid", "val_fmax_single"],
    )
    ap.add_argument("--agg", type=str, default="mean", choices=["mean", "max", "top20"])

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-copy-numpy", action="store_true")
    ap.add_argument("--copy-x", action="store_true",
                    help="Unused placeholder for CLI consistency with other scripts.")

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    save_json(os.path.join(args.out_dir, "args.json"), vars(args))

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not args.no_amp)

    train_idx, val_idx, test_idx = make_split_indices(args.refined_prefix, args.ptbxl_database_csv)

    train_transform = ECGTwoViewAugment(AugConfig()) if args.use_aug else None
    copy_numpy = (not args.no_copy_numpy)

    train_ds = RefinedBeatDataset(
        args.refined_prefix,
        indices=train_idx,
        transform=train_transform,
        copy_numpy=copy_numpy,
    )
    val_ds = RefinedBeatDataset(
        args.refined_prefix,
        indices=val_idx,
        transform=None,
        copy_numpy=copy_numpy,
    )
    test_ds = RefinedBeatDataset(
        args.refined_prefix,
        indices=test_idx,
        transform=None,
        copy_numpy=copy_numpy,
    )

    tags = train_ds.tags
    num_classes = len(tags)

    y_full = np.load(f"{args.refined_prefix}_y.npy", mmap_mode="r")

    if args.use_balanced_sampler:
        if args.batch_size != args.tags_per_batch * args.samples_per_tag:
            raise ValueError("For balanced sampler require batch_size == tags_per_batch * samples_per_tag.")

        train_sampler = TagBalancedBatchSampler(
            y_multihot=y_full,
            indices_pool=train_idx,
            tags=tags,
            batch_size=args.batch_size,
            tags_per_batch=args.tags_per_batch,
            samples_per_tag=args.samples_per_tag,
            exclude_tag=(args.exclude_tag.strip() if args.exclude_tag else None),
            always_include_tag=(args.always_include_tag.strip() if args.always_include_tag else None),
            norm_tag="NORM",
            norm_cap_frac=float(args.norm_cap_frac),
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    model = ECGV3Classifier(
        num_classes=num_classes,
        in_leads=12,
        in_ch_per_lead=int(args.in_ch_per_lead),
        seq_len=256,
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
        cls_hidden=int(args.cls_hidden),
    ).to(device)

    n_params = count_trainable_params(model)
    print(f"Device: {device}")
    print(f"Beats: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    print(f"Classes: {num_classes} -> {tags}")
    print(f"Trainable params: {n_params:,} ({n_params / 1e6:.3f} M)")

    if args.use_pos_weight:
        y_train = np.asarray(y_full[train_idx], dtype=np.uint8)
        pos_weight_np = compute_pos_weight_from_train_beats(y_train)
        pos_weight = torch.tensor(pos_weight_np, dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        print("Using BCEWithLogitsLoss with pos_weight.")
    else:
        criterion = nn.BCEWithLogitsLoss()
        print("Using BCEWithLogitsLoss without pos_weight.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * max(0, int(args.warmup_epochs))
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=float(args.min_lr_ratio),
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(amp and device.type == "cuda"))

    best_score = -1e9
    best_epoch = -1
    best_state = None
    history_rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for x, y, _eid in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if args.label_smoothing > 0:
                eps = float(args.label_smoothing)
                y = y * (1.0 - eps) + 0.5 * eps

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
                logits, _ = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item())
            steps += 1

            pbar.set_postfix(
                loss=f"{(running_loss / max(1, steps)):.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

        train_loss = running_loss / max(1, steps)
        dt = time.time() - t0

        model.eval()
        with torch.no_grad():
            eval_res = evaluate_classifier(
                model=model,
                val_loader=val_loader,
                test_loader=test_loader,
                tags=tags,
                device=device,
                agg=args.agg,
                amp=amp,
            )

        val_auc = float(eval_res["val_metrics"]["auc_macro_valid"])
        val_ap = float(eval_res["val_metrics"]["ap_macro_valid"])
        val_f1 = float(eval_res["val_metrics"]["f1_macro_valid"])
        val_fmax = float(eval_res["val_fmax_single"])

        test_auc = float(eval_res["test_metrics"]["auc_macro_valid"])
        test_ap = float(eval_res["test_metrics"]["ap_macro_valid"])
        test_f1 = float(eval_res["test_metrics"]["f1_macro_valid"])

        if args.score_key == "val_f1_macro_valid":
            score = val_f1
        elif args.score_key == "val_auc_macro_valid":
            score = val_auc
        elif args.score_key == "val_ap_macro_valid":
            score = val_ap
        elif args.score_key == "val_fmax_single":
            score = val_fmax
        else:
            raise ValueError(f"Unsupported score_key: {args.score_key}")

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} "
            f"val_auc={val_auc:.4f} val_ap={val_ap:.4f} val_f1={val_f1:.4f} val_fmax={val_fmax:.4f} "
            f"test_auc={test_auc:.4f} test_ap={test_ap:.4f} test_f1={test_f1:.4f} "
            f"score({args.score_key})={score:.4f} "
            f"time={dt:.1f}s"
        )

        history_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auc_macro_valid": val_auc,
            "val_ap_macro_valid": val_ap,
            "val_f1_macro_valid": val_f1,
            "val_fmax_single": val_fmax,
            "test_auc_macro_valid": test_auc,
            "test_ap_macro_valid": test_ap,
            "test_f1_macro_valid": test_f1,
            "score": score,
            "seconds": dt,
            "lr_last": optimizer.param_groups[0]["lr"],
        })
        pd.DataFrame(history_rows).to_csv(os.path.join(args.out_dir, "history.csv"), index=False)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "epoch": int(epoch),
                    "best_score": float(best_score),
                    "model_state": best_state,
                    "args": json_safe(vars(args)),
                    "tags": tags,
                },
                os.path.join(args.out_dir, "best.pt"),
            )
            print(f"New BEST at epoch {epoch}: {best_score:.4f}")

    if best_state is None:
        raise RuntimeError("No best checkpoint was selected.")

    model.load_state_dict(best_state, strict=True)
    model.eval()

    with torch.no_grad():
        final_res = evaluate_classifier(
            model=model,
            val_loader=val_loader,
            test_loader=test_loader,
            tags=tags,
            device=device,
            agg=args.agg,
            amp=amp,
        )

    row = {
        "model": "V3-like classifier baseline",
        "params": int(n_params),
        "params_m": float(n_params / 1e6),
        "best_epoch": int(best_epoch),
        "best_val_score": float(best_score),
        "val_fmax_single": float(final_res["val_fmax_single"]),
        "val_fmax_single_thr": float(final_res["val_fmax_single_thr"]),
    }
    row.update(flatten_metrics_for_row("val", final_res["val_metrics"], tags))
    row.update(flatten_metrics_for_row("test", final_res["test_metrics"], tags))

    report_df = pd.DataFrame([row])

    csv_path = os.path.join(args.out_dir, "classifier_report.csv")
    json_path = os.path.join(args.out_dir, "classifier_report.json")
    md_path = os.path.join(args.out_dir, "classifier_report_macro.md")
    npz_path = os.path.join(args.out_dir, "classifier_eval_outputs.npz")

    report_df.to_csv(csv_path, index=False)
    save_json(json_path, [row])
    with open(md_path, "w") as f:
        f.write(make_macro_markdown_table(report_df) + "\n")

    np.savez(
        npz_path,
        tags=np.asarray(tags, dtype=object),
        thresholds=final_res["thresholds"],
        val_rec_ids=final_res["val_rec_ids"],
        val_rec_scores=final_res["val_rec_scores"],
        val_rec_y=final_res["val_rec_y"],
        test_rec_ids=final_res["test_rec_ids"],
        test_rec_scores=final_res["test_rec_scores"],
        test_rec_y=final_res["test_rec_y"],
        val_auc_per_tag=final_res["val_metrics"]["auc_per_tag"],
        val_auc_macro_valid=np.asarray([final_res["val_metrics"]["auc_macro_valid"]], dtype=np.float32),
        val_ap_per_tag=final_res["val_metrics"]["ap_per_tag"],
        val_ap_macro_valid=np.asarray([final_res["val_metrics"]["ap_macro_valid"]], dtype=np.float32),
        val_f1_per_tag=final_res["val_metrics"]["f1_per_tag"],
        val_f1_macro_valid=np.asarray([final_res["val_metrics"]["f1_macro_valid"]], dtype=np.float32),
        test_auc_per_tag=final_res["test_metrics"]["auc_per_tag"],
        test_auc_macro_valid=np.asarray([final_res["test_metrics"]["auc_macro_valid"]], dtype=np.float32),
        test_ap_per_tag=final_res["test_metrics"]["ap_per_tag"],
        test_ap_macro_valid=np.asarray([final_res["test_metrics"]["ap_macro_valid"]], dtype=np.float32),
        test_f1_per_tag=final_res["test_metrics"]["f1_per_tag"],
        test_f1_macro_valid=np.asarray([final_res["test_metrics"]["f1_macro_valid"]], dtype=np.float32),
    )

    print("\n" + "=" * 90)
    print("Final classifier baseline report")
    print("=" * 90)
    print(make_macro_markdown_table(report_df))
    print("\nPer-class TEST AUC:", np.round(final_res["test_metrics"]["auc_per_tag"], 4))
    print("Per-class TEST AP :", np.round(final_res["test_metrics"]["ap_per_tag"], 4))
    print("Per-class TEST F1 :", np.round(final_res["test_metrics"]["f1_per_tag"], 4))
    print("Thresholds        :", np.round(final_res["thresholds"], 4))
    print(f"\nSaved CSV : {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved MD  : {md_path}")
    print(f"Saved NPZ : {npz_path}")


if __name__ == "__main__":
    main()
