#!/usr/bin/env python3
# train_embedder_supcon_2view_eval.py
#
# Integrated changes (HYP-focused, minimal disruption) + record-consistency:
# 1) Roll back to original Jaccard SupCon loss (kept anchor_ok fix).
# 2) Sampler always includes HYP among chosen tags (when possible).
# 3) Cap NORM dominance per batch (without removing it entirely).
# 4) NEW: Add record-level SupCon term using ecg_id positives (aligns training with record-level eval).
# 5) NEW: Ensure record positives exist by pairing some samples with another beat from same ecg_id inside batch.
#
# Notes:
# - The primary loss used for prints returns 4 values: (loss, avg_pos/anchor, no_pos%, avg_jacc_pos).
# - Total loss = jaccard_supcon + lambda_rec * record_supcon
# - Eval call is kept unchanged (your retrieval params are optimal).

import os
import time
import json
import argparse
import random
from typing import List, Dict, Tuple, Optional, Any

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler

from utils.embedding_model import ConvBiLSTMEmbedderV2, ECGConvBiLSTMEmbedderV3
from utils.augmentations import ECGTwoViewAugment, AugConfig

from eval_faiss_hnsw import evaluate_one_model


# ----------------------------
# helpers
# ----------------------------
def _json_safe(x: Any):
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    return x


def dump_args_json(out_dir: str, args: argparse.Namespace):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "args.json")
    with open(path, "w") as f:
        json.dump(_json_safe(vars(args)), f, indent=2, sort_keys=True)
    print(f"Saved args: {path}")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    cfg_dict: dict,
    model_kwargs: dict,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "config": _json_safe(cfg_dict),
            "model_kwargs": _json_safe(model_kwargs),
        },
        path,
    )


# ----------------------------
# Dataset (FULL dataset, global indexing) + 2-view augmentation
# ----------------------------
class RefinedBeatTwoViewDataset(Dataset):
    """
    Reads refined dataset and returns (x1, x2, y, ecg_id).
    Use copy_numpy=True to silence non-writable memmap warnings.
    """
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


# ----------------------------
# Loss: original Jaccard SupCon + anchor_ok fix
# ----------------------------
class MultiLabelSupConLossWeighted(nn.Module):
    """
    Weighted multi-label SupCon using Jaccard weights:
      w_ij = jaccard(y_i, y_j) ** p
    optionally clamp small weights to 0 via min_jacc.

    Returns (loss) or (loss, avg_pos_weight, pct_no_pos, avg_jacc_pos) when return_stats=True
    """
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

        # anchor eligibility after ignoring a label (e.g. NORM)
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

        # avg_pos_weight: average total positive weight per anchor (over all anchors)
        avg_pos_weight = w_sum.mean()

        # pct_no_pos: only among eligible anchors (otherwise NORM-only anchors make this misleading)
        eligible = anchor_ok
        if eligible.any():
            pct_no_pos = ((eligible & (~(w_sum > 0))).float().sum() /
                          eligible.float().sum().clamp_min(1.0))
        else:
            pct_no_pos = torch.zeros((), device=device, dtype=z.dtype)

        # avg_jacc_pos among actual selected positives (w>0)
        denom_pos = (w > 0).float().sum().clamp_min(1.0)
        avg_jacc_pos = (jacc * (w > 0).float()).sum() / denom_pos

        return loss, avg_pos_weight, pct_no_pos, avg_jacc_pos


# ----------------------------
# Record-level SupCon (positives = same ecg_id)
# ----------------------------
class RecordSupConLoss(nn.Module):
    """
    Supervised contrastive loss where positives are samples from the same record (same ecg_id).
    This aligns training with record-level aggregation in evaluation.
    """
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, z: torch.Tensor, ecg_id: torch.Tensor) -> torch.Tensor:
        """
        z: (B,D) assumed L2-normalized or not; we will normalize for safety.
        ecg_id: (B,) int64
        """
        device = z.device
        b = z.shape[0]

        z = F.normalize(z, p=2, dim=1)
        sim = (z @ z.t()) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        eye = torch.eye(b, dtype=torch.bool, device=device)
        exp_sim = torch.exp(sim) * (~eye).float()
        denom = exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12)
        log_prob = sim - torch.log(denom)  # (B,B)

        eid = ecg_id.view(-1, 1)
        pos = (eid == eid.t()) & (~eye)  # (B,B)

        pos_cnt = pos.float().sum(dim=1)
        valid = pos_cnt > 0

        if valid.sum() == 0:
            return torch.zeros((), device=device, dtype=z.dtype)

        loss_per_anchor = -(log_prob * pos.float()).sum(dim=1) / pos_cnt.clamp_min(1.0)
        return loss_per_anchor[valid].mean()


# ----------------------------
# Tag-balanced batch sampler (GLOBAL indices)
# - Always include HYP among chosen tags (if possible)
# - Cap NORM fraction per batch by replacing excess NORM samples
# - NEW: Inject record-pairs so same-ecg_id positives exist for RecordSupConLoss
# ----------------------------
class TagBalancedBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        y_multihot: np.ndarray,
        indices_pool: np.ndarray,
        tags: List[str],
        ecg_id_full: np.ndarray,                    # NEW: full ecg_id array (N,)
        batch_size: int,
        tags_per_batch: int = 3,
        samples_per_tag: int = 32,
        exclude_tag: Optional[str] = None,
        always_include_tag: Optional[str] = "HYP",
        norm_tag: str = "NORM",
        norm_cap_frac: float = 0.35,
        # NEW: record pairing
        record_pair_frac: float = 0.25,             # fraction of batch positions to turn into same-record pairs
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
            "Require batch_size == tags_per_batch*samples_per_tag for this sampler."

        self.rng = random.Random(seed)

        tag_to_i = {t: i for i, t in enumerate(tags)}
        self.tag_to_i = tag_to_i

        valid_tag_ids = list(range(len(tags)))
        if exclude_tag is not None and exclude_tag in tag_to_i:
            ex_id = tag_to_i[exclude_tag]
            valid_tag_ids = [i for i in valid_tag_ids if i != ex_id]

        # indices by tag
        self.by_tag: Dict[int, List[int]] = {tid: [] for tid in valid_tag_ids}
        for idx in self.pool:
            yy = self.y_full[idx]
            for tid in valid_tag_ids:
                if yy[tid] == 1:
                    self.by_tag[tid].append(int(idx))

        self.valid_tag_ids = [tid for tid in valid_tag_ids if len(self.by_tag[tid]) > 0]
        if len(self.valid_tag_ids) == 0:
            raise RuntimeError("No samples for tags in this split.")

        # always-include
        self.always_tid = None
        if self.always_include_tag is not None and self.always_include_tag in tag_to_i:
            tid = tag_to_i[self.always_include_tag]
            if tid in self.valid_tag_ids:
                self.always_tid = tid

        # norm id
        self.norm_tid = tag_to_i.get(self.norm_tag, None)

        # pools for replacing excess NORM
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

        # NEW: build ecg_id -> indices mapping (only within pool, so no split leakage)
        self.ecg_to_indices: Dict[int, List[int]] = {}
        for idx in self.pool:
            eid = int(self.ecg_id_full[idx])
            self.ecg_to_indices.setdefault(eid, []).append(int(idx))

        # filter to records with >=2 beats (usable for pairing)
        self.pairable_records = [eid for eid, inds in self.ecg_to_indices.items() if len(inds) >= 2]

        self._num_batches = max(1, len(self.pool) // self.batch_size)

    def __len__(self):
        return self._num_batches

    def _count_norm(self, batch: List[int]) -> int:
        if self.norm_tid is None:
            return 0
        c = 0
        for idx in batch:
            if self.y_full[idx][self.norm_tid] == 1:
                c += 1
        return c

    def _inject_record_pairs(self, batch: List[int], used: set):
        """
        Replace some positions with another beat from the same ecg_id of an existing batch element,
        creating same-record positives for RecordSupCon.
        """
        if not self.pairable_records:
            return batch

        n_pairs = int(round(self.batch_size * self.record_pair_frac))
        n_pairs = max(0, min(n_pairs, self.batch_size // 2))

        if n_pairs == 0:
            return batch

        # choose anchor positions to pair (unique)
        positions = list(range(self.batch_size))
        self.rng.shuffle(positions)
        positions = positions[:n_pairs]

        for pos in positions:
            anchor_idx = batch[pos]
            eid = int(self.ecg_id_full[anchor_idx])
            cand_list = self.ecg_to_indices.get(eid, None)
            if not cand_list or len(cand_list) < 2:
                continue

            # pick a different index from same record
            repl = self.rng.choice(cand_list)
            tries = 0
            while (repl in used or repl == anchor_idx) and tries < 25:
                repl = self.rng.choice(cand_list)
                tries += 1

            if repl in used or repl == anchor_idx:
                continue

            # replace at a random other position (not pos) to form a pair
            # pick a target position that is not the anchor pos
            tgt_pos = self.rng.randrange(self.batch_size)
            tries2 = 0
            while tgt_pos == pos and tries2 < 10:
                tgt_pos = self.rng.randrange(self.batch_size)
                tries2 += 1
            if tgt_pos == pos:
                continue

            # perform replacement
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

            # cap NORM dominance by replacing excess NORM samples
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

            # NEW: inject record pairs (after norm cap so we don't immediately undo it)
            batch = self._inject_record_pairs(batch, used)

            yield batch


# ----------------------------
# strat_fold splitting
# ----------------------------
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
            raise RuntimeError(f"ecg_id={eid} not found in ptbxl_database.csv fold map. Check paths.")
        folds[i] = f

    all_idx = np.arange(ecg_id.shape[0], dtype=np.int64)
    train_idx = all_idx[np.isin(folds, np.array(train_folds, dtype=np.int16))]
    val_idx = all_idx[np.isin(folds, np.array(val_folds, dtype=np.int16))]
    test_idx = all_idx[np.isin(folds, np.array(test_folds, dtype=np.int16))]
    return train_idx, val_idx, test_idx


# ----------------------------
# LR schedule: warmup + cosine
# ----------------------------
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


# ----------------------------
# main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refined-prefix", type=str, required=True)
    ap.add_argument("--ptbxl-database-csv", type=str, required=True)

    ap.add_argument("--out-dir", type=str, default="runs/embedder_v2stack_supcon_2view_eval")
    ap.add_argument("--epochs", type=int, default=30)

    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--tags-per-batch", type=int, default=3)
    ap.add_argument("--samples-per-tag", type=int, default=32)

    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-2)

    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--emb-dim", type=int, default=128)

    # model shape knobs (so eval can rebuild correctly)
    ap.add_argument("--model", type=str, choices=['v2', 'v3'], default="v2")
    ap.add_argument("--in-ch-per-lead", type=int, default=6,
                help="Channels per lead in refined dataset (6 for v2stack, 10 for v2stack_compl).")
    ap.add_argument("--conv-widths", type=str, default="128,192,256")
    ap.add_argument("--lstm-hidden", type=int, default=192)
    ap.add_argument("--lstm-layers", type=int, default=2)
    ap.add_argument("--p-drop", type=float, default=0.15)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=2)

    ap.add_argument("--no-copy-numpy", action="store_true")

    # loss knobs
    ap.add_argument("--pos-p", type=float, default=2.0)
    ap.add_argument("--min-jacc", type=float, default=0.10)

    # NEW: record-level supcon knobs
    ap.add_argument("--lambda-rec", type=float, default=0,
                    help="Weight for record-level SupCon loss (same ecg_id positives).")
    ap.add_argument("--record-pair-frac", type=float, default=0.0,
                    help="Fraction of batch positions to turn into same-record pairs (ensures positives exist).")

    # scheduler knobs
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)

    # HYP + NORM batch controls
    ap.add_argument("--always-include-tag", type=str, default="HYP",
                    help="Force include this tag among chosen tags in each batch (if available).")
    ap.add_argument("--norm-cap-frac", type=float, default=0.35,
                    help="Maximum fraction of NORM-labeled samples per batch (replace excess with non-NORM).")
    ap.add_argument("--exclude-tag", type=str, default="",
                    help="Optional: exclude a tag entirely from sampling (usually leave empty).")

    # retrieval eval control
    ap.add_argument("--eval-out-dir", type=str, default="runs/faiss_eval_during_train")
    ap.add_argument("--eval-max-train-beats", type=int, default=150000)
    ap.add_argument("--eval-score-key", type=str, default="val_f1_macro_valid",
                    choices=["val_f1_macro_valid", "val_auc_macro", "val_fmax_single"])
    ap.add_argument("--eval-every", type=int, default=1)

    args = ap.parse_args()

    dump_args_json(args.out_dir, args)

    conv_widths = tuple(int(x) for x in args.conv_widths.split(",") if x.strip())
    if len(conv_widths) == 0:
        raise ValueError("--conv-widths must contain at least one int (e.g. 128,192,256)")

    assert args.batch_size == args.tags_per_batch * args.samples_per_tag, \
        "Require batch_size == tags_per_batch*samples_per_tag for this sampler."

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.eval_out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not args.no_amp)

    # 2-view augmentations
    aug = ECGTwoViewAugment(AugConfig())

    # dataset
    copy_numpy = (not args.no_copy_numpy)
    full_ds = RefinedBeatTwoViewDataset(args.refined_prefix, aug=aug, copy_numpy=copy_numpy)
    tags: List[str] = full_ds.tags

    train_idx, val_idx, test_idx = make_split_indices(args.refined_prefix, args.ptbxl_database_csv)
    print(f"Beats: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    y_full = np.load(f"{args.refined_prefix}_y.npy", mmap_mode="r")
    ecg_id_full = np.load(f"{args.refined_prefix}_ecg_id.npy", mmap_mode="r")

    # Keep ignore_index=None for minimal disruption (you can switch back if you want)
    norm_idx = None

    exclude_tag = args.exclude_tag.strip() if isinstance(args.exclude_tag, str) else ""
    exclude_tag = exclude_tag if exclude_tag else None

    train_sampler = TagBalancedBatchSampler(
        y_multihot=y_full,
        indices_pool=train_idx,
        tags=tags,
        ecg_id_full=ecg_id_full,
        batch_size=args.batch_size,
        tags_per_batch=args.tags_per_batch,
        samples_per_tag=args.samples_per_tag,
        exclude_tag=exclude_tag,
        always_include_tag=args.always_include_tag.strip() if args.always_include_tag else None,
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

    # model kwargs stored in checkpoint so eval can rebuild architecture
    model_kwargs = dict(
        in_leads=12,
        in_ch_per_lead=int(args.in_ch_per_lead),
        seq_len=256,
        emb_dim=args.emb_dim,
        conv_widths=conv_widths,
        lstm_hidden=int(args.lstm_hidden),
        lstm_layers=int(args.lstm_layers),
        p_drop=float(args.p_drop),
    )

    if args.model == "v2":
        model = ConvBiLSTMEmbedderV2(**model_kwargs).to(device)
    else:
        model = ECGConvBiLSTMEmbedderV3(**model_kwargs).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    loss_fn = MultiLabelSupConLossWeighted(
        temperature=args.temperature,
        ignore_index=norm_idx,
        p=args.pos_p,
        min_jacc=args.min_jacc,
    )
    rec_loss_fn = RecordSupConLoss(temperature=args.temperature)

    scaler = torch.amp.GradScaler("cuda", enabled=(amp and device.type == "cuda"))

    # scheduler setup (step per optimizer step)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * max(0, int(args.warmup_epochs))
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=float(args.min_lr_ratio),
    )

    cfg_dict = dict(
        refined_prefix=args.refined_prefix,
        ptbxl_database_csv=args.ptbxl_database_csv,
        out_dir=args.out_dir,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        tags_per_batch=int(args.tags_per_batch),
        samples_per_tag=int(args.samples_per_tag),
        lr=float(args.lr),
        wd=float(args.wd),
        temperature=float(args.temperature),
        emb_dim=int(args.emb_dim),
        seed=int(args.seed),
        amp=bool(amp),
        num_workers=int(args.num_workers),
        copy_numpy=bool(copy_numpy),
        pos_p=float(args.pos_p),
        min_jacc=float(args.min_jacc),
        lambda_rec=float(args.lambda_rec),
        record_pair_frac=float(args.record_pair_frac),
        warmup_epochs=int(args.warmup_epochs),
        min_lr_ratio=float(args.min_lr_ratio),
        eval_out_dir=args.eval_out_dir,
        eval_max_train_beats=int(args.eval_max_train_beats),
        eval_score_key=args.eval_score_key,
        eval_every=int(args.eval_every),
        always_include_tag=args.always_include_tag,
        norm_cap_frac=float(args.norm_cap_frac),
        exclude_tag=exclude_tag,
    )

    best_score = -1e9
    best_epoch = -1
    global_step = 0

    print("Training (2-view Jaccard SupCon + RecordSupCon) + retrieval-eval each epoch...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()

        running = 0.0
        running_rec = 0.0
        steps = 0
        avg_pos_sum = 0.0
        pct_no_pos_sum = 0.0
        avg_jacc_sum = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for x1, x2, y, eid in pbar:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            eid = torch.as_tensor(eid, device=device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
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
            global_step += 1

            running += float(jloss.item())
            running_rec += float(rloss.item())
            steps += 1
            avg_pos_sum += float(avg_pos.item())
            pct_no_pos_sum += float(pct_no_pos.item())
            avg_jacc_sum += float(avg_jacc_pos.item())

            lr_now = optimizer.param_groups[0]["lr"]

            pbar.set_postfix(
                loss=f"{float(loss.item()):.4f}",
                j=f"{(running/max(1,steps)):.4f}",
                r=f"{(running_rec/max(1,steps)):.4f}",
                pos=f"{(avg_pos_sum/max(1,steps)):.1f}",
                noPos=f"{(pct_no_pos_sum/max(1,steps))*100:.1f}%",
                jpos=f"{(avg_jacc_sum/max(1,steps)):.2f}",
                lr=f"{lr_now:.2e}",
            )

        train_jloss = running / max(1, steps)
        train_rloss = running_rec / max(1, steps)
        dt = time.time() - t0

        ckpt_epoch = os.path.join(args.out_dir, f"epoch_{epoch:03d}.pt")
        save_checkpoint(ckpt_epoch, model, optimizer, epoch, cfg_dict, model_kwargs)
        save_checkpoint(os.path.join(args.out_dir, "last.pt"), model, optimizer, epoch, cfg_dict, model_kwargs)

        tqdm.write(
            f"Epoch {epoch:03d}/{args.epochs}  jloss={train_jloss:.4f}  rloss={train_rloss:.4f}  "
            f"avg_pos/anchor={avg_pos_sum/max(1,steps):.2f}  "
            f"no_pos={(pct_no_pos_sum/max(1,steps))*100:.2f}%  "
            f"time={dt:.1f}s  saved={os.path.basename(ckpt_epoch)}"
        )

        if (epoch % int(args.eval_every)) == 0:
            model.eval()
            with torch.no_grad():
                res = evaluate_one_model(
                    ckpt_path=ckpt_epoch,
                    refined_prefix=args.refined_prefix,
                    ptbxl_database_csv=args.ptbxl_database_csv,
                    arch=args.model,
                    emb_dim=args.emb_dim,
                    device=device,
                    out_dir=args.eval_out_dir,
                    max_train_beats=args.eval_max_train_beats,
                    seed=args.seed,
                    batch_size=256,
                    num_workers=args.num_workers,
                    amp=amp,
                    hnsw_m=32,
                    ef_construction=200,
                    ef_search=256,
                    k=75,
                    weight_mode="softmax",
                    softmax_temp=0.1,
                    agg="mean",
                    force_l2_normalize=False,
                    return_results=True,
                    score_key=args.eval_score_key,
                    copy_x=True,
                )

            score = float(res["score"])
            tqdm.write(f"  Retrieval score ({res['score_key']}) = {score:.4f} | best so far = {best_score:.4f}")

            if score > best_score:
                best_score = score
                best_epoch = epoch
                save_checkpoint(os.path.join(args.out_dir, "best.pt"), model, optimizer, epoch, cfg_dict, model_kwargs)
                tqdm.write(f"  ↳ New BEST retrieval score={best_score:.4f} at epoch {best_epoch} (saved best.pt)")

    print(f"Done. Best retrieval {args.eval_score_key}: {best_score:.4f} at epoch {best_epoch}")
    print(f"Checkpoints in: {args.out_dir}")
    print(f"Eval outputs in: {args.eval_out_dir}")


if __name__ == "__main__":
    main()
