#!/usr/bin/env python3
# train_embedder_ensemble_supcon_2view_eval.py
#
# Trains an ensemble of embedding models: one model per class (CD, HYP, MI, NORM, STTC).
# CLI can train a single class model or all models sequentially.
#
# Key properties:
# - 2-view augmentation (SimCLR-style) and SupCon-like loss on positives for the chosen class
# - RecordSupCon loss (same ecg_id positives) to align with record-level aggregation in evaluation
# - Tag-balanced/binary-balanced sampler to guarantee positives exist in batches
# - Saves checkpoints with model_kwargs so eval can rebuild architecture correctly
# - Optional FAISS evaluation during training (per-class binary retrieval score), using the eval script's API
#
# Default epochs: 10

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

# We will reuse the FAISS eval entrypoint for optional during-train eval.
# This script must expose evaluate_one_model_binary() (defined in the eval script below).
from eval_faiss_hnsw_ensemble import evaluate_one_model_binary


# ----------------------------
# helpers
# ----------------------------
ENSEMBLE_TAGS = ["CD", "HYP", "MI", "NORM", "STTC"]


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
    Reads refined dataset and returns (x1, x2, y_multihot, ecg_id).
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
# Losses
# ----------------------------
class BinarySupConLoss(nn.Module):
    """
    Supervised contrastive loss for ONE target class.

    - Positives: pairs where both samples have y=1 (for the target class)
    - Anchors: only positive anchors contribute (anchors with y=0 are ignored)
    - Uses 2-view concatenation outside (same as your previous code)

    Returns:
      loss (scalar) OR (loss, pos_per_anchor_avg, pct_pos_anchor_no_pos)
    """
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, z: torch.Tensor, y01: torch.Tensor, return_stats: bool = False):
        """
        z: (B,D)
        y01: (B,) uint8/bool/int, 1 for positives of target class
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

        y01 = y01.view(-1).to(device)
        y01 = (y01 > 0)

        pos = (y01[:, None] & y01[None, :]) & (~eye)  # positives among positive class only

        pos_cnt = pos.float().sum(dim=1)
        anchor_ok = y01
        valid = anchor_ok & (pos_cnt > 0)

        if valid.sum() == 0:
            loss = torch.zeros((), device=device, dtype=z.dtype)
        else:
            loss_per_anchor = -(log_prob * pos.float()).sum(dim=1) / pos_cnt.clamp_min(1.0)
            loss = loss_per_anchor[valid].mean()

        if not return_stats:
            return loss

        if anchor_ok.any():
            pct_no_pos = ((anchor_ok & ~(pos_cnt > 0)).float().sum() /
                          anchor_ok.float().sum().clamp_min(1.0))
        else:
            pct_no_pos = torch.zeros((), device=device, dtype=z.dtype)

        pos_per_anchor_avg = pos_cnt[anchor_ok].float().mean() if anchor_ok.any() else torch.zeros((), device=device, dtype=z.dtype)
        return loss, pos_per_anchor_avg, pct_no_pos


class RecordSupConLoss(nn.Module):
    """
    Supervised contrastive loss where positives are samples from the same record (same ecg_id).
    This aligns training with record-level aggregation in evaluation.
    """
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, z: torch.Tensor, ecg_id: torch.Tensor) -> torch.Tensor:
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
        pos = (eid == eid.t()) & (~eye)

        pos_cnt = pos.float().sum(dim=1)
        valid = pos_cnt > 0

        if valid.sum() == 0:
            return torch.zeros((), device=device, dtype=z.dtype)

        loss_per_anchor = -(log_prob * pos.float()).sum(dim=1) / pos_cnt.clamp_min(1.0)
        return loss_per_anchor[valid].mean()


# ----------------------------
# Binary-balanced sampler with optional record pairing
# ----------------------------
class BinaryBalancedBatchSampler(Sampler[List[int]]):
    """
    For a chosen target class, produces batches with:
      - pos_per_batch positives
      - neg_per_batch negatives
    and optionally injects record pairs among positives (same ecg_id) to ensure RecordSupCon positives exist.

    All indices are GLOBAL indices into the full dataset.
    """
    def __init__(
        self,
        y_multihot: np.ndarray,
        target_tid: int,
        indices_pool: np.ndarray,
        ecg_id_full: np.ndarray,
        batch_size: int,
        pos_frac: float = 0.5,
        record_pair_frac: float = 0.25,
        seed: int = 0,
        drop_last: bool = True,
    ):
        self.y_full = y_multihot
        self.ecg_id_full = ecg_id_full
        self.pool = indices_pool.astype(np.int64)
        self.target_tid = int(target_tid)
        self.batch_size = int(batch_size)
        self.pos_frac = float(pos_frac)
        self.record_pair_frac = float(record_pair_frac)
        self.drop_last = bool(drop_last)

        self.rng = random.Random(seed)

        # Split pool into pos / neg by target class
        pos = []
        neg = []
        for idx in self.pool:
            if self.y_full[idx][self.target_tid] == 1:
                pos.append(int(idx))
            else:
                neg.append(int(idx))

        if len(pos) == 0:
            raise RuntimeError("No positives for target class in this split.")
        if len(neg) == 0:
            # still allow, but then batch will be all positives
            neg = pos.copy()

        self.pos_pool = pos
        self.neg_pool = neg

        self.pos_per_batch = int(round(self.batch_size * self.pos_frac))
        self.pos_per_batch = max(2, min(self.batch_size, self.pos_per_batch))
        self.neg_per_batch = self.batch_size - self.pos_per_batch

        # ecg_id -> positive indices mapping (pool-limited)
        self.ecg_to_pos: Dict[int, List[int]] = {}
        for idx in self.pos_pool:
            eid = int(self.ecg_id_full[idx])
            self.ecg_to_pos.setdefault(eid, []).append(int(idx))
        self.pairable_records = [eid for eid, inds in self.ecg_to_pos.items() if len(inds) >= 2]

        self._num_batches = max(1, len(self.pool) // self.batch_size)

    def __len__(self):
        return self._num_batches

    def _inject_record_pairs_among_pos(self, batch: List[int], used: set):
        if not self.pairable_records:
            return batch

        # target number of pair operations (each operation tries to add a second beat from same record)
        n_ops = int(round(self.batch_size * self.record_pair_frac))
        n_ops = max(0, min(n_ops, self.batch_size // 2))
        if n_ops == 0:
            return batch

        # Find positions in batch that are positives
        pos_positions = [i for i, idx in enumerate(batch) if self.y_full[idx][self.target_tid] == 1]
        if len(pos_positions) < 2:
            return batch

        self.rng.shuffle(pos_positions)

        # For each op: pick a positive anchor, replace a random non-anchor position with another beat from same record
        for _ in range(n_ops):
            anchor_pos = self.rng.choice(pos_positions)
            anchor_idx = batch[anchor_pos]
            eid = int(self.ecg_id_full[anchor_idx])

            cand_list = self.ecg_to_pos.get(eid, None)
            if not cand_list or len(cand_list) < 2:
                continue

            repl = self.rng.choice(cand_list)
            tries = 0
            while (repl in used or repl == anchor_idx) and tries < 25:
                repl = self.rng.choice(cand_list)
                tries += 1
            if repl in used or repl == anchor_idx:
                continue

            # choose a target position different from anchor_pos
            tgt_pos = self.rng.randrange(self.batch_size)
            tries2 = 0
            while tgt_pos == anchor_pos and tries2 < 10:
                tgt_pos = self.rng.randrange(self.batch_size)
                tries2 += 1
            if tgt_pos == anchor_pos:
                continue

            old = batch[tgt_pos]
            used.discard(old)
            batch[tgt_pos] = int(repl)
            used.add(int(repl))

        return batch

    def __iter__(self):
        for _ in range(self._num_batches):
            batch: List[int] = []
            used = set()

            # sample positives
            for _i in range(self.pos_per_batch):
                cand = self.rng.choice(self.pos_pool)
                tries = 0
                while cand in used and tries < 10:
                    cand = self.rng.choice(self.pos_pool)
                    tries += 1
                batch.append(int(cand))
                used.add(int(cand))

            # sample negatives
            for _i in range(self.neg_per_batch):
                cand = self.rng.choice(self.neg_pool)
                tries = 0
                while cand in used and tries < 10:
                    cand = self.rng.choice(self.neg_pool)
                    tries += 1
                batch.append(int(cand))
                used.add(int(cand))

            # inject record pairs among positives
            batch = self._inject_record_pairs_among_pos(batch, used)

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
# Train one target class
# ----------------------------
def train_one_class(args: argparse.Namespace, target_tag: str):
    assert target_tag in ENSEMBLE_TAGS, f"Unknown target_tag={target_tag}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not args.no_amp)

    # output dir per class
    out_dir = os.path.join(args.out_dir, target_tag)
    eval_out_dir = os.path.join(args.eval_out_dir, target_tag) if args.eval_out_dir else None
    os.makedirs(out_dir, exist_ok=True)
    if eval_out_dir:
        os.makedirs(eval_out_dir, exist_ok=True)

    # 2-view augmentations
    aug = ECGTwoViewAugment(AugConfig())

    # dataset
    copy_numpy = (not args.no_copy_numpy)
    full_ds = RefinedBeatTwoViewDataset(args.refined_prefix, aug=aug, copy_numpy=copy_numpy)
    tags: List[str] = full_ds.tags

    if target_tag not in tags:
        raise RuntimeError(f"Target tag {target_tag} not found in dataset tags: {tags}")

    target_tid = int(tags.index(target_tag))

    train_idx, val_idx, test_idx = make_split_indices(args.refined_prefix, args.ptbxl_database_csv)
    print(f"\n=== Training target class: {target_tag} ===")
    print(f"Beats: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    y_full = np.load(f"{args.refined_prefix}_y.npy", mmap_mode="r")
    ecg_id_full = np.load(f"{args.refined_prefix}_ecg_id.npy", mmap_mode="r")

    train_sampler = BinaryBalancedBatchSampler(
        y_multihot=y_full,
        target_tid=target_tid,
        indices_pool=train_idx,
        ecg_id_full=ecg_id_full,
        batch_size=args.batch_size,
        pos_frac=float(args.pos_frac),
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

    conv_widths = tuple(int(x) for x in args.conv_widths.split(",") if x.strip())
    if len(conv_widths) == 0:
        raise ValueError("--conv-widths must contain at least one int (e.g. 128,192,256)")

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

    loss_fn = BinarySupConLoss(temperature=args.temperature)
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
        out_dir=out_dir,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        wd=float(args.wd),
        temperature=float(args.temperature),
        emb_dim=int(args.emb_dim),
        seed=int(args.seed),
        amp=bool(amp),
        num_workers=int(args.num_workers),
        copy_numpy=bool(copy_numpy),
        target_tag=target_tag,
        pos_frac=float(args.pos_frac),
        lambda_rec=float(args.lambda_rec),
        record_pair_frac=float(args.record_pair_frac),
        warmup_epochs=int(args.warmup_epochs),
        min_lr_ratio=float(args.min_lr_ratio),
        eval_out_dir=eval_out_dir,
        eval_max_train_beats=int(args.eval_max_train_beats),
        eval_every=int(args.eval_every),
        eval_score_key=args.eval_score_key,
    )

    best_score = -1e9
    best_epoch = -1
    global_step = 0

    print("Training (2-view BinarySupCon + RecordSupCon) ...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()

        running_sup = 0.0
        running_rec = 0.0
        running_total = 0.0
        steps = 0
        pos_cnt_avg_sum = 0.0
        pct_no_pos_sum = 0.0

        pbar = tqdm(train_loader, desc=f"[{target_tag}] Epoch {epoch}/{args.epochs}", leave=False)
        for x1, x2, y, eid in pbar:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            eid = torch.as_tensor(eid, device=device, dtype=torch.long)

            # y01 for target class
            y01 = y[:, target_tid]  # (B,)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
                z1, _ = model(x1)
                z2, _ = model(x2)

                z = torch.cat([z1, z2], dim=0)
                y01_2 = torch.cat([y01, y01], dim=0)
                eid2 = torch.cat([eid, eid], dim=0)

                sup_loss, pos_per_anchor_avg, pct_no_pos = loss_fn(z, y01_2, return_stats=True)
                rec_loss = rec_loss_fn(z, eid2)

                loss = sup_loss + float(args.lambda_rec) * rec_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            scheduler.step()
            global_step += 1

            running_sup += float(sup_loss.item())
            running_rec += float(rec_loss.item())
            running_total += float(loss.item())
            steps += 1
            pos_cnt_avg_sum += float(pos_per_anchor_avg.item())
            pct_no_pos_sum += float(pct_no_pos.item())

            lr_now = optimizer.param_groups[0]["lr"]
            pbar.set_postfix(
                loss=f"{running_total/max(1,steps):.4f}",
                sup=f"{running_sup/max(1,steps):.4f}",
                rec=f"{running_rec/max(1,steps):.4f}",
                pos=f"{pos_cnt_avg_sum/max(1,steps):.1f}",
                noPos=f"{(pct_no_pos_sum/max(1,steps))*100:.1f}%",
                lr=f"{lr_now:.2e}",
            )

        dt = time.time() - t0
        train_sup = running_sup / max(1, steps)
        train_rec = running_rec / max(1, steps)

        ckpt_epoch = os.path.join(out_dir, f"epoch_{epoch:03d}.pt")
        save_checkpoint(ckpt_epoch, model, optimizer, epoch, cfg_dict, model_kwargs)
        save_checkpoint(os.path.join(out_dir, "last.pt"), model, optimizer, epoch, cfg_dict, model_kwargs)

        tqdm.write(
            f"[{target_tag}] Epoch {epoch:03d}/{args.epochs}  sup={train_sup:.4f}  rec={train_rec:.4f}  "
            f"pos/pos_anchor={pos_cnt_avg_sum/max(1,steps):.2f}  "
            f"no_pos={(pct_no_pos_sum/max(1,steps))*100:.2f}%  "
            f"time={dt:.1f}s  saved={os.path.basename(ckpt_epoch)}"
        )

        # Optional during-train eval (binary score for this class)
        if args.eval_every > 0 and (epoch % int(args.eval_every)) == 0 and eval_out_dir is not None:
            model.eval()
            with torch.no_grad():
                res = evaluate_one_model_binary(
                    ckpt_path=ckpt_epoch,
                    refined_prefix=args.refined_prefix,
                    ptbxl_database_csv=args.ptbxl_database_csv,
                    arch=args.model,
                    emb_dim=args.emb_dim,
                    device=device,
                    out_dir=eval_out_dir,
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
                    copy_x=True,
                    target_tag=target_tag,
                    score_key=args.eval_score_key,  # "val_f1" | "val_auc" | "val_ap"
                )

            score = float(res["score"])
            tqdm.write(f"[{target_tag}]  Eval score ({res['score_key']}) = {score:.4f} | best so far = {best_score:.4f}")

            if score > best_score:
                best_score = score
                best_epoch = epoch
                save_checkpoint(os.path.join(out_dir, "best.pt"), model, optimizer, epoch, cfg_dict, model_kwargs)
                tqdm.write(f"[{target_tag}]  ↳ New BEST score={best_score:.4f} at epoch {best_epoch} (saved best.pt)")

    print(f"[{target_tag}] Done. Best ({args.eval_score_key}): {best_score:.4f} at epoch {best_epoch}")
    print(f"[{target_tag}] Checkpoints in: {out_dir}")
    if eval_out_dir:
        print(f"[{target_tag}] Eval outputs in: {eval_out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refined-prefix", type=str, required=True)
    ap.add_argument("--ptbxl-database-csv", type=str, required=True)

    ap.add_argument("--out-dir", type=str, default="runs/embedder_ensemble_supcon")
    ap.add_argument("--epochs", type=int, default=10)

    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--pos-frac", type=float, default=0.5,
                    help="Fraction of batch that should be positives for the target class (>=2 positives enforced).")

    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-2)

    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--emb-dim", type=int, default=128)

    # model shape knobs (so eval can rebuild correctly)
    ap.add_argument("--model", type=str, choices=["v2", "v3"], default="v2")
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

    # record-level loss knobs
    ap.add_argument("--lambda-rec", type=float, default=0.0,
                    help="Weight for record-level SupCon loss (same ecg_id positives).")
    ap.add_argument("--record-pair-frac", type=float, default=0.25,
                    help="Fraction of batch positions to try to turn into same-record positive pairs among positives.")

    # scheduler knobs
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)

    # which class model(s) to train
    ap.add_argument("--target-class", type=str, default="all",
                    help="One of: all, CD, HYP, MI, NORM, STTC")

    # optional per-class eval during training
    ap.add_argument("--eval-out-dir", type=str, default="runs/faiss_eval_during_train_ensemble")
    ap.add_argument("--eval-max-train-beats", type=int, default=150000)
    ap.add_argument("--eval-every", type=int, default=1,
                    help="0 disables eval during training; otherwise eval every N epochs.")
    ap.add_argument("--eval-score-key", type=str, default="val_f1",
                    choices=["val_f1", "val_auc", "val_ap", "test_f1"])

    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.eval_out_dir:
        os.makedirs(args.eval_out_dir, exist_ok=True)

    dump_args_json(args.out_dir, args)

    target = args.target_class.strip().upper()
    if target == "ALL":
        targets = ENSEMBLE_TAGS
    else:
        if target not in ENSEMBLE_TAGS:
            raise ValueError(f"--target-class must be all or one of {ENSEMBLE_TAGS}")
        targets = [target]

    for t in targets:
        train_one_class(args, t)


if __name__ == "__main__":
    main()
