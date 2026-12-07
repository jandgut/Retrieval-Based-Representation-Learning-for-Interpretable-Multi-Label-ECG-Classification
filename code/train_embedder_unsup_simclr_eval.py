#!/usr/bin/env python3
# train_embedder_unsup_simclr_eval.py
#
# Self-supervised ECG embedding training with SimCLR / NT-Xent.
#
# Main idea:
# - No labels are used for training.
# - Two augmented views of the same beat form a positive pair.
# - All other samples in the batch are negatives.
# - The backbone embedding is what you keep for downstream retrieval/eval.
# - A small projection head is used only during training.
#
# Checkpoint format stays similar to your supervised setup:
#   {
#     "epoch": ...,
#     "model_state": ...,
#     "projector_state": ...,
#     "optim_state": ...,
#     "config": ...,
#     "model_kwargs": ...
#   }
#
# Eval is run using eval_faiss_hnsw_unsup.py (provided below).

import os
import time
import json
import argparse
import random
from typing import Dict, Tuple, Any

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from utils.embedding_model import ConvBiLSTMEmbedderV2, ECGConvBiLSTMEmbedderV3
from utils.augmentations import ECGTwoViewAugment, AugConfig

from eval_faiss_hnsw_unsup import evaluate_one_model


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
    projector: nn.Module,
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
            "projector_state": projector.state_dict(),
            "optim_state": optimizer.state_dict(),
            "config": _json_safe(cfg_dict),
            "model_kwargs": _json_safe(model_kwargs),
        },
        path,
    )


# ----------------------------
# Dataset
# ----------------------------
class RefinedBeatTwoViewDataset(Dataset):
    """
    Returns:
      x1, x2, ecg_id
    Labels are intentionally not used for training.
    """
    def __init__(self, prefix: str, indices: np.ndarray, aug, copy_numpy: bool = True):
        super().__init__()
        self.X = np.load(f"{prefix}_X.npy", mmap_mode="r")
        self.ecg_id = np.load(f"{prefix}_ecg_id.npy", mmap_mode="r")
        self.indices = indices.astype(np.int64)
        self.copy_numpy = bool(copy_numpy)
        self.aug = aug

    def __len__(self):
        return self.indices.shape[0]

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        x_np = self.X[idx]
        eid = int(self.ecg_id[idx])

        if self.copy_numpy:
            x = torch.from_numpy(np.array(x_np, dtype=np.float32, copy=True))
        else:
            x = torch.from_numpy(np.asarray(x_np, dtype=np.float32))

        x1 = self.aug(x) if self.aug is not None else x.clone()
        x2 = self.aug(x) if self.aug is not None else x.clone()
        return x1, x2, eid


# ----------------------------
# Splits by strat_fold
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
            raise RuntimeError(f"ecg_id={eid} not found in ptbxl_database.csv fold map.")
        folds[i] = f

    all_idx = np.arange(ecg_id.shape[0], dtype=np.int64)
    train_idx = all_idx[np.isin(folds, np.array(train_folds, dtype=np.int16))]
    val_idx = all_idx[np.isin(folds, np.array(val_folds, dtype=np.int16))]
    test_idx = all_idx[np.isin(folds, np.array(test_folds, dtype=np.int16))]
    return train_idx, val_idx, test_idx


# ----------------------------
# Projection head
# ----------------------------
class ProjectionHead(nn.Module):
    """
    Standard SimCLR projection MLP.
    Backbone embedding -> projector output used for contrastive loss.
    Backbone embedding itself is kept for downstream evaluation.
    """
    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ----------------------------
# NT-Xent / SimCLR loss
# ----------------------------
class NTXentLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, p1: torch.Tensor, p2: torch.Tensor, return_stats: bool = False):
        """
        p1, p2: (B, D) projector outputs from two views
        """
        b = p1.shape[0]
        device = p1.device

        z1 = F.normalize(p1, dim=1)
        z2 = F.normalize(p2, dim=1)
        z = torch.cat([z1, z2], dim=0)  # (2B, D)

        sim = z @ z.t()  # cosine because normalized
        sim = sim / self.temperature

        eye = torch.eye(2 * b, device=device, dtype=torch.bool)
        sim = sim.masked_fill(eye, torch.finfo(sim.dtype).min)

        targets = torch.arange(2 * b, device=device)
        targets = (targets + b) % (2 * b)

        loss = F.cross_entropy(sim, targets)

        if not return_stats:
            return loss

        with torch.no_grad():
            pos_sim = torch.cat([
                (z1 * z2).sum(dim=1),
                (z2 * z1).sum(dim=1),
            ]).mean()

            sim_no_diag = (z @ z.t()).masked_fill(eye, torch.finfo(sim.dtype).min)
            hardest_neg = sim_no_diag.max(dim=1).values.mean()

        return loss, pos_sim, hardest_neg


# ----------------------------
# LR schedule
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

    ap.add_argument("--out-dir", type=str, default="runs/embedder_unsup_simclr")
    ap.add_argument("--epochs", type=int, default=30)

    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-2)

    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--emb-dim", type=int, default=128)

    # projection head
    ap.add_argument("--proj-hidden-dim", type=int, default=256)
    ap.add_argument("--proj-dim", type=int, default=128)

    # model knobs
    ap.add_argument("--model", type=str, choices=["v2", "v3"], default="v3")
    ap.add_argument("--in-ch-per-lead", type=int, default=6,
                    help="Channels per lead in refined dataset.")
    ap.add_argument("--conv-widths", type=str, default="128,192,256")
    ap.add_argument("--lstm-hidden", type=int, default=192)
    ap.add_argument("--lstm-layers", type=int, default=2)
    ap.add_argument("--p-drop", type=float, default=0.15)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-copy-numpy", action="store_true")

    # scheduler
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)

    # eval control
    ap.add_argument("--eval-out-dir", type=str, default="runs/faiss_eval_unsup_during_train")
    ap.add_argument("--eval-max-train-beats", type=int, default=150000)
    ap.add_argument("--eval-score-key", type=str, default="val_f1_macro_valid",
                    choices=["val_f1_macro_valid", "val_auc_macro_valid", "val_ap_macro_valid", "val_fmax_single"])
    ap.add_argument("--eval-every", type=int, default=1)

    # eval faiss parameters
    ap.add_argument("--eval-k", type=int, default=75)
    ap.add_argument("--eval-weight-mode", type=str, default="softmax", choices=["softmax", "uniform", "relu"])
    ap.add_argument("--eval-softmax-temp", type=float, default=0.1)
    ap.add_argument("--eval-agg", type=str, default="mean", choices=["mean", "max", "top20"])
    ap.add_argument("--eval-hnsw-m", type=int, default=32)
    ap.add_argument("--eval-ef-construction", type=int, default=200)
    ap.add_argument("--eval-ef-search", type=int, default=256)
    ap.add_argument("--eval-force-l2-normalize", action="store_true")

    args = ap.parse_args()

    dump_args_json(args.out_dir, args)

    conv_widths = tuple(int(x) for x in args.conv_widths.split(",") if x.strip())
    if len(conv_widths) == 0:
        raise ValueError("--conv-widths must contain at least one int.")

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.eval_out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not args.no_amp)

    copy_numpy = (not args.no_copy_numpy)

    # two-view augmentations ARE meaningful here; this is the core of SimCLR
    aug = ECGTwoViewAugment(AugConfig())

    train_idx, val_idx, test_idx = make_split_indices(args.refined_prefix, args.ptbxl_database_csv)
    print(f"Beats: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    train_ds = RefinedBeatTwoViewDataset(
        prefix=args.refined_prefix,
        indices=train_idx,
        aug=aug,
        copy_numpy=copy_numpy,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,  # important for stable contrastive batches
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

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

    projector = ProjectionHead(
        in_dim=args.emb_dim,
        hidden_dim=args.proj_hidden_dim,
        out_dim=args.proj_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(projector.parameters()),
        lr=args.lr,
        weight_decay=args.wd,
    )

    loss_fn = NTXentLoss(temperature=args.temperature)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp and device.type == "cuda"))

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
        lr=float(args.lr),
        wd=float(args.wd),
        temperature=float(args.temperature),
        emb_dim=int(args.emb_dim),
        proj_hidden_dim=int(args.proj_hidden_dim),
        proj_dim=int(args.proj_dim),
        model=args.model,
        seed=int(args.seed),
        amp=bool(amp),
        num_workers=int(args.num_workers),
        copy_numpy=bool(copy_numpy),
        warmup_epochs=int(args.warmup_epochs),
        min_lr_ratio=float(args.min_lr_ratio),
        eval_out_dir=args.eval_out_dir,
        eval_max_train_beats=int(args.eval_max_train_beats),
        eval_score_key=args.eval_score_key,
        eval_every=int(args.eval_every),
        eval_k=int(args.eval_k),
        eval_weight_mode=args.eval_weight_mode,
        eval_softmax_temp=float(args.eval_softmax_temp),
        eval_agg=args.eval_agg,
        eval_hnsw_m=int(args.eval_hnsw_m),
        eval_ef_construction=int(args.eval_ef_construction),
        eval_ef_search=int(args.eval_ef_search),
        eval_force_l2_normalize=bool(args.eval_force_l2_normalize),
    )

    best_score = -1e9
    best_epoch = -1

    print("Training unsupervised SimCLR + retrieval eval each epoch...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        projector.train()
        t0 = time.time()

        running_loss = 0.0
        running_pos = 0.0
        running_hneg = 0.0
        steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for x1, x2, _eid in pbar:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
                z1, _ = model(x1)   # backbone embeddings
                z2, _ = model(x2)

                p1 = projector(z1)
                p2 = projector(z2)

                loss, pos_sim, hardest_neg = loss_fn(p1, p2, return_stats=True)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(projector.parameters()), 1.0)
            scaler.step(optimizer)
            scaler.update()

            scheduler.step()

            running_loss += float(loss.item())
            running_pos += float(pos_sim.item())
            running_hneg += float(hardest_neg.item())
            steps += 1

            lr_now = optimizer.param_groups[0]["lr"]
            pbar.set_postfix(
                loss=f"{running_loss / max(1, steps):.4f}",
                pos=f"{running_pos / max(1, steps):.3f}",
                hneg=f"{running_hneg / max(1, steps):.3f}",
                lr=f"{lr_now:.2e}",
            )

        train_loss = running_loss / max(1, steps)
        dt = time.time() - t0

        ckpt_epoch = os.path.join(args.out_dir, f"epoch_{epoch:03d}.pt")
        save_checkpoint(ckpt_epoch, model, projector, optimizer, epoch, cfg_dict, model_kwargs)
        save_checkpoint(os.path.join(args.out_dir, "last.pt"), model, projector, optimizer, epoch, cfg_dict, model_kwargs)

        tqdm.write(
            f"Epoch {epoch:03d}/{args.epochs}  "
            f"loss={train_loss:.4f}  "
            f"pos_sim={running_pos/max(1,steps):.4f}  "
            f"hardest_neg={running_hneg/max(1,steps):.4f}  "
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
                    hnsw_m=args.eval_hnsw_m,
                    ef_construction=args.eval_ef_construction,
                    ef_search=args.eval_ef_search,
                    k=args.eval_k,
                    weight_mode=args.eval_weight_mode,
                    softmax_temp=args.eval_softmax_temp,
                    agg=args.eval_agg,
                    force_l2_normalize=args.eval_force_l2_normalize,
                    return_results=True,
                    score_key=args.eval_score_key,
                    copy_x=True,
                )

            score = float(res["score"])
            tqdm.write(f"  Retrieval score ({res['score_key']}) = {score:.4f} | best so far = {best_score:.4f}")

            if score > best_score:
                best_score = score
                best_epoch = epoch
                save_checkpoint(os.path.join(args.out_dir, "best.pt"), model, projector, optimizer, epoch, cfg_dict, model_kwargs)
                tqdm.write(f"  ↳ New BEST retrieval score={best_score:.4f} at epoch {best_epoch} (saved best.pt)")

    print(f"Done. Best retrieval {args.eval_score_key}: {best_score:.4f} at epoch {best_epoch}")
    print(f"Checkpoints in: {args.out_dir}")
    print(f"Eval outputs in: {args.eval_out_dir}")


if __name__ == "__main__":
    main()
