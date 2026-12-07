#!/usr/bin/env python3
"""
ptbxl_retrieval_coherence_report.py

Runs internal PTB-XL evaluation for:
  1) supervised retrieval model
  2) unsupervised retrieval model
  3) ensemble retrieval model

It reuses the same train / val / test split convention as the rest of your
pipeline:
  train = PTB-XL folds 1..8
  val   = PTB-XL fold 9
  test  = PTB-XL fold 10

Outputs:
  - JSON summary with record-level and retrieval-coherence metrics
  - Markdown report with paper-ready tables and short interpretation
  - LaTeX tables that can be pasted into the manuscript

Main retrieval / explainability metrics:
  A. Global neighbourhood coherence on the full test beat set
     (single-space models only: supervised, unsupervised, random baseline)
     - mean_jaccard_at_k
     - hit_at_k
     - exact_at_k
     - top1_jaccard
     - top1_hit
     - top1_exact

  B. Class-conditional neighbourhood coherence, macro-averaged over tags
     (all three models, plus random baseline)
     For each tag c, queries are restricted to beats whose inherited record label contains c.
     For each such query, neighbours are inspected and the following are computed:
     - mean_jaccard_at_k
     - hit_at_k
     - exact_at_k
     - target_purity_at_k      = fraction of neighbours positive for tag c
     - target_top1_purity      = top-1 neighbour positive for tag c

Notes:
  - Beat labels inherit record-level labels, exactly as in the rest of the pipeline.
  - For the ensemble, class-conditional coherence is evaluated in each tag-specific retrieval space.
  - Random baseline samples reference beats uniformly with replacement.

Example:
python ptbxl_retrieval_coherence_report.py \
  --ptb-refined-prefix datasets/ptbxl_ecg_windows_1536_500hz_12lead_v2stack \
  --ptbxl-database-csv "$ECG_DATA_ROOT"/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv \
  --normal-ckpt ../checkpoints/published/v3-aug-diff_test_0.7322/best.pt \
  --unsup-ckpt ../checkpoints/published/embedder_unsup_simclr_v2/best.pt \
  --ensemble-ckpt-root ../checkpoints/published/embedder_ensemble_supcon_best \
  --ensemble-ckpt-name best.pt \
  --arch v3 \
  --out-dir runs/ptbxl_internal_retrieval_report
"""

import os
import sys
import json
import math
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader

try:
    import faiss
except Exception as e:
    raise ImportError("faiss required: pip install faiss-cpu") from e

try:
    from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
except Exception as e:
    raise ImportError("scikit-learn required: pip install scikit-learn") from e


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))


ENSEMBLE_TAGS = ["CD", "HYP", "MI", "NORM", "STTC"]


# ---------------------------------------------------------------------
# checkpoint helpers
# ---------------------------------------------------------------------

def safe_torch_load(path: str, device: torch.device) -> Any:
    try:
        return torch.load(path, map_location=device)
    except Exception:
        return torch.load(path, map_location=device, weights_only=False)


def _extract_state_dict(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict) and "model_state" in ckpt_obj:
        return ckpt_obj["model_state"]
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
        return ckpt_obj["state_dict"]
    if isinstance(ckpt_obj, dict):
        return ckpt_obj
    raise ValueError(f"Unrecognized checkpoint format: {type(ckpt_obj)}")


# ---------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------

def load_model(
    arch: str,
    emb_dim: int,
    device: torch.device,
    model_kwargs: Optional[dict] = None,
):
    model_kwargs = model_kwargs or {}

    if arch == "v2":
        from utils.embedding_model import ConvBiLSTMEmbedderV2
        kw = dict(
            in_leads=12,
            seq_len=256,
            emb_dim=emb_dim,
            conv_widths=(128, 192, 256),
            lstm_hidden=192,
            lstm_layers=2,
            p_drop=0.15,
        )
        kw.update(model_kwargs)
        kw["emb_dim"] = kw.get("emb_dim", emb_dim)
        model = ConvBiLSTMEmbedderV2(**kw)

    elif arch == "v1":
        from utils.embedding_model import ConvBiLSTMEmbedder
        model = ConvBiLSTMEmbedder(
            in_leads=12,
            in_ch_per_lead=6,
            seq_len=256,
            emb_dim=emb_dim,
            conv_widths=(128, 192, 256),
            lstm_hidden=192,
            lstm_layers=1,
            p_drop=0.15,
        )

    elif arch == "v3":
        from utils.embedding_model import ECGConvBiLSTMEmbedderV3
        kw = dict(
            in_leads=12,
            seq_len=256,
            emb_dim=emb_dim,
            conv_widths=(128, 192, 256),
            lstm_hidden=192,
            lstm_layers=2,
            p_drop=0.15,
        )
        kw.update(model_kwargs)
        kw["emb_dim"] = kw.get("emb_dim", emb_dim)
        model = ECGConvBiLSTMEmbedderV3(**kw)

    else:
        raise ValueError("arch must be one of: v1, v2, v3")

    model.to(device).eval()
    return model


def load_checkpoint_to_model(model: torch.nn.Module, ckpt_obj: Any):
    model.load_state_dict(_extract_state_dict(ckpt_obj), strict=True)


# ---------------------------------------------------------------------
# embedding
# ---------------------------------------------------------------------

class BeatMemmapDataset(Dataset):
    def __init__(self, X_path: str, indices: np.ndarray, copy_x: bool = True):
        self.X = np.load(X_path, mmap_mode="r")
        self.indices = indices.astype(np.int64)
        self.copy_x = bool(copy_x)

    def __len__(self):
        return self.indices.shape[0]

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        x = (
            np.array(self.X[idx], dtype=np.float32, copy=True)
            if self.copy_x
            else np.asarray(self.X[idx], dtype=np.float32)
        )
        return torch.from_numpy(x)


def _l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), eps, None)


@torch.inference_mode()
def embed_indices(
    model,
    X_path,
    indices,
    device,
    batch_size=256,
    num_workers=2,
    amp=True,
    force_l2_normalize=False,
    copy_x=True,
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

    z0, _ = model(ds[0].unsqueeze(0).to(device))
    embs = np.empty((len(ds), int(z0.shape[1])), dtype=np.float32)

    k0 = 0
    for xb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
            z, _ = model(xb)
        z = z.detach().float().cpu().numpy()
        if force_l2_normalize:
            z = _l2_normalize_np(z)
        embs[k0:k0 + z.shape[0]] = z
        k0 += z.shape[0]

    return embs


# ---------------------------------------------------------------------
# data helpers
# ---------------------------------------------------------------------

def load_refined_dataset(prefix: str):
    paths = {k: f"{prefix}_{k}.npy" for k in ["X", "y", "ecg_id", "tags"]}
    for p in paths.values():
        if not os.path.exists(p):
            raise FileNotFoundError(p)

    return {
        "prefix": prefix,
        "X_path": paths["X"],
        "y": np.load(paths["y"], mmap_mode="r"),
        "ecg_id": np.load(paths["ecg_id"], mmap_mode="r"),
        "tags": np.load(paths["tags"], allow_pickle=True).tolist(),
    }


def load_strat_folds(csv: str) -> Dict[int, int]:
    df = pd.read_csv(csv)
    if "ecg_id" not in df.columns or "strat_fold" not in df.columns:
        raise ValueError("ptbxl_database.csv must have ecg_id and strat_fold columns")
    return {int(r.ecg_id): int(r.strat_fold) for r in df.itertuples(index=False)}


def make_split_indices_from_beats(ecg_id_beats, fold_map):
    folds = np.array([fold_map.get(int(e), -1) for e in ecg_id_beats], dtype=np.int16)
    if (folds == -1).any():
        bad = int(ecg_id_beats[folds == -1][0])
        raise RuntimeError(f"ecg_id={bad} not found in fold map")

    all_idx = np.arange(len(folds), dtype=np.int64)
    train_idx = all_idx[np.isin(folds, [1, 2, 3, 4, 5, 6, 7, 8])]
    val_idx = all_idx[np.isin(folds, [9])]
    test_idx = all_idx[np.isin(folds, [10])]
    return train_idx, val_idx, test_idx


# ---------------------------------------------------------------------
# FAISS helpers
# ---------------------------------------------------------------------

def build_hnsw_index(emb: np.ndarray, M=32, ef_construction=200, metric="ip"):
    metric_id = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    idx = faiss.IndexHNSWFlat(emb.shape[1], M, metric_id)
    idx.hnsw.efConstruction = ef_construction
    idx.add(emb.astype(np.float32, copy=False))
    return idx


def knn_search(index, qemb, k=75, ef=256):
    if hasattr(index, "hnsw"):
        index.hnsw.efSearch = ef
    sims, neigh = index.search(qemb.astype(np.float32, copy=False), k)
    return sims, neigh


def _weights(sims, mode, temp):
    if mode == "uniform":
        w = np.ones_like(sims, dtype=np.float32)
    elif mode == "relu":
        w = np.maximum(0.0, sims).astype(np.float32)
    else:
        s = sims.astype(np.float32) / float(temp)
        s -= s.max(axis=1, keepdims=True)
        w = np.exp(s).astype(np.float32)
    return w / (w.sum(axis=1, keepdims=True) + 1e-12)


def knn_scores_from_search(sims, neigh, train_y, mode="softmax", temp=0.1):
    w = _weights(sims, mode, temp)[:, :, None]
    return (w * train_y[neigh].astype(np.float32)).sum(axis=1).astype(np.float32)


def knn_scores(index, qemb, train_y, k=75, mode="softmax", temp=0.1, ef=256):
    sims, neigh = knn_search(index, qemb, k=min(k, train_y.shape[0]), ef=ef)
    return knn_scores_from_search(sims, neigh, train_y, mode=mode, temp=temp)


# ---------------------------------------------------------------------
# record aggregation
# ---------------------------------------------------------------------

def agg_to_records(beat_scores, beat_ecg, agg="mean"):
    order = np.argsort(beat_ecg)
    S = beat_scores[order]
    E = beat_ecg[order]

    ids, scores = [], []
    start = 0
    n = len(E)

    while start < n:
        eid = int(E[start])
        end = start + 1
        while end < n and int(E[end]) == eid:
            end += 1

        c = S[start:end]
        if agg == "mean":
            s = c.mean(0)
        elif agg == "max":
            s = c.max(0)
        elif agg == "top20":
            kk = max(1, int(round(c.shape[0] * 0.2)))
            s = np.sort(c, axis=0)[-kk:].mean(0)
        else:
            raise ValueError(agg)

        ids.append(eid)
        scores.append(s)
        start = end

    return np.array(ids, dtype=np.int32), np.array(scores, dtype=np.float32)


def rec_labels(beat_y, beat_ecg):
    order = np.argsort(beat_ecg)
    Y = beat_y[order]
    E = beat_ecg[order]

    ids, ys = [], []
    start = 0
    n = len(E)

    while start < n:
        eid = int(E[start])
        end = start + 1
        while end < n and int(E[end]) == eid:
            end += 1
        ids.append(eid)
        ys.append((Y[start:end].max(0) > 0).astype(np.uint8))
        start = end

    return np.array(ids, dtype=np.int32), np.array(ys, dtype=np.uint8)


# ---------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------

def tune_thresholds(y_true, y_score, n_grid=200):
    K = y_true.shape[1]
    thr = np.zeros(K, dtype=np.float32)
    grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float32)

    for k in range(K):
        yt = y_true[:, k]
        ys = y_score[:, k]
        if yt.min() == yt.max():
            thr[k] = 0.5
            continue

        best_f1, best_t = -1.0, 0.5
        for t in grid:
            f = f1_score(yt, (ys >= t).astype(np.uint8), zero_division=0)
            if f > best_f1:
                best_f1 = f
                best_t = float(t)
        thr[k] = best_t

    return thr


def compute_metrics(y_true, y_score, thr=None):
    K = y_true.shape[1]
    valid = (y_true.min(0) != y_true.max(0))

    aucs = np.full(K, np.nan, dtype=np.float32)
    aps = np.full(K, np.nan, dtype=np.float32)

    for k in range(K):
        if not valid[k]:
            continue
        aucs[k] = float(roc_auc_score(y_true[:, k], y_score[:, k]))
        aps[k] = float(average_precision_score(y_true[:, k], y_score[:, k]))

    out = {
        "valid_mask": valid,
        "auc_per_tag": aucs,
        "auc_macro_valid": float(np.nanmean(aucs)),
        "ap_per_tag": aps,
        "ap_macro_valid": float(np.nanmean(aps)),
    }

    if thr is not None:
        yp = (y_score >= thr[None, :]).astype(np.uint8)
        f1s = np.full(K, np.nan, dtype=np.float32)
        for k in range(K):
            if valid[k]:
                f1s[k] = float(f1_score(y_true[:, k], yp[:, k], zero_division=0))
        out["f1_per_tag"] = f1s
        out["f1_macro_valid"] = float(np.nanmean(f1s))

    return out


def print_metrics(title, tags, metrics, thr=None):
    print(f"\n{title}")
    print("Tags:", tags)
    print("AUC per tag:", np.round(metrics["auc_per_tag"], 4))
    print("AUC macro(valid):", round(metrics["auc_macro_valid"], 4))
    print("AP  per tag:", np.round(metrics["ap_per_tag"], 4))
    print("AP  macro(valid):", round(metrics["ap_macro_valid"], 4))
    if "f1_per_tag" in metrics:
        print("F1  per tag:", np.round(metrics["f1_per_tag"], 4))
        print("F1  macro(valid):", round(metrics["f1_macro_valid"], 4))
    if thr is not None:
        print("thresholds:", np.round(thr, 4))


# ---------------------------------------------------------------------
# retrieval coherence helpers
# ---------------------------------------------------------------------

def _pairwise_label_stats(query_y: np.ndarray, neigh_y: np.ndarray):
    """
    query_y: (N, K) uint8/bool
    neigh_y: (N, k, K) uint8/bool
    """
    q = query_y.astype(bool)
    n = neigh_y.astype(bool)

    inter = np.logical_and(q[:, None, :], n).sum(axis=-1).astype(np.float32)
    union = np.logical_or(q[:, None, :], n).sum(axis=-1).astype(np.float32)

    jac = np.divide(
        inter,
        np.clip(union, 1.0, None),
        out=np.zeros_like(inter, dtype=np.float32),
        where=(union > 0),
    )
    hit = (inter > 0).astype(np.float32)
    exact = np.all(q[:, None, :] == n, axis=-1).astype(np.float32)
    return jac, hit, exact


def compute_global_coherence(query_y: np.ndarray, train_y: np.ndarray, neigh: np.ndarray) -> Dict[str, float]:
    neigh_y = train_y[neigh]
    jac, hit, exact = _pairwise_label_stats(query_y, neigh_y)

    out = {
        "mean_jaccard_at_k": float(jac.mean()),
        "hit_at_k": float(hit.mean()),
        "exact_at_k": float(exact.mean()),
        "top1_jaccard": float(jac[:, 0].mean()),
        "top1_hit": float(hit[:, 0].mean()),
        "top1_exact": float(exact[:, 0].mean()),
    }
    return out


def compute_class_conditional_coherence_single_space(
    query_y: np.ndarray,
    train_y: np.ndarray,
    neigh: np.ndarray,
    tags: List[str],
) -> Dict[str, Any]:
    """
    Uses one shared neighbourhood matrix for all queries.
    For each tag c, restricts to queries with y_c = 1 and computes:
      - mean_jaccard_at_k
      - hit_at_k
      - exact_at_k
      - target_purity_at_k
      - target_top1_purity
    """
    out_by_tag = {}
    macro_acc = {
        "mean_jaccard_at_k": [],
        "hit_at_k": [],
        "exact_at_k": [],
        "target_purity_at_k": [],
        "target_top1_purity": [],
        "n_queries": [],
    }

    neigh_y = train_y[neigh]

    for tid, tag in enumerate(tags):
        qmask = query_y[:, tid].astype(bool)
        n_q = int(qmask.sum())

        if n_q == 0:
            out_by_tag[tag] = {
                "n_queries": 0,
                "mean_jaccard_at_k": None,
                "hit_at_k": None,
                "exact_at_k": None,
                "target_purity_at_k": None,
                "target_top1_purity": None,
            }
            continue

        qy = query_y[qmask]
        ny = neigh_y[qmask]

        jac, hit, exact = _pairwise_label_stats(qy, ny)
        target_purity = ny[:, :, tid].astype(np.float32).mean()
        target_top1_purity = ny[:, 0, tid].astype(np.float32).mean()

        item = {
            "n_queries": n_q,
            "mean_jaccard_at_k": float(jac.mean()),
            "hit_at_k": float(hit.mean()),
            "exact_at_k": float(exact.mean()),
            "target_purity_at_k": float(target_purity),
            "target_top1_purity": float(target_top1_purity),
        }
        out_by_tag[tag] = item

        for key in macro_acc:
            macro_acc[key].append(item[key])

    macro = {
        "mean_jaccard_at_k": float(np.mean(macro_acc["mean_jaccard_at_k"])) if macro_acc["mean_jaccard_at_k"] else None,
        "hit_at_k": float(np.mean(macro_acc["hit_at_k"])) if macro_acc["hit_at_k"] else None,
        "exact_at_k": float(np.mean(macro_acc["exact_at_k"])) if macro_acc["exact_at_k"] else None,
        "target_purity_at_k": float(np.mean(macro_acc["target_purity_at_k"])) if macro_acc["target_purity_at_k"] else None,
        "target_top1_purity": float(np.mean(macro_acc["target_top1_purity"])) if macro_acc["target_top1_purity"] else None,
        "mean_n_queries": float(np.mean(macro_acc["n_queries"])) if macro_acc["n_queries"] else None,
    }

    return {"by_tag": out_by_tag, "macro": macro}


def compute_class_conditional_coherence_tag_specific(
    query_y: np.ndarray,
    train_y: np.ndarray,
    neigh_by_tag: Dict[str, np.ndarray],
    tags: List[str],
) -> Dict[str, Any]:
    """
    For ensemble. Each tag has its own neighbourhood matrix.
    For tag c, restrict queries to y_c = 1 and use the neighbourhood from the c-space.
    """
    out_by_tag = {}
    macro_acc = {
        "mean_jaccard_at_k": [],
        "hit_at_k": [],
        "exact_at_k": [],
        "target_purity_at_k": [],
        "target_top1_purity": [],
        "n_queries": [],
    }

    for tid, tag in enumerate(tags):
        neigh = neigh_by_tag[tag]
        qmask = query_y[:, tid].astype(bool)
        n_q = int(qmask.sum())

        if n_q == 0:
            out_by_tag[tag] = {
                "n_queries": 0,
                "mean_jaccard_at_k": None,
                "hit_at_k": None,
                "exact_at_k": None,
                "target_purity_at_k": None,
                "target_top1_purity": None,
            }
            continue

        qy = query_y[qmask]
        ny = train_y[neigh[qmask]]

        jac, hit, exact = _pairwise_label_stats(qy, ny)
        target_purity = ny[:, :, tid].astype(np.float32).mean()
        target_top1_purity = ny[:, 0, tid].astype(np.float32).mean()

        item = {
            "n_queries": n_q,
            "mean_jaccard_at_k": float(jac.mean()),
            "hit_at_k": float(hit.mean()),
            "exact_at_k": float(exact.mean()),
            "target_purity_at_k": float(target_purity),
            "target_top1_purity": float(target_top1_purity),
        }
        out_by_tag[tag] = item

        for key in macro_acc:
            macro_acc[key].append(item[key])

    macro = {
        "mean_jaccard_at_k": float(np.mean(macro_acc["mean_jaccard_at_k"])) if macro_acc["mean_jaccard_at_k"] else None,
        "hit_at_k": float(np.mean(macro_acc["hit_at_k"])) if macro_acc["hit_at_k"] else None,
        "exact_at_k": float(np.mean(macro_acc["exact_at_k"])) if macro_acc["exact_at_k"] else None,
        "target_purity_at_k": float(np.mean(macro_acc["target_purity_at_k"])) if macro_acc["target_purity_at_k"] else None,
        "target_top1_purity": float(np.mean(macro_acc["target_top1_purity"])) if macro_acc["target_top1_purity"] else None,
        "mean_n_queries": float(np.mean(macro_acc["n_queries"])) if macro_acc["n_queries"] else None,
    }

    return {"by_tag": out_by_tag, "macro": macro}


def sample_random_neighbours(n_queries: int, n_train: int, k: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, n_train, size=(n_queries, k), endpoint=False, dtype=np.int64)


# ---------------------------------------------------------------------
# single-space model evaluation
# ---------------------------------------------------------------------

def evaluate_single_space_model(
    model_name: str,
    ckpt_path: str,
    ds: dict,
    split: dict,
    device: torch.device,
    arch: str,
    emb_dim: int,
    batch_size: int,
    num_workers: int,
    amp: bool,
    force_l2_normalize: bool,
    copy_x: bool,
    max_train_beats: int,
    seed: int,
    k: int,
    weight_mode: str,
    softmax_temp: float,
    agg: str,
    hnsw_m: int,
    ef_construction: int,
    ef_search: int,
) -> Dict[str, Any]:
    print("\n" + "=" * 100)
    print(f"{model_name.upper()} | checkpoint: {ckpt_path}")
    print("=" * 100)

    ckpt = safe_torch_load(ckpt_path, device)
    model_kwargs = (
        ckpt.get("model_kwargs", {})
        if isinstance(ckpt, dict) and isinstance(ckpt.get("model_kwargs"), dict)
        else {}
    )
    model = load_model(arch, emb_dim, device, model_kwargs=model_kwargs)
    load_checkpoint_to_model(model, ckpt)

    train_idx = split["train_idx"].copy()
    val_idx = split["val_idx"]
    test_idx = split["test_idx"]

    rng = np.random.default_rng(seed)
    if max_train_beats > 0 and len(train_idx) > max_train_beats:
        train_idx = np.sort(rng.choice(train_idx, max_train_beats, replace=False))

    print(f"[{model_name}] embedding train / val / test beats...")
    train_emb = embed_indices(
        model, ds["X_path"], train_idx, device,
        batch_size, num_workers, amp, force_l2_normalize, copy_x
    )
    val_emb = embed_indices(
        model, ds["X_path"], val_idx, device,
        batch_size, num_workers, amp, force_l2_normalize, copy_x
    )
    test_emb = embed_indices(
        model, ds["X_path"], test_idx, device,
        batch_size, num_workers, amp, force_l2_normalize, copy_x
    )

    train_y = np.asarray(ds["y"][train_idx], dtype=np.uint8)
    val_y = np.asarray(ds["y"][val_idx], dtype=np.uint8)
    test_y = np.asarray(ds["y"][test_idx], dtype=np.uint8)

    val_ecg = np.asarray(ds["ecg_id"][val_idx], dtype=np.int32)
    test_ecg = np.asarray(ds["ecg_id"][test_idx], dtype=np.int32)

    print(f"[{model_name}] building FAISS HNSW index...")
    index = build_hnsw_index(train_emb, M=hnsw_m, ef_construction=ef_construction, metric="ip")

    # Validation for thresholds
    val_sims, val_neigh = knn_search(index, val_emb, k=min(k, train_y.shape[0]), ef=ef_search)
    val_scores = knn_scores_from_search(val_sims, val_neigh, train_y, mode=weight_mode, temp=softmax_temp)
    val_rids, val_rscores = agg_to_records(val_scores, val_ecg, agg)
    val_rids2, val_ry = rec_labels(val_y, val_ecg)
    assert np.array_equal(val_rids, val_rids2)
    thr = tune_thresholds(val_ry, val_rscores)

    val_metrics = compute_metrics(val_ry, val_rscores, thr)
    print_metrics(f"[{model_name}] PTB-XL val", ds["tags"], val_metrics, thr)

    # Test scores
    test_sims, test_neigh = knn_search(index, test_emb, k=min(k, train_y.shape[0]), ef=ef_search)
    test_scores = knn_scores_from_search(test_sims, test_neigh, train_y, mode=weight_mode, temp=softmax_temp)
    test_rids, test_rscores = agg_to_records(test_scores, test_ecg, agg)
    test_rids2, test_ry = rec_labels(test_y, test_ecg)
    assert np.array_equal(test_rids, test_rids2)

    test_metrics = compute_metrics(test_ry, test_rscores, thr)
    print_metrics(f"[{model_name}] PTB-XL test", ds["tags"], test_metrics, thr)

    # Retrieval coherence
    global_coh = compute_global_coherence(test_y, train_y, test_neigh)
    class_cond = compute_class_conditional_coherence_single_space(test_y, train_y, test_neigh, ds["tags"])

    return {
        "model_name": model_name,
        "checkpoint": ckpt_path,
        "thresholds": thr.tolist(),
        "record_level": {
            "val": serialize_metrics(val_metrics, ds["tags"]),
            "test": serialize_metrics(test_metrics, ds["tags"]),
        },
        "retrieval_coherence": {
            "global_test_beats": global_coh,
            "class_conditional_test_beats": class_cond,
        },
        "artifacts": {
            "train_index_type": "HNSWFlat",
            "train_beats_used": int(len(train_idx)),
            "val_beats_used": int(len(val_idx)),
            "test_beats_used": int(len(test_idx)),
            "test_records_used": int(len(test_rids)),
        },
    }


# ---------------------------------------------------------------------
# ensemble evaluation
# ---------------------------------------------------------------------

def evaluate_ensemble_model(
    ds: dict,
    split: dict,
    device: torch.device,
    arch: str,
    emb_dim: int,
    batch_size: int,
    num_workers: int,
    amp: bool,
    force_l2_normalize: bool,
    copy_x: bool,
    max_train_beats: int,
    seed: int,
    k: int,
    weight_mode: str,
    softmax_temp: float,
    agg: str,
    hnsw_m: int,
    ef_construction: int,
    ef_search: int,
    ensemble_ckpt_root: str,
    ensemble_ckpt_name: str,
) -> Dict[str, Any]:
    print("\n" + "=" * 100)
    print("ENSEMBLE")
    print("=" * 100)

    tags = ds["tags"]
    for tag in ENSEMBLE_TAGS:
        if tag not in tags:
            raise RuntimeError(f"Missing tag {tag} in dataset tags: {tags}")

    ckpt_paths = {
        tag: os.path.join(ensemble_ckpt_root, tag, ensemble_ckpt_name)
        for tag in ENSEMBLE_TAGS
    }
    for tag, path in ckpt_paths.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Ensemble checkpoint missing for {tag}: {path}")

    train_idx = split["train_idx"].copy()
    val_idx = split["val_idx"]
    test_idx = split["test_idx"]

    rng = np.random.default_rng(seed)
    if max_train_beats > 0 and len(train_idx) > max_train_beats:
        train_idx = np.sort(rng.choice(train_idx, max_train_beats, replace=False))

    train_y_all = np.asarray(ds["y"][train_idx], dtype=np.uint8)
    val_y = np.asarray(ds["y"][val_idx], dtype=np.uint8)
    test_y = np.asarray(ds["y"][test_idx], dtype=np.uint8)

    val_ecg = np.asarray(ds["ecg_id"][val_idx], dtype=np.int32)
    test_ecg = np.asarray(ds["ecg_id"][test_idx], dtype=np.int32)

    val_all_scores = np.zeros((len(val_idx), len(tags)), dtype=np.float32)
    test_all_scores = np.zeros((len(test_idx), len(tags)), dtype=np.float32)

    test_neigh_by_tag: Dict[str, np.ndarray] = {}
    per_tag_ckpt_used = {}

    for tag in ENSEMBLE_TAGS:
        tid = int(tags.index(tag))
        ckpt_path = ckpt_paths[tag]
        per_tag_ckpt_used[tag] = ckpt_path

        print(f"\n[ensemble:{tag}] checkpoint: {ckpt_path}")
        ckpt = safe_torch_load(ckpt_path, device)
        model_kwargs = (
            ckpt.get("model_kwargs", {})
            if isinstance(ckpt, dict) and isinstance(ckpt.get("model_kwargs"), dict)
            else {}
        )
        model = load_model(arch, emb_dim, device, model_kwargs=model_kwargs)
        load_checkpoint_to_model(model, ckpt)

        print(f"[ensemble:{tag}] embedding train / val / test beats...")
        train_emb = embed_indices(
            model, ds["X_path"], train_idx, device,
            batch_size, num_workers, amp, force_l2_normalize, copy_x
        )
        val_emb = embed_indices(
            model, ds["X_path"], val_idx, device,
            batch_size, num_workers, amp, force_l2_normalize, copy_x
        )
        test_emb = embed_indices(
            model, ds["X_path"], test_idx, device,
            batch_size, num_workers, amp, force_l2_normalize, copy_x
        )

        train_y_tag = train_y_all[:, tid:tid + 1]

        print(f"[ensemble:{tag}] building FAISS HNSW index...")
        index = build_hnsw_index(train_emb, M=hnsw_m, ef_construction=ef_construction, metric="ip")

        val_sims, val_neigh = knn_search(index, val_emb, k=min(k, train_y_all.shape[0]), ef=ef_search)
        val_scores_tag = knn_scores_from_search(val_sims, val_neigh, train_y_tag, mode=weight_mode, temp=softmax_temp)[:, 0]
        val_all_scores[:, tid] = val_scores_tag

        test_sims, test_neigh = knn_search(index, test_emb, k=min(k, train_y_all.shape[0]), ef=ef_search)
        test_scores_tag = knn_scores_from_search(test_sims, test_neigh, train_y_tag, mode=weight_mode, temp=softmax_temp)[:, 0]
        test_all_scores[:, tid] = test_scores_tag
        test_neigh_by_tag[tag] = test_neigh

    val_rids, val_rscores = agg_to_records(val_all_scores, val_ecg, agg)
    val_rids2, val_ry = rec_labels(val_y, val_ecg)
    assert np.array_equal(val_rids, val_rids2)
    thr = tune_thresholds(val_ry, val_rscores)

    val_metrics = compute_metrics(val_ry, val_rscores, thr)
    print_metrics("[ensemble] PTB-XL val", tags, val_metrics, thr)

    test_rids, test_rscores = agg_to_records(test_all_scores, test_ecg, agg)
    test_rids2, test_ry = rec_labels(test_y, test_ecg)
    assert np.array_equal(test_rids, test_rids2)

    test_metrics = compute_metrics(test_ry, test_rscores, thr)
    print_metrics("[ensemble] PTB-XL test", tags, test_metrics, thr)

    class_cond = compute_class_conditional_coherence_tag_specific(
        query_y=test_y,
        train_y=train_y_all,
        neigh_by_tag=test_neigh_by_tag,
        tags=tags,
    )

    return {
        "model_name": "ensemble",
        "checkpoints_by_tag": per_tag_ckpt_used,
        "thresholds": thr.tolist(),
        "record_level": {
            "val": serialize_metrics(val_metrics, tags),
            "test": serialize_metrics(test_metrics, tags),
        },
        "retrieval_coherence": {
            "global_test_beats": None,
            "class_conditional_test_beats": class_cond,
        },
        "artifacts": {
            "train_index_type": "HNSWFlat per tag",
            "train_beats_used": int(len(train_idx)),
            "val_beats_used": int(len(val_idx)),
            "test_beats_used": int(len(test_idx)),
            "test_records_used": int(len(test_rids)),
        },
    }


# ---------------------------------------------------------------------
# random baselines
# ---------------------------------------------------------------------

def evaluate_random_baselines(
    ds: dict,
    split: dict,
    k: int,
    seed: int,
) -> Dict[str, Any]:
    print("\n" + "=" * 100)
    print("RANDOM BASELINES")
    print("=" * 100)

    tags = ds["tags"]
    train_idx = split["train_idx"]
    test_idx = split["test_idx"]

    rng = np.random.default_rng(seed + 12345)

    train_y = np.asarray(ds["y"][train_idx], dtype=np.uint8)
    test_y = np.asarray(ds["y"][test_idx], dtype=np.uint8)

    # Global single-space random baseline
    neigh_global = sample_random_neighbours(len(test_idx), len(train_idx), k, rng)
    global_coh = compute_global_coherence(test_y, train_y, neigh_global)
    class_cond_single = compute_class_conditional_coherence_single_space(test_y, train_y, neigh_global, tags)

    # Tag-specific random baseline for ensemble-style comparison
    neigh_by_tag = {
        tag: sample_random_neighbours(len(test_idx), len(train_idx), k, rng)
        for tag in tags
    }
    class_cond_tag_specific = compute_class_conditional_coherence_tag_specific(test_y, train_y, neigh_by_tag, tags)

    return {
        "model_name": "random_baseline",
        "retrieval_coherence": {
            "global_test_beats": global_coh,
            "class_conditional_single_space_test_beats": class_cond_single,
            "class_conditional_tag_specific_test_beats": class_cond_tag_specific,
        },
    }


# ---------------------------------------------------------------------
# serialization helpers
# ---------------------------------------------------------------------

def _none_if_nan(x):
    if x is None:
        return None
    try:
        if np.isnan(x):
            return None
    except Exception:
        pass
    return float(x)


def _vector_to_dict(tags, values):
    arr = np.asarray(values).reshape(-1)
    n = min(len(tags), len(arr))
    out = {}
    for i in range(n):
        v = arr[i]
        out[str(tags[i])] = None if (isinstance(v, (np.floating, float)) and np.isnan(v)) else float(v)
    return out


def serialize_metrics(metrics: Dict[str, Any], tags: List[str]) -> Dict[str, Any]:
    out = {
        "auc_macro_valid": _none_if_nan(metrics.get("auc_macro_valid")),
        "ap_macro_valid": _none_if_nan(metrics.get("ap_macro_valid")),
        "auc_per_tag": _vector_to_dict(tags, metrics.get("auc_per_tag", [])),
        "ap_per_tag": _vector_to_dict(tags, metrics.get("ap_per_tag", [])),
    }
    if "f1_macro_valid" in metrics:
        out["f1_macro_valid"] = _none_if_nan(metrics.get("f1_macro_valid"))
        out["f1_per_tag"] = _vector_to_dict(tags, metrics.get("f1_per_tag", []))
    return out


def fmt(x, nd=3):
    if x is None:
        return "NA"
    return f"{float(x):.{nd}f}"


# ---------------------------------------------------------------------
# report generation
# ---------------------------------------------------------------------

def make_markdown_report(summary: Dict[str, Any]) -> str:
    tags = summary["dataset"]["tags"]
    k = summary["config"]["k"]

    sup = summary["results"]["supervised"]
    uns = summary["results"]["unsupervised"]
    ens = summary["results"]["ensemble"]
    rnd = summary["results"]["random_baseline"]

    lines = []

    lines.append("# PTB-XL Internal Retrieval Coherence Report")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- Dataset: PTB-XL internal evaluation")
    lines.append(f"- Train folds: 1-8")
    lines.append(f"- Validation fold: 9")
    lines.append(f"- Test fold: 10")
    lines.append(f"- Retrieval neighbourhood size: k = {k}")
    lines.append(f"- Weighting mode: {summary['config']['weight_mode']}")
    lines.append(f"- Softmax temperature: {summary['config']['softmax_temp']}")
    lines.append(f"- Record aggregation: {summary['config']['agg']}")
    lines.append("")
    lines.append("Beat-level retrieval coherence is evaluated using inherited record labels, which matches the labelling used during training and inference.")
    lines.append("")

    # -----------------------------------------------------------------
    # Record-level classification
    # -----------------------------------------------------------------
    lines.append("## Record-level PTB-XL classification")
    lines.append("")
    lines.append("| Model | Macro AUC | Macro F1 |")
    lines.append("|---|---:|---:|")
    for label, res in [("Supervised", sup), ("Unsupervised", uns), ("Ensemble", ens)]:
        rec = res["record_level"]["test"]
        lines.append(
            f"| {label} | {fmt(rec['auc_macro_valid'])} | {fmt(rec['f1_macro_valid'])} |"
        )
    lines.append("")

    lines.append("### Per-class AUC on the PTB-XL test split")
    lines.append("")
    header = "| Model | " + " | ".join(tags) + " |"
    sep = "|---|" + "|".join(["---:"] * len(tags)) + "|"
    lines.append(header)
    lines.append(sep)
    for label, res in [("Supervised", sup), ("Unsupervised", uns), ("Ensemble", ens)]:
        aucs = res["record_level"]["test"]["auc_per_tag"]
        row = "| " + label + " | " + " | ".join(fmt(aucs[t]) for t in tags) + " |"
        lines.append(row)
    lines.append("")

    # -----------------------------------------------------------------
    # Global coherence
    # -----------------------------------------------------------------
    lines.append(f"## Global neighbourhood coherence on the full test beat set (single-space models, @{k})")
    lines.append("")
    lines.append("| Model | Mean Jaccard@k | Hit@k | Exact@k | Top1 Jaccard | Top1 Hit | Top1 Exact |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    sup_g = sup["retrieval_coherence"]["global_test_beats"]
    uns_g = uns["retrieval_coherence"]["global_test_beats"]
    rnd_g = rnd["retrieval_coherence"]["global_test_beats"]

    for label, g in [("Supervised", sup_g), ("Unsupervised", uns_g), ("Random", rnd_g)]:
        lines.append(
            f"| {label} | {fmt(g['mean_jaccard_at_k'])} | {fmt(g['hit_at_k'])} | {fmt(g['exact_at_k'])} | "
            f"{fmt(g['top1_jaccard'])} | {fmt(g['top1_hit'])} | {fmt(g['top1_exact'])} |"
        )
    lines.append("")
    lines.append("This table is available only for the single-space models, because the ensemble uses one retrieval space per superclass.")
    lines.append("")

    # -----------------------------------------------------------------
    # Class-conditional coherence
    # -----------------------------------------------------------------
    lines.append(f"## Class-conditional neighbourhood coherence, macro over tags (all models, @{k})")
    lines.append("")
    lines.append("For each tag, queries are restricted to beats whose inherited record label contains that tag. ")
    lines.append("For the ensemble, coherence is computed inside the corresponding tag-specific retrieval space.")
    lines.append("")
    lines.append("| Model | Macro mean Jaccard@k | Macro Hit@k | Macro Exact@k | Macro target purity@k | Macro target Top1 purity |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    sup_c = sup["retrieval_coherence"]["class_conditional_test_beats"]["macro"]
    uns_c = uns["retrieval_coherence"]["class_conditional_test_beats"]["macro"]
    ens_c = ens["retrieval_coherence"]["class_conditional_test_beats"]["macro"]
    rnd_c = rnd["retrieval_coherence"]["class_conditional_tag_specific_test_beats"]["macro"]

    for label, c in [("Supervised", sup_c), ("Unsupervised", uns_c), ("Ensemble", ens_c), ("Random", rnd_c)]:
        lines.append(
            f"| {label} | {fmt(c['mean_jaccard_at_k'])} | {fmt(c['hit_at_k'])} | {fmt(c['exact_at_k'])} | "
            f"{fmt(c['target_purity_at_k'])} | {fmt(c['target_top1_purity'])} |"
        )
    lines.append("")

    # -----------------------------------------------------------------
    # Per-tag purity
    # -----------------------------------------------------------------
    lines.append(f"## Per-tag target purity@{k}")
    lines.append("")
    lines.append("| Tag | Supervised | Unsupervised | Ensemble | Random |")
    lines.append("|---|---:|---:|---:|---:|")
    sup_bt = sup["retrieval_coherence"]["class_conditional_test_beats"]["by_tag"]
    uns_bt = uns["retrieval_coherence"]["class_conditional_test_beats"]["by_tag"]
    ens_bt = ens["retrieval_coherence"]["class_conditional_test_beats"]["by_tag"]
    rnd_bt = rnd["retrieval_coherence"]["class_conditional_tag_specific_test_beats"]["by_tag"]

    for tag in tags:
        lines.append(
            f"| {tag} | {fmt(sup_bt[tag]['target_purity_at_k'])} | "
            f"{fmt(uns_bt[tag]['target_purity_at_k'])} | "
            f"{fmt(ens_bt[tag]['target_purity_at_k'])} | "
            f"{fmt(rnd_bt[tag]['target_purity_at_k'])} |"
        )
    lines.append("")

    # -----------------------------------------------------------------
    # Narrative summary
    # -----------------------------------------------------------------
    lines.append("## Short interpretation")
    lines.append("")

    best_global_model = "Supervised" if sup_g["mean_jaccard_at_k"] >= uns_g["mean_jaccard_at_k"] else "Unsupervised"
    best_cond_model = max(
        [("Supervised", sup_c["target_purity_at_k"]),
         ("Unsupervised", uns_c["target_purity_at_k"]),
         ("Ensemble", ens_c["target_purity_at_k"])],
        key=lambda x: x[1]
    )[0]

    lines.append(
        f"- On the full PTB-XL test beat set, the stronger global neighbourhood coherence was obtained by the **{best_global_model.lower()}** single-space model."
    )
    lines.append(
        f"- In class-conditional evaluation, the strongest macro target purity@{k} was obtained by the **{best_cond_model.lower()}** model."
    )
    lines.append(
        f"- Relative to the random baseline, all learned models should show substantially higher neighbour label coherence if the retrieval spaces preserve clinically relevant diagnostic structure."
    )
    lines.append(
        f"- The class-conditional table is the most suitable one for the paper because it covers all three model families, including the ensemble."
    )
    lines.append("")
    lines.append("## Suggested manuscript use")
    lines.append("")
    lines.append(
        "These results can support a new subsection on neighbourhood label consistency. "
        "The class-conditional macro table is the safest primary result, and the global single-space table can be used as a secondary analysis."
    )
    lines.append("")

    return "\n".join(lines)


def make_latex_tables(summary: Dict[str, Any]) -> str:
    tags = summary["dataset"]["tags"]
    k = summary["config"]["k"]

    sup = summary["results"]["supervised"]
    uns = summary["results"]["unsupervised"]
    ens = summary["results"]["ensemble"]
    rnd = summary["results"]["random_baseline"]

    sup_c = sup["retrieval_coherence"]["class_conditional_test_beats"]["macro"]
    uns_c = uns["retrieval_coherence"]["class_conditional_test_beats"]["macro"]
    ens_c = ens["retrieval_coherence"]["class_conditional_test_beats"]["macro"]
    rnd_c = rnd["retrieval_coherence"]["class_conditional_tag_specific_test_beats"]["macro"]

    sup_bt = sup["retrieval_coherence"]["class_conditional_test_beats"]["by_tag"]
    uns_bt = uns["retrieval_coherence"]["class_conditional_test_beats"]["by_tag"]
    ens_bt = ens["retrieval_coherence"]["class_conditional_test_beats"]["by_tag"]
    rnd_bt = rnd["retrieval_coherence"]["class_conditional_tag_specific_test_beats"]["by_tag"]

    lines = []

    lines.append("% ------------------------------------------------------------------")
    lines.append("% Table 1: class-conditional neighbourhood consistency")
    lines.append("% ------------------------------------------------------------------")
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{")
    lines.append(
        f"Class-conditional neighbourhood label consistency on the PTB-XL internal test split. "
        f"For each diagnostic superclass, queries were restricted to beats whose inherited record label contained that superclass. "
        f"For the ensemble, retrieval was evaluated in the corresponding superclass-specific embedding space. "
        f"Higher values indicate more diagnostically coherent retrieved neighbours."
    )
    lines.append(r"}")
    lines.append(r"\label{tab:retrieval_consistency_macro}")
    lines.append(r"\begin{tabular}{@{}lccccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"Model & Mean Jaccard@$k$ & Hit@$k$ & Exact@$k$ & Purity@$k$ & Top1 purity \\")
    lines.append(r"\midrule")
    lines.append(
        f"Unsupervised & {fmt(uns_c['mean_jaccard_at_k'])} & {fmt(uns_c['hit_at_k'])} & {fmt(uns_c['exact_at_k'])} & {fmt(uns_c['target_purity_at_k'])} & {fmt(uns_c['target_top1_purity'])} \\\\"
    )
    lines.append(
        f"Supervised & {fmt(sup_c['mean_jaccard_at_k'])} & {fmt(sup_c['hit_at_k'])} & {fmt(sup_c['exact_at_k'])} & {fmt(sup_c['target_purity_at_k'])} & {fmt(sup_c['target_top1_purity'])} \\\\"
    )
    lines.append(
        f"Ensemble & {fmt(ens_c['mean_jaccard_at_k'])} & {fmt(ens_c['hit_at_k'])} & {fmt(ens_c['exact_at_k'])} & {fmt(ens_c['target_purity_at_k'])} & {fmt(ens_c['target_top1_purity'])} \\\\"
    )
    lines.append(
        f"Random baseline & {fmt(rnd_c['mean_jaccard_at_k'])} & {fmt(rnd_c['hit_at_k'])} & {fmt(rnd_c['exact_at_k'])} & {fmt(rnd_c['target_purity_at_k'])} & {fmt(rnd_c['target_top1_purity'])} \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")

    lines.append("% ------------------------------------------------------------------")
    lines.append("% Table 2: per-tag purity")
    lines.append("% ------------------------------------------------------------------")
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{")
    lines.append(
        f"Per-superclass target purity@$k$ on the PTB-XL internal test split. "
        f"For each superclass, target purity@$k$ is the fraction of retrieved neighbours that also carry that superclass label."
    )
    lines.append(r"}")
    lines.append(r"\label{tab:retrieval_consistency_per_tag}")
    lines.append(r"\begin{tabular}{@{}lcccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"Superclass & Unsupervised & Supervised & Ensemble & Random baseline \\")
    lines.append(r"\midrule")
    for tag in tags:
        lines.append(
            f"{tag} & {fmt(uns_bt[tag]['target_purity_at_k'])} & {fmt(sup_bt[tag]['target_purity_at_k'])} & {fmt(ens_bt[tag]['target_purity_at_k'])} & {fmt(rnd_bt[tag]['target_purity_at_k'])} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------
# main
# ---------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--ptb-refined-prefix", required=True)
    ap.add_argument("--ptbxl-database-csv", required=True)

    ap.add_argument("--normal-ckpt", required=True)
    ap.add_argument("--unsup-ckpt", required=True)
    ap.add_argument("--ensemble-ckpt-root", required=True)
    ap.add_argument("--ensemble-ckpt-name", default="best.pt")

    ap.add_argument("--arch", default="v3", choices=["v1", "v2", "v3"])
    ap.add_argument("--emb-dim", type=int, default=128)

    ap.add_argument("--out-dir", required=True)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--copy-x", action="store_true")
    ap.add_argument("--force-l2-normalize", action="store_true")
    ap.add_argument("--max-train-beats", type=int, default=150000)

    ap.add_argument("--k", type=int, default=75)
    ap.add_argument("--weight-mode", default="softmax", choices=["softmax", "uniform", "relu"])
    ap.add_argument("--softmax-temp", type=float, default=0.1)
    ap.add_argument("--agg", default="mean", choices=["mean", "max", "top20"])

    ap.add_argument("--hnsw-m", type=int, default=32)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef-search", type=int, default=256)

    return ap.parse_args()


def main():
    args = parse_args()
    amp = not args.no_amp
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.out_dir, exist_ok=True)

    ds = load_refined_dataset(args.ptb_refined_prefix)
    fold_map = load_strat_folds(args.ptbxl_database_csv)
    train_idx, val_idx, test_idx = make_split_indices_from_beats(ds["ecg_id"], fold_map)

    split = {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }

    print("Dataset loaded.")
    print("Tags:", ds["tags"])
    print(f"Train beats: {len(train_idx)}")
    print(f"Val beats:   {len(val_idx)}")
    print(f"Test beats:  {len(test_idx)}")
    print(f"Device:      {device}")

    supervised = evaluate_single_space_model(
        model_name="supervised",
        ckpt_path=args.normal_ckpt,
        ds=ds,
        split=split,
        device=device,
        arch=args.arch,
        emb_dim=args.emb_dim,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        amp=amp,
        force_l2_normalize=args.force_l2_normalize,
        copy_x=args.copy_x,
        max_train_beats=args.max_train_beats,
        seed=args.seed,
        k=args.k,
        weight_mode=args.weight_mode,
        softmax_temp=args.softmax_temp,
        agg=args.agg,
        hnsw_m=args.hnsw_m,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
    )

    unsupervised = evaluate_single_space_model(
        model_name="unsupervised",
        ckpt_path=args.unsup_ckpt,
        ds=ds,
        split=split,
        device=device,
        arch=args.arch,
        emb_dim=args.emb_dim,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        amp=amp,
        force_l2_normalize=args.force_l2_normalize,
        copy_x=args.copy_x,
        max_train_beats=args.max_train_beats,
        seed=args.seed,
        k=args.k,
        weight_mode=args.weight_mode,
        softmax_temp=args.softmax_temp,
        agg=args.agg,
        hnsw_m=args.hnsw_m,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
    )

    ensemble = evaluate_ensemble_model(
        ds=ds,
        split=split,
        device=device,
        arch=args.arch,
        emb_dim=args.emb_dim,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        amp=amp,
        force_l2_normalize=args.force_l2_normalize,
        copy_x=args.copy_x,
        max_train_beats=args.max_train_beats,
        seed=args.seed,
        k=args.k,
        weight_mode=args.weight_mode,
        softmax_temp=args.softmax_temp,
        agg=args.agg,
        hnsw_m=args.hnsw_m,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
        ensemble_ckpt_root=args.ensemble_ckpt_root,
        ensemble_ckpt_name=args.ensemble_ckpt_name,
    )

    random_baseline = evaluate_random_baselines(
        ds=ds,
        split=split,
        k=args.k,
        seed=args.seed,
    )

    summary = {
        "dataset": {
            "name": "PTB-XL",
            "prefix": args.ptb_refined_prefix,
            "ptbxl_database_csv": args.ptbxl_database_csv,
            "tags": ds["tags"],
            "folds": {"train": "1-8", "val": "9", "test": "10"},
        },
        "config": {
            "arch": args.arch,
            "emb_dim": args.emb_dim,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "amp": amp,
            "copy_x": bool(args.copy_x),
            "force_l2_normalize": bool(args.force_l2_normalize),
            "max_train_beats": int(args.max_train_beats),
            "k": int(args.k),
            "weight_mode": args.weight_mode,
            "softmax_temp": float(args.softmax_temp),
            "agg": args.agg,
            "hnsw_m": int(args.hnsw_m),
            "ef_construction": int(args.ef_construction),
            "ef_search": int(args.ef_search),
            "seed": int(args.seed),
        },
        "results": {
            "supervised": supervised,
            "unsupervised": unsupervised,
            "ensemble": ensemble,
            "random_baseline": random_baseline,
        },
    }

    summary_json = os.path.join(args.out_dir, "ptbxl_retrieval_coherence_summary.json")
    report_md = os.path.join(args.out_dir, "ptbxl_retrieval_coherence_report.md")
    latex_txt = os.path.join(args.out_dir, "ptbxl_retrieval_coherence_tables.tex")

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md = make_markdown_report(summary)
    with open(report_md, "w", encoding="utf-8") as f:
        f.write(md)

    tex = make_latex_tables(summary)
    with open(latex_txt, "w", encoding="utf-8") as f:
        f.write(tex)

    print("\n" + "=" * 100)
    print("DONE")
    print("=" * 100)
    print(f"JSON summary:   {summary_json}")
    print(f"Markdown report:{report_md}")
    print(f"LaTeX tables:   {latex_txt}")


if __name__ == "__main__":
    main()
