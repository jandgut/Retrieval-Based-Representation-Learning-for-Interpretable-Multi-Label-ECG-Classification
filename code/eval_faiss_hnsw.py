#!/usr/bin/env python3
import os
import argparse
from typing import Dict, Tuple, Optional, Any

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader

# ---- FAISS ----
try:
    import faiss  # type: ignore
except Exception as e:
    raise ImportError("faiss is required. Install: pip install faiss-cpu  (or faiss-gpu if available)") from e

# ---- Metrics ----
try:
    from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
except Exception as e:
    raise ImportError("scikit-learn is required. Install: pip install scikit-learn") from e


# ----------------------------
# Safe checkpoint loading (PyTorch 2.6+)
# ----------------------------
def safe_torch_load(path: str, device: torch.device) -> Any:
    """
    Tries weights_only=True first (default in PyTorch 2.6),
    falls back to weights_only=False if needed.

    Use only on checkpoints you trust.
    """
    try:
        return torch.load(path, map_location=device)  # uses default weights_only (True in 2.6+)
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


# ----------------------------
# Model loading
# ----------------------------
def load_model(
    arch: str,
    emb_dim: int,
    device: torch.device,
    model_kwargs: Optional[dict] = None,
):
    model_kwargs = model_kwargs or {}

    if arch == "v2":
        from utils.embedding_model import ConvBiLSTMEmbedderV2  # expects (B,12,6,256)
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
        raise ValueError("arch must be 'v1' or 'v2' or 'v3'")

    model.to(device)
    model.eval()
    return model


def load_checkpoint_to_model(model: torch.nn.Module, ckpt_obj: Any):
    sd = _extract_state_dict(ckpt_obj)
    model.load_state_dict(sd, strict=True)


# ----------------------------
# Dataset for embedding
# ----------------------------
class BeatMemmapDataset(Dataset):
    def __init__(self, X_path: str, indices: np.ndarray, copy_x: bool = True):
        self.X = np.load(X_path, mmap_mode="r")  # (N,12,6,256)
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

    sample0 = ds[0]                       # torch.Tensor (12,C,256)
    dummy = sample0.unsqueeze(0).to(device)  # (1,12,C,256)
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


# ----------------------------
# Splits by strat_fold
# ----------------------------
def load_strat_folds(ptbxl_database_csv: str) -> Dict[int, int]:
    df = pd.read_csv(ptbxl_database_csv)
    if "ecg_id" not in df.columns or "strat_fold" not in df.columns:
        raise ValueError("ptbxl_database.csv must contain ecg_id and strat_fold columns.")
    return {int(r.ecg_id): int(r.strat_fold) for r in df.itertuples(index=False)}


def make_split_indices_from_beats(ecg_id_beats: np.ndarray, fold_map: Dict[int, int]):
    folds = np.zeros((ecg_id_beats.shape[0],), dtype=np.int16)
    for i in range(ecg_id_beats.shape[0]):
        eid = int(ecg_id_beats[i])
        f = fold_map.get(eid, -1)
        if f == -1:
            raise RuntimeError(f"ecg_id={eid} not found in fold map.")
        folds[i] = f

    all_idx = np.arange(ecg_id_beats.shape[0], dtype=np.int64)
    train_idx = all_idx[np.isin(folds, np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int16))]
    val_idx = all_idx[np.isin(folds, np.array([9], dtype=np.int16))]
    test_idx = all_idx[np.isin(folds, np.array([10], dtype=np.int16))]
    return train_idx, val_idx, test_idx


# ----------------------------
# FAISS HNSW
# ----------------------------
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
    train_y: np.ndarray,         # (Ntrain,K) uint8
    k: int = 75,
    weight_mode: str = "softmax",
    temperature: float = 0.1,
    ef_search: int = 256,
) -> np.ndarray:
    if hasattr(index, "hnsw"):
        index.hnsw.efSearch = ef_search

    sims, neigh = index.search(query_emb.astype(np.float32, copy=False), k)  # (Nq,k)
    neigh_y = train_y[neigh]  # (Nq,k,K)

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
    w = (w / w_sum)[:, :, None]  # (Nq,k,1)
    scores = (w * neigh_y.astype(np.float32)).sum(axis=1)  # (Nq,K)
    return scores.astype(np.float32)


# ----------------------------
# Aggregation to record-level
# ----------------------------
def aggregate_to_records(
    beat_scores: np.ndarray,      # (Nb,K)
    beat_ecg_id: np.ndarray,      # (Nb,)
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

        chunk = beat_scores[start:end]  # (m,K)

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
    beat_y: np.ndarray,          # (Nb,K)
    beat_ecg_id: np.ndarray,     # (Nb,)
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


# ----------------------------
# Metrics + thresholding
# ----------------------------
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
    """
    Computes:
      - auc_per_tag (NaN for constant tags)
      - auc_macro_valid: macro AUC over NON-constant tags only
      - ap_per_tag (NaN for constant tags)
      - ap_macro_valid: macro Average Precision (PR-AUC) over NON-constant tags only
      - f1_per_tag (NaN for constant tags if thr is provided)
      - f1_macro_valid: macro F1 over NON-constant tags only
      - valid_mask: boolean per tag indicating NON-constant in y_true
    """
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
        # PR-AUC / Average Precision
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
    """One global threshold for all tags; return best macro F1 and threshold (over NON-constant tags only)."""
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


def _print_split_label_stats(name: str, tags: list, y_rec: np.ndarray):
    pos = y_rec.sum(axis=0).astype(int)
    n = int(y_rec.shape[0])
    valid = (y_rec.min(axis=0) != y_rec.max(axis=0))
    const_tags = [tags[i] for i in range(len(tags)) if not valid[i]]

    print(f"\n{name} label stats (record-level):")
    print("  N records:", n)
    print("  Positives per tag:", {tags[i]: int(pos[i]) for i in range(len(tags))})
    print("  Constant tags (excluded from macro_valid):", const_tags if const_tags else "None")


# ----------------------------
# Main evaluation pipeline per model
# ----------------------------
def evaluate_one_model(
    ckpt_path: str,
    refined_prefix: str,
    ptbxl_database_csv: str,
    arch: str,
    emb_dim: int,
    device: torch.device,
    out_dir: str,
    max_train_beats: int,
    seed: int,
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
    force_l2_normalize: bool = False,
    return_results: bool = False,
    score_key: str = "val_f1_macro_valid",   # val_f1_macro_valid | val_auc_macro_valid | val_ap_macro_valid | val_fmax_single
    copy_x: bool = True
):
    os.makedirs(out_dir, exist_ok=True)

    X_path = f"{refined_prefix}_X.npy"
    y_path = f"{refined_prefix}_y.npy"
    ecg_id_path = f"{refined_prefix}_ecg_id.npy"
    tags_path = f"{refined_prefix}_tags.npy"

    tags = np.load(tags_path, allow_pickle=True).tolist()

    beat_y = np.load(y_path, mmap_mode="r")         # (N,K) uint8
    beat_ecg = np.load(ecg_id_path, mmap_mode="r")  # (N,) int32

    fold_map = load_strat_folds(ptbxl_database_csv)
    train_idx, val_idx, test_idx = make_split_indices_from_beats(beat_ecg, fold_map)

    rng = np.random.default_rng(seed)
    if max_train_beats > 0 and len(train_idx) > max_train_beats:
        train_idx = rng.choice(train_idx, size=max_train_beats, replace=False)
        train_idx = np.sort(train_idx)

    print(f"\n=== Evaluating: {os.path.basename(ckpt_path)} ===")
    print(f"Split sizes (beats): train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    print(f"FAISS: HNSW M={hnsw_m} efC={ef_construction} efS={ef_search} k={k} weight={weight_mode} agg={agg}")

    ckpt = safe_torch_load(ckpt_path, device=device)
    model_kwargs = {}
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model_kwargs", None), dict):
        model_kwargs = ckpt["model_kwargs"]

    model = load_model(arch=arch, emb_dim=emb_dim, device=device, model_kwargs=model_kwargs)
    load_checkpoint_to_model(model, ckpt)

    print("Embedding train beats...")
    train_emb = embed_indices(model, X_path, train_idx, device, batch_size, num_workers, amp, force_l2_normalize, copy_x=copy_x)
    print("Embedding val beats...")
    val_emb = embed_indices(model, X_path, val_idx, device, batch_size, num_workers, amp, force_l2_normalize, copy_x=copy_x)
    print("Embedding test beats...")
    test_emb = embed_indices(model, X_path, test_idx, device, batch_size, num_workers, amp, force_l2_normalize, copy_x=copy_x)

    print("Building FAISS HNSW index...")
    index = build_hnsw_index(train_emb, M=hnsw_m, ef_construction=ef_construction, metric="ip")

    train_y = np.asarray(beat_y[train_idx], dtype=np.uint8)

    print("kNN voting on val beats...")
    val_scores_beat = knn_vote_scores(index, val_emb, train_y, k=k, weight_mode=weight_mode, temperature=softmax_temp, ef_search=ef_search)
    print("kNN voting on test beats...")
    test_scores_beat = knn_vote_scores(index, test_emb, train_y, k=k, weight_mode=weight_mode, temperature=softmax_temp, ef_search=ef_search)

    val_ecg = np.asarray(beat_ecg[val_idx], dtype=np.int32)
    test_ecg = np.asarray(beat_ecg[test_idx], dtype=np.int32)

    val_rec_ids, val_rec_scores = aggregate_to_records(val_scores_beat, val_ecg, agg=agg)
    test_rec_ids, test_rec_scores = aggregate_to_records(test_scores_beat, test_ecg, agg=agg)

    val_rec_ids2, val_rec_y = record_labels_from_beats(np.asarray(beat_y[val_idx], dtype=np.uint8), val_ecg)
    test_rec_ids2, test_rec_y = record_labels_from_beats(np.asarray(beat_y[test_idx], dtype=np.uint8), test_ecg)

    assert np.array_equal(val_rec_ids, val_rec_ids2), "VAL record id mismatch between scores and labels!"
    assert np.array_equal(test_rec_ids, test_rec_ids2), "TEST record id mismatch between scores and labels!"

    _print_split_label_stats("VAL", tags, val_rec_y)
    _print_split_label_stats("TEST", tags, test_rec_y)

    thr = tune_thresholds_max_f1(val_rec_y, val_rec_scores, n_grid=200)

    val_metrics = compute_metrics(val_rec_y, val_rec_scores, thr=thr)
    test_metrics = compute_metrics(test_rec_y, test_rec_scores, thr=thr)

    val_fmax, val_fmax_thr = fmax_single_threshold_macro(val_rec_y, val_rec_scores, n_grid=250)

    print("\nRecord-level results:")
    print("Tags:", tags)

    print("\nVAL  AUC per tag:", np.round(val_metrics["auc_per_tag"], 4))
    print("VAL  AUC macro(valid only):", round(val_metrics["auc_macro_valid"], 4))
    print("VAL  AP  per tag:", np.round(val_metrics["ap_per_tag"], 4))
    print("VAL  AP  macro(valid only):", round(val_metrics["ap_macro_valid"], 4))
    print("VAL  F1  per tag:", np.round(val_metrics["f1_per_tag"], 4))
    print("VAL  F1  macro(valid only):", round(val_metrics["f1_macro_valid"], 4))
    print("VAL  thresholds:", np.round(thr, 4))
    print(f"VAL  Fmax(single thr, valid only): {val_fmax:.4f} at thr={val_fmax_thr:.3f}")

    print("\nTEST AUC per tag:", np.round(test_metrics["auc_per_tag"], 4))
    print("TEST AUC macro(valid only):", round(test_metrics["auc_macro_valid"], 4))
    print("TEST AP  per tag:", np.round(test_metrics["ap_per_tag"], 4))
    print("TEST AP  macro(valid only):", round(test_metrics["ap_macro_valid"], 4))
    print("TEST F1  per tag:", np.round(test_metrics["f1_per_tag"], 4))
    print("TEST F1  macro(valid only):", round(test_metrics["f1_macro_valid"], 4))

    base = os.path.splitext(os.path.basename(ckpt_path))[0]
    out_npz = os.path.join(out_dir, f"{base}_faiss_eval.npz")
    np.savez(
        out_npz,
        tags=np.asarray(tags, dtype=object),
        thresholds=thr,
        val_rec_ids=val_rec_ids,
        val_rec_scores=val_rec_scores,
        val_rec_y=val_rec_y,
        test_rec_ids=test_rec_ids,
        test_rec_scores=test_rec_scores,
        test_rec_y=test_rec_y,
        val_auc_per_tag=val_metrics["auc_per_tag"],
        val_auc_macro_valid=np.asarray([val_metrics["auc_macro_valid"]], dtype=np.float32),
        val_ap_per_tag=val_metrics["ap_per_tag"],
        val_ap_macro_valid=np.asarray([val_metrics["ap_macro_valid"]], dtype=np.float32),
        val_f1_per_tag=val_metrics["f1_per_tag"],
        val_f1_macro_valid=np.asarray([val_metrics["f1_macro_valid"]], dtype=np.float32),
        test_auc_per_tag=test_metrics["auc_per_tag"],
        test_auc_macro_valid=np.asarray([test_metrics["auc_macro_valid"]], dtype=np.float32),
        test_ap_per_tag=test_metrics["ap_per_tag"],
        test_ap_macro_valid=np.asarray([test_metrics["ap_macro_valid"]], dtype=np.float32),
        test_f1_per_tag=test_metrics["f1_per_tag"],
        test_f1_macro_valid=np.asarray([test_metrics["f1_macro_valid"]], dtype=np.float32),
        val_valid_mask=np.asarray(val_metrics["valid_mask"], dtype=np.uint8),
        test_valid_mask=np.asarray(test_metrics["valid_mask"], dtype=np.uint8),
        val_fmax_single=np.asarray([val_fmax], dtype=np.float32),
        val_fmax_single_thr=np.asarray([val_fmax_thr], dtype=np.float32),
        cfg=np.asarray([{
            "ckpt": ckpt_path,
            "arch": arch,
            "emb_dim": emb_dim,
            "model_kwargs": model_kwargs,
            "max_train_beats": max_train_beats,
            "hnsw_m": hnsw_m,
            "ef_construction": ef_construction,
            "ef_search": ef_search,
            "k": k,
            "weight_mode": weight_mode,
            "softmax_temp": softmax_temp,
            "agg": agg,
            "force_l2_normalize": force_l2_normalize,
            "copy_x": copy_x,
        }], dtype=object),
    )
    print(f"\nSaved: {out_npz}")

    if score_key == "val_f1_macro_valid":
        score = float(val_metrics["f1_macro_valid"])
    elif score_key == "val_auc_macro_valid":
        score = float(val_metrics["auc_macro_valid"])
    elif score_key == "val_ap_macro_valid":
        score = float(val_metrics["ap_macro_valid"])
    elif score_key == "val_fmax_single":
        score = float(val_fmax)
    else:
        raise ValueError("score_key must be val_f1_macro_valid|val_auc_macro_valid|val_ap_macro_valid|val_fmax_single")

    results = {
        "score_key": score_key,
        "score": score,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_fmax_single": float(val_fmax),
        "val_fmax_single_thr": float(val_fmax_thr),
        "out_npz": out_npz,
    }

    if return_results:
        return results
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refined-prefix", type=str, required=True)
    ap.add_argument("--ptbxl-database-csv", type=str, required=True)

    ap.add_argument("--checkpoints", type=str, required=True,
                    help="Comma-separated list of checkpoint paths, e.g. runs/a/best.pt,runs/c/best.pt")
    ap.add_argument("--arch", type=str, default="v2", choices=["v1", "v2", "v3"])
    ap.add_argument("--emb-dim", type=int, default=128)

    ap.add_argument("--out-dir", type=str, default="runs/faiss_eval")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-amp", action="store_true")

    ap.add_argument("--copy-x", action="store_true",
                    help="Copy memmap slices before torch.from_numpy to silence non-writable warnings.")

    ap.add_argument("--force-l2-normalize", action="store_true",
                    help="Force L2 normalization of embeddings before FAISS (safety if model doesn't normalize).")

    ap.add_argument("--max-train-beats", type=int, default=150000,
                    help="Subsample train beats for index building speed. Set 0 to use all.")
    ap.add_argument("--k", type=int, default=75)
    ap.add_argument("--weight-mode", type=str, default="softmax", choices=["softmax", "uniform", "relu"])
    ap.add_argument("--softmax-temp", type=float, default=0.1)
    ap.add_argument("--agg", type=str, default="mean", choices=["mean", "max", "top20"])

    ap.add_argument("--hnsw-m", type=int, default=32)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef-search", type=int, default=256)

    ap.add_argument("--score-key", type=str, default="val_f1_macro_valid",
                    choices=["val_f1_macro_valid", "val_auc_macro_valid", "val_ap_macro_valid", "val_fmax_single"])

    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not args.no_amp)

    ckpts = [c.strip() for c in args.checkpoints.split(",") if c.strip()]
    if len(ckpts) == 0:
        raise ValueError("No checkpoints provided.")

    for ckpt in ckpts:
        res = evaluate_one_model(
            ckpt_path=ckpt,
            refined_prefix=args.refined_prefix,
            ptbxl_database_csv=args.ptbxl_database_csv,
            arch=args.arch,
            emb_dim=args.emb_dim,
            device=device,
            out_dir=args.out_dir,
            max_train_beats=args.max_train_beats,
            seed=args.seed,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            amp=amp,
            hnsw_m=args.hnsw_m,
            ef_construction=args.ef_construction,
            ef_search=args.ef_search,
            k=args.k,
            weight_mode=args.weight_mode,
            softmax_temp=args.softmax_temp,
            agg=args.agg,
            force_l2_normalize=args.force_l2_normalize,
            return_results=True,
            score_key=args.score_key,
            copy_x=args.copy_x
        )
        print(f"\nSelected score ({res['score_key']}): {res['score']:.4f}")


if __name__ == "__main__":
    main()
