#!/usr/bin/env python3
"""
Clinical Validation Script
==========================
Validates the ECG case-based retrieval system against expert cardiologist
beat-level annotations on the PTB-XL test set.

Pipeline:
  1. Parse doctor's beat-level CSV annotations
  2. Load raw 12-lead signals from PTB-XL (500 Hz)
  3. Segment each signal with overlapping windows → lead-voting delineation
  4. De-duplicate beats across overlapping windows to get a unique, ordered
     beat list per signal (matching the doctor's annotation count)
  5. Refine beats into the 5-part stacked representation (P/PR/QRS/ST/T)
  6. Compare doctor annotations vs PTB-XL proxy labels (inter-rater analysis)
  7. Build FAISS HNSW index from training beats, run kNN retrieval on
     validation beats, compute beat-level & record-level metrics against
     both proxy labels and doctor annotations
  8. Print a structured report suitable for a whitepaper section

Hardcoded paths follow run_external_eval_scheduler.py conventions.
"""

import os
import sys
import re
import ast
import warnings
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

import torch
from torch.utils.data import TensorDataset, DataLoader, Dataset

# ---- FAISS ----
import faiss  # type: ignore

# ---- Metrics ----
from sklearn.metrics import (
    roc_auc_score, f1_score, average_precision_score,
    cohen_kappa_score, classification_report, confusion_matrix,
)

# ---- Project imports ----
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segmentation.models import UNet_3Plus
from segmentation.postprocessing import defragment_prediction
from utils.embedding_model import ECGConvBiLSTMEmbedderV3

# =====================================================================
# PATHS (from run_external_eval_scheduler.py)
# =====================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RELEASE_ROOT = os.path.dirname(PROJECT_ROOT)
DATA_ROOT = os.environ.get("ECG_DATA_ROOT", os.path.join(PROJECT_ROOT, "data"))
PTB_PATH = os.environ.get("PTBXL_DIR", os.path.join(DATA_ROOT, "physionet.org/files/ptb-xl/1.0.3"))
PTBXL_DATABASE_CSV = os.path.join(PTB_PATH, "ptbxl_database.csv")

SEGMENTATION_MODEL_PATH = os.environ.get("ECG_UNET_CKPT", os.path.join(RELEASE_ROOT, "checkpoints", "delineator", "unet_segmentation_model_acc-89.39.pt"))

NORMAL_CKPT = os.path.join(RELEASE_ROOT, "checkpoints", "published", "v3-aug-diff_test_0.7322", "best.pt")

REFINED_PREFIX = os.path.join(
    PROJECT_ROOT, "datasets",
    "ptbxl_ecg_windows_1536_500hz_12lead_v2stack",
)

ANNOTATIONS_DIR = os.environ.get("ECG_ANNOTATIONS_DIR", os.path.join(RELEASE_ROOT, "annotations"))

# Cardiologist beat annotations in the original sheet layout (one row per record, one column per beat)
DOCTOR_CSV = os.path.join(ANNOTATIONS_DIR, "cardiologist_beat_annotations_wide.csv")

MANIFEST_CSV = os.path.join(ANNOTATIONS_DIR, "reader_selection_manifest.csv")

OUT_DIR = os.path.join(PROJECT_ROOT, "validation", "results")

# =====================================================================
# Constants
# =====================================================================
TAGS = ["CD", "HYP", "MI", "NORM", "STTC"]
TAG_TO_IDX = {t: i for i, t in enumerate(TAGS)}
N_TAGS = len(TAGS)

WINDOW_SIZE = 1536
FS = 500

# Segmentation class IDs
QRS_ID = 1
T_ID = 2
P_ID = 3

# Beat refinement defaults (matching refine_into_samplewise_dataset.py)
OUT_LEN = 256
MAX_PRE = 250
MAX_POST = 600
P_MIN, P_MAX = 10, 200
QRS_MIN, QRS_MAX = 20, 120
T_MIN, T_MAX = 20, 400

# Retrieval defaults
EMB_DIM = 128
HNSW_M = 32
EF_CONSTRUCTION = 200
EF_SEARCH = 256
K_NEIGHBORS = 75
WEIGHT_MODE = "softmax"
SOFTMAX_TEMP = 0.1
AGG = "mean"
MAX_TRAIN_BEATS = 150_000
BATCH_SIZE = 256


# =====================================================================
# 1. Parse doctor's CSV
# =====================================================================
def parse_doctor_csv(csv_path: str) -> Dict[int, List[Optional[List[str]]]]:
    """
    Returns {ecg_id: [beat_labels_list, ...]} where each beat_labels_list
    is a sorted list of superclass labels (e.g. ['CD', 'STTC']) or None
    if the doctor marked it as arrhythmia / unclassifiable.
    """
    raw = pd.read_csv(csv_path, header=0, dtype=str)
    records = {}

    for _, row in raw.iterrows():
        identifier = str(row.iloc[0]).strip()
        if not identifier or identifier == "nan":
            continue

        # Extract ecg_id from identifiers like "STTC00116", "MI01769", "MIX00931"
        m = re.search(r"(\d+)$", identifier)
        if not m:
            continue
        ecg_id = int(m.group(1))

        beats = []
        for col_idx in range(1, len(row)):
            val = str(row.iloc[col_idx]).strip()
            if not val or val == "nan":
                continue
            val_lower = val.lower()
            if "arrhythmia" in val_lower:
                beats.append(None)  # arrhythmia beat — excluded from metrics
            else:
                # Parse "CD + STTC + HYP" style labels
                parts = [p.strip().upper() for p in val.split("+")]
                parts = sorted(set(p for p in parts if p in TAGS))
                if parts:
                    beats.append(parts)
                else:
                    beats.append(None)

        if beats:
            records[ecg_id] = beats

    return records


def doctor_beats_to_multihot(beat_labels: List[Optional[List[str]]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert doctor's beat labels to multihot matrix.
    Returns (multihot (N, 5), valid_mask (N,)) where valid_mask=0 for arrhythmia beats.
    """
    n = len(beat_labels)
    mh = np.zeros((n, N_TAGS), dtype=np.uint8)
    valid = np.zeros((n,), dtype=np.uint8)
    for i, labels in enumerate(beat_labels):
        if labels is not None:
            valid[i] = 1
            for lb in labels:
                if lb in TAG_TO_IDX:
                    mh[i, TAG_TO_IDX[lb]] = 1
    return mh, valid


# =====================================================================
# 2. Load PTB-XL metadata
# =====================================================================
def load_ptbxl_metadata(ptb_path: str) -> pd.DataFrame:
    y = pd.read_csv(os.path.join(ptb_path, "ptbxl_database.csv"), index_col="ecg_id")
    y["scp_codes"] = y["scp_codes"].apply(ast.literal_eval)
    return y


def load_diag_agg(ptb_path: str) -> pd.DataFrame:
    agg = pd.read_csv(os.path.join(ptb_path, "scp_statements.csv"), index_col=0)
    return agg[agg["diagnostic"] == 1]


def get_proxy_labels(ptb_path: str, ecg_ids: List[int]) -> Dict[int, List[str]]:
    y = load_ptbxl_metadata(ptb_path)
    agg = load_diag_agg(ptb_path)

    def aggregate_diagnostic(scp_codes: dict) -> List[str]:
        classes = []
        for code in scp_codes.keys():
            if code in agg.index:
                classes.append(agg.loc[code, "diagnostic_class"])
        return sorted(set(classes))

    proxy = {}
    for eid in ecg_ids:
        if eid in y.index:
            proxy[eid] = aggregate_diagnostic(y.loc[eid, "scp_codes"])
        else:
            proxy[eid] = []
    return proxy


# =====================================================================
# 3. Segmentation helpers
# =====================================================================
def extract_non_background_segments(mask_1d: np.ndarray):
    segs = []
    in_seg = False
    cur_cls = 0
    start = 0
    for i, v in enumerate(mask_1d):
        v = int(v)
        if v != 0:
            if not in_seg:
                in_seg = True
                cur_cls = v
                start = i
            elif v != cur_cls:
                segs.append((cur_cls, start, i))
                cur_cls = v
                start = i
        else:
            if in_seg:
                segs.append((cur_cls, start, i))
                in_seg = False
    if in_seg:
        segs.append((cur_cls, start, len(mask_1d)))
    return segs


@torch.inference_mode()
def delineate_with_lead_voting(
    model: torch.nn.Module,
    windows_12lead: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
):
    assert windows_12lead.ndim == 3 and windows_12lead.shape[1] == 12
    Nw, n_leads, L = windows_12lead.shape
    n_classes = 4

    flat = torch.from_numpy(windows_12lead).float().reshape(Nw * n_leads, 1, L)
    loader = DataLoader(
        TensorDataset(flat),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    fused_sum = torch.zeros((Nw, n_classes, L), dtype=torch.float32)
    weight_sum = torch.zeros((Nw,), dtype=torch.float32)

    base = 0
    for (x,) in loader:
        b = x.shape[0]
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu()
        idx = torch.arange(base, base + b) // n_leads
        base += b

        conf = probs.max(dim=1).values.mean(dim=1)
        fused_sum.index_add_(0, idx, probs * conf[:, None, None])
        weight_sum.index_add_(0, idx, conf)

    fused_probs = fused_sum / (weight_sum[:, None, None] + 1e-8)
    fused = torch.argmax(fused_probs, dim=1).numpy().astype(np.int64)

    pred_segments = []
    for i in range(Nw):
        p_defrag = defragment_prediction(fused[i])
        segs = extract_non_background_segments(np.asarray(p_defrag))
        pred_segments.append(segs)

    return pred_segments


# =====================================================================
# 4. Overlapping windowing + beat de-duplication
# =====================================================================
def create_overlapping_windows(sig12: np.ndarray, window_size: int = 1536, stride: int = 384) -> np.ndarray:
    """
    sig12: (12, T)  →  windows: (Nw, 12, window_size)
    stride < window_size gives overlap for de-duplication.
    """
    T = sig12.shape[1]
    starts = list(range(0, T - window_size + 1, stride))
    if not starts or starts[-1] + window_size < T:
        starts.append(max(0, T - window_size))
    starts = sorted(set(starts))

    windows = np.empty((len(starts), 12, window_size), dtype=np.float32)
    for i, s in enumerate(starts):
        windows[i] = sig12[:, s:s + window_size]
    return windows, np.array(starts, dtype=np.int64)


def deduplicate_qrs_beats(
    all_qrs: List[Tuple[int, int]],
    iou_threshold: float = 0.3,
) -> List[Tuple[int, int]]:
    """
    Given a list of (global_start, global_end) QRS segments from
    overlapping windows, de-duplicate by merging overlapping detections.
    Returns sorted, unique QRS intervals.
    """
    if not all_qrs:
        return []

    all_qrs = sorted(all_qrs, key=lambda x: (x[0], x[1]))
    merged = [all_qrs[0]]

    for s, e in all_qrs[1:]:
        ms, me = merged[-1]
        # Check overlap
        inter = max(0, min(me, e) - max(ms, s))
        union = max(me, e) - min(ms, s)
        if union > 0 and inter / union > iou_threshold:
            # Merge: take the intersection center, keep average length
            new_s = (ms + s) // 2
            new_e = (me + e) // 2
            merged[-1] = (new_s, new_e)
        else:
            merged.append((s, e))

    return merged


# =====================================================================
# 5. Beat refinement helpers (from refine_into_samplewise_dataset_full.py)
# =====================================================================
def resample_1d_to_len(x: np.ndarray, out_len: int = 256) -> np.ndarray:
    n = x.shape[0]
    if n == out_len:
        return x.astype(np.float32, copy=False)
    xp = np.linspace(0.0, 1.0, num=n, endpoint=True, dtype=np.float32)
    fp = x.astype(np.float32, copy=False)
    xq = np.linspace(0.0, 1.0, num=out_len, endpoint=True, dtype=np.float32)
    return np.interp(xq, xp, fp).astype(np.float32, copy=False)


def _sorted_segments(segments):
    return sorted(((int(c), int(s), int(e)) for (c, s, e) in segments), key=lambda x: (x[1], x[2]))


def pick_post_segment_strict(segments, anchor_end, target_id, max_post, stop_ids):
    segs = _sorted_segments(segments)
    for cls, s, e in segs:
        if s < anchor_end:
            continue
        gap = s - anchor_end
        if gap > max_post:
            return None
        if cls in stop_ids:
            return None
        if cls == target_id:
            return (s, e)
    return None


def pick_pre_segment_strict(segments, anchor_start, target_id, max_pre, stop_ids):
    segs = _sorted_segments(segments)
    segs = sorted(segs, key=lambda x: (x[2], x[1]), reverse=True)
    for cls, s, e in segs:
        if e > anchor_start:
            continue
        gap = anchor_start - e
        if gap > max_pre:
            return None
        if cls in stop_ids:
            return None
        if cls == target_id:
            return (s, e)
    return None


def duration_ok(s, e, dmin, dmax):
    d = int(e) - int(s)
    return (d >= dmin) and (d <= dmax)


def refine_beat_from_signal(
    sig12: np.ndarray,   # (12, T) full signal
    segments: list,      # [(cls, start, end), ...] for the full signal
    qrs_s: int,
    qrs_e: int,
    out_len: int = 256,
) -> Optional[np.ndarray]:
    """
    Extract a single beat as (12, 6, out_len) tensor.
    Channels 0-2: P, QRS, T waveforms (resampled to out_len)
    Channels 3-5: Binary presence masks for P, QRS, T
    Returns None if QRS duration is invalid.
    """
    if not duration_ok(qrs_s, qrs_e, QRS_MIN, QRS_MAX):
        return None

    p_seg = pick_pre_segment_strict(segments, qrs_s, P_ID, MAX_PRE, (QRS_ID,))
    t_seg = pick_post_segment_strict(segments, qrs_e, T_ID, MAX_POST, (QRS_ID,))

    if p_seg is not None and not duration_ok(p_seg[0], p_seg[1], P_MIN, P_MAX):
        p_seg = None
    if t_seg is not None and not duration_ok(t_seg[0], t_seg[1], T_MIN, T_MAX):
        t_seg = None

    sample = np.zeros((12, 6, out_len), dtype=np.float32)

    # Channel 0: P wave + Channel 3: P mask
    if p_seg is not None:
        ps, pe = int(p_seg[0]), int(p_seg[1])
        if pe - ps >= 2:
            for ld in range(12):
                sample[ld, 0, :] = resample_1d_to_len(sig12[ld, ps:pe], out_len)
            sample[:, 3, :] = 1.0

    # Channel 1: QRS + Channel 4: QRS mask
    if qrs_e - qrs_s >= 2:
        for ld in range(12):
            sample[ld, 1, :] = resample_1d_to_len(sig12[ld, qrs_s:qrs_e], out_len)
        sample[:, 4, :] = 1.0

    # Channel 2: T wave + Channel 5: T mask
    if t_seg is not None:
        ts, te = int(t_seg[0]), int(t_seg[1])
        if te - ts >= 2:
            for ld in range(12):
                sample[ld, 2, :] = resample_1d_to_len(sig12[ld, ts:te], out_len)
            sample[:, 5, :] = 1.0

    return sample


# =====================================================================
# 6. Full pipeline: segment signal → deduplicated ordered beats
# =====================================================================
def segment_and_extract_beats(
    sig12: np.ndarray,          # (12, T) float32
    seg_model: torch.nn.Module,
    device: torch.device,
    overlap_stride: int = 384,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """
    Returns:
      - beats: list of (12, 5, 256) arrays
      - qrs_positions: list of (global_start, global_end)
    """
    T = sig12.shape[1]
    windows, starts = create_overlapping_windows(sig12, WINDOW_SIZE, overlap_stride)

    # Segment all windows
    pred_segments_per_win = delineate_with_lead_voting(
        seg_model, windows, device, batch_size=BATCH_SIZE
    )

    # Collect all QRS in global coordinates
    all_qrs_global = []
    # Also collect ALL segments in global coords for each QRS association
    all_segments_global = []

    for win_idx, (win_start, segs) in enumerate(zip(starts, pred_segments_per_win)):
        if segs is None or len(segs) == 0:
            continue
        global_segs = [(cls, s + int(win_start), e + int(win_start)) for cls, s, e in segs]
        all_segments_global.extend(global_segs)

        for cls, s, e in segs:
            if int(cls) == QRS_ID:
                gs, ge = s + int(win_start), e + int(win_start)
                all_qrs_global.append((gs, ge))

    # De-duplicate QRS
    unique_qrs = deduplicate_qrs_beats(all_qrs_global)

    # Now for each unique QRS, find associated P/T segments from global segment list
    # and extract the beat
    beats = []
    valid_qrs = []
    for qrs_s, qrs_e in unique_qrs:
        beat = refine_beat_from_signal(sig12, all_segments_global, qrs_s, qrs_e, OUT_LEN)
        if beat is not None:
            beats.append(beat)
            valid_qrs.append((qrs_s, qrs_e))

    return beats, valid_qrs


# =====================================================================
# 7. Model loading helpers
# =====================================================================
def _safe_load_state_dict(path: str, device: torch.device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    return state


def safe_torch_load(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:
        return torch.load(path, map_location=device, weights_only=False)


def load_embedder(ckpt_path: str, device: torch.device) -> torch.nn.Module:
    ckpt = safe_torch_load(ckpt_path, device)
    model_kwargs = {}
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model_kwargs", None), dict):
        model_kwargs = ckpt["model_kwargs"]

    defaults = dict(
        in_leads=12, in_ch_per_lead=6, seq_len=256, emb_dim=EMB_DIM,
        conv_widths=(128, 192, 256), lstm_hidden=192, lstm_layers=2, p_drop=0.15,
    )
    defaults.update(model_kwargs)

    model = ECGConvBiLSTMEmbedderV3(**defaults)
    sd = ckpt if not isinstance(ckpt, dict) else ckpt.get("model_state", ckpt.get("state_dict", ckpt))
    if isinstance(sd, dict) and not any(k.startswith("stem.") or k.startswith("proj.") for k in sd):
        # It's the full checkpoint dict, not a state_dict
        for key in ["model_state", "state_dict"]:
            if key in sd:
                sd = sd[key]
                break
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model


# =====================================================================
# 8. Embedding + FAISS retrieval
# =====================================================================
class BeatArrayDataset(Dataset):
    def __init__(self, X: np.ndarray):
        self.X = X  # (N, 12, 5, 256)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i].astype(np.float32, copy=False))


class BeatMemmapDataset(Dataset):
    def __init__(self, X_path: str, indices: np.ndarray):
        self.X = np.load(X_path, mmap_mode="r")
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        return torch.from_numpy(np.array(self.X[idx], dtype=np.float32, copy=True))


@torch.inference_mode()
def embed_beats(model, beats_array: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    ds = BeatArrayDataset(beats_array)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                        pin_memory=(device.type == "cuda"))

    all_embs = []
    for xb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            z, _ = model(xb)
        all_embs.append(z.float().cpu().numpy())

    return np.concatenate(all_embs, axis=0)


@torch.inference_mode()
def embed_from_memmap(model, X_path: str, indices: np.ndarray, device: torch.device,
                      batch_size: int = 256) -> np.ndarray:
    ds = BeatMemmapDataset(X_path, indices)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2,
                        pin_memory=(device.type == "cuda"), persistent_workers=True)

    all_embs = []
    for xb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            z, _ = model(xb)
        all_embs.append(z.float().cpu().numpy())

    return np.concatenate(all_embs, axis=0)


def build_hnsw_index(train_emb: np.ndarray, M: int = 32, ef_construction: int = 200):
    d = train_emb.shape[1]
    index = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(train_emb.astype(np.float32, copy=False))
    return index


def knn_vote_scores(index, query_emb, train_y, k=75, temperature=0.1, ef_search=256):
    if hasattr(index, "hnsw"):
        index.hnsw.efSearch = ef_search

    sims, neigh = index.search(query_emb.astype(np.float32, copy=False), k)
    neigh_y = train_y[neigh]  # (Nq, k, K)

    # Softmax weighting
    sims_stable = sims - sims.max(axis=1, keepdims=True)
    w = np.exp(sims_stable / temperature)
    w_sum = w.sum(axis=1, keepdims=True) + 1e-12
    w = (w / w_sum)[:, :, None]
    scores = (w * neigh_y.astype(np.float32)).sum(axis=1)
    return scores.astype(np.float32)


# =====================================================================
# 9. Metric computation
# =====================================================================
def compute_metrics_multilabel(y_true, y_score, tags, thr=None):
    K = y_true.shape[1]
    valid = (y_true.min(axis=0) != y_true.max(axis=0))

    aucs = np.full((K,), np.nan, dtype=np.float32)
    aps = np.full((K,), np.nan, dtype=np.float32)

    for k in range(K):
        if valid[k]:
            try:
                aucs[k] = roc_auc_score(y_true[:, k], y_score[:, k])
            except ValueError:
                pass
            try:
                aps[k] = average_precision_score(y_true[:, k], y_score[:, k])
            except ValueError:
                pass

    out = {
        "valid_mask": valid,
        "auc_per_tag": aucs,
        "auc_macro": float(np.nanmean(aucs)),
        "ap_per_tag": aps,
        "ap_macro": float(np.nanmean(aps)),
    }

    if thr is not None:
        y_pred = (y_score >= thr[None, :]).astype(np.uint8)
        f1s = np.full((K,), np.nan, dtype=np.float32)
        for k in range(K):
            if valid[k]:
                f1s[k] = f1_score(y_true[:, k], y_pred[:, k], zero_division=0)
        out["f1_per_tag"] = f1s
        out["f1_macro"] = float(np.nanmean(f1s))
        out["y_pred"] = y_pred

    return out


def tune_thresholds_max_f1(y_true, y_score, n_grid=200):
    K = y_true.shape[1]
    thr = np.zeros((K,), dtype=np.float32)
    grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float32)
    for k in range(K):
        best_f1 = -1.0
        best_t = 0.5
        for t in grid:
            pred = (y_score[:, k] >= t).astype(np.uint8)
            f = f1_score(y_true[:, k], pred, zero_division=0)
            if f > best_f1:
                best_f1 = f
                best_t = t
        thr[k] = best_t
    return thr


def aggregate_beat_scores_to_record(beat_scores, beat_ecg_ids, agg="mean"):
    order = np.argsort(beat_ecg_ids)
    beat_scores = beat_scores[order]
    beat_ecg_ids = beat_ecg_ids[order]

    rec_ids = []
    rec_scores = []
    start = 0
    n = len(beat_ecg_ids)
    while start < n:
        cur_id = beat_ecg_ids[start]
        end = start + 1
        while end < n and beat_ecg_ids[end] == cur_id:
            end += 1
        block = beat_scores[start:end]
        if agg == "mean":
            rec_scores.append(block.mean(axis=0))
        elif agg == "max":
            rec_scores.append(block.max(axis=0))
        else:
            rec_scores.append(block.mean(axis=0))
        rec_ids.append(cur_id)
        start = end

    return np.array(rec_ids), np.array(rec_scores)


# =====================================================================
# 10. Inter-rater analysis: doctor vs proxy labels
# =====================================================================
def analyze_doctor_vs_proxy(
    doctor_annotations: Dict[int, List[Optional[List[str]]]],
    proxy_labels: Dict[int, List[str]],
):
    """
    Analyze agreement between doctor's beat-level annotations
    and PTB-XL proxy (record-level) labels.
    """
    results = {
        "n_signals": 0,
        "n_beats_total": 0,
        "n_beats_valid": 0,
        "n_arrhythmia_beats": 0,
        "record_agreement": [],
        "record_details": [],
    }

    for ecg_id, beats in doctor_annotations.items():
        proxy = proxy_labels.get(ecg_id, [])
        proxy_set = set(proxy)

        n_beats = len(beats)
        n_valid = sum(1 for b in beats if b is not None)
        n_arrhythmia = n_beats - n_valid

        # Record-level: doctor's "majority vote" across beats
        doctor_label_counts = {}
        for b in beats:
            if b is not None:
                key = frozenset(b)
                doctor_label_counts[key] = doctor_label_counts.get(key, 0) + 1

        # Doctor's unique labels across all valid beats (union)
        doctor_all_labels = set()
        for b in beats:
            if b is not None:
                doctor_all_labels.update(b)

        # Agreement: do doctor's labels match proxy?
        agreement = (doctor_all_labels == proxy_set)
        partial_overlap = bool(doctor_all_labels & proxy_set)

        results["n_signals"] += 1
        results["n_beats_total"] += n_beats
        results["n_beats_valid"] += n_valid
        results["n_arrhythmia_beats"] += n_arrhythmia
        results["record_agreement"].append(agreement)
        results["record_details"].append({
            "ecg_id": ecg_id,
            "n_beats": n_beats,
            "n_valid": n_valid,
            "n_arrhythmia": n_arrhythmia,
            "proxy_labels": sorted(proxy_set),
            "doctor_labels": sorted(doctor_all_labels),
            "exact_match": agreement,
            "partial_overlap": partial_overlap,
        })

    results["exact_match_rate"] = np.mean(results["record_agreement"]) if results["record_agreement"] else 0.0

    # Per-tag agreement (record-level)
    for tag in TAGS:
        proxy_pos = sum(1 for d in results["record_details"] if tag in d["proxy_labels"])
        doctor_pos = sum(1 for d in results["record_details"] if tag in d["doctor_labels"])
        both_pos = sum(1 for d in results["record_details"]
                       if tag in d["proxy_labels"] and tag in d["doctor_labels"])
        results[f"{tag}_proxy_pos"] = proxy_pos
        results[f"{tag}_doctor_pos"] = doctor_pos
        results[f"{tag}_agreement"] = both_pos

    return results


# =====================================================================
# 11. MAIN
# =====================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Step 1: Parse doctor's annotations ----
    print("\n" + "=" * 70)
    print("STEP 1: Parsing doctor's beat-level annotations")
    print("=" * 70)
    doctor_annotations = parse_doctor_csv(DOCTOR_CSV)
    print(f"Parsed {len(doctor_annotations)} annotated signals")
    total_beats_doc = sum(len(b) for b in doctor_annotations.values())
    total_arrhythmia = sum(1 for beats in doctor_annotations.values()
                          for b in beats if b is None)
    print(f"Total annotated beats: {total_beats_doc}")
    print(f"Arrhythmia beats (excluded from metrics): {total_arrhythmia}")

    ecg_ids = sorted(doctor_annotations.keys())

    # ---- Step 2: Load proxy labels ----
    print("\n" + "=" * 70)
    print("STEP 2: Loading PTB-XL proxy labels")
    print("=" * 70)
    proxy_labels = get_proxy_labels(PTB_PATH, ecg_ids)

    # ---- Step 3: Inter-rater analysis (doctor vs proxy) ----
    print("\n" + "=" * 70)
    print("STEP 3: Doctor vs proxy label agreement analysis")
    print("=" * 70)
    agreement = analyze_doctor_vs_proxy(doctor_annotations, proxy_labels)

    # ---- Step 4: Load segmentation model ----
    print("\n" + "=" * 70)
    print("STEP 4: Loading segmentation model & processing signals")
    print("=" * 70)
    seg_model = UNet_3Plus(in_channels=1, n_classes=4)
    seg_model.load_state_dict(_safe_load_state_dict(SEGMENTATION_MODEL_PATH, device))
    seg_model.to(device).eval()
    print("Segmentation model loaded.")

    # ---- Step 5: Segment signals and extract beats ----
    print("Segmenting signals with overlapping windows and extracting beats...")

    all_beats = []          # list of (12, 5, 256) arrays
    all_beat_ecg_ids = []   # ecg_id per beat
    all_beat_doc_labels = []  # doctor's label per beat (or None)
    all_beat_proxy_mh = []   # proxy multihot per beat

    alignment_report = []

    y_meta = load_ptbxl_metadata(PTB_PATH)

    for ecg_id in tqdm(ecg_ids, desc="Segmenting signals"):
        # Load signal
        if ecg_id not in y_meta.index:
            print(f"  WARNING: ecg_id {ecg_id} not in PTB-XL metadata, skipping")
            continue
        filename_hr = y_meta.loc[ecg_id, "filename_hr"]
        rec_path = os.path.join(PTB_PATH, filename_hr)
        sig, meta = wfdb.rdsamp(rec_path)
        sig12 = np.asarray(sig, dtype=np.float32).T  # (12, T)

        # Segment and extract beats
        beats, qrs_positions = segment_and_extract_beats(sig12, seg_model, device)

        doctor_beats = doctor_annotations[ecg_id]
        n_doc = len(doctor_beats)
        n_seg = len(beats)

        alignment_report.append({
            "ecg_id": ecg_id,
            "doctor_beats": n_doc,
            "segmented_beats": n_seg,
            "match": n_doc == n_seg,
        })

        # If counts don't match, truncate to the shorter
        n_use = min(n_doc, n_seg)

        proxy = proxy_labels.get(ecg_id, [])
        proxy_mh = np.zeros((N_TAGS,), dtype=np.uint8)
        for lb in proxy:
            if lb in TAG_TO_IDX:
                proxy_mh[TAG_TO_IDX[lb]] = 1

        for i in range(n_use):
            all_beats.append(beats[i])
            all_beat_ecg_ids.append(ecg_id)
            all_beat_doc_labels.append(doctor_beats[i])
            all_beat_proxy_mh.append(proxy_mh.copy())

    del seg_model
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # Stack arrays
    X_val = np.stack(all_beats, axis=0)  # (N_val_beats, 12, 6, 256)
    ecg_ids_val = np.array(all_beat_ecg_ids, dtype=np.int32)
    proxy_mh_val = np.stack(all_beat_proxy_mh, axis=0)  # (N, 5)

    # Doctor multihot + valid mask
    doc_mh_val, doc_valid = doctor_beats_to_multihot(all_beat_doc_labels)

    print(f"\nTotal validation beats: {len(all_beats)}")
    print(f"Valid (non-arrhythmia) beats: {int(doc_valid.sum())}")

    # ---- Step 6: Load embedding model & train data ----
    print("\n" + "=" * 70)
    print("STEP 5: Loading embedder and building FAISS index from training data")
    print("=" * 70)

    embedder = load_embedder(NORMAL_CKPT, device)
    print("Embedder loaded.")

    # Load training data indices
    X_train_path = f"{REFINED_PREFIX}_X.npy"
    y_train_path = f"{REFINED_PREFIX}_y.npy"
    ecg_id_train_path = f"{REFINED_PREFIX}_ecg_id.npy"

    beat_y_all = np.load(y_train_path, mmap_mode="r")
    beat_ecg_all = np.load(ecg_id_train_path, mmap_mode="r")

    # Use strat_fold to get training split
    fold_df = pd.read_csv(PTBXL_DATABASE_CSV)
    fold_map = {int(r.ecg_id): int(r.strat_fold) for r in fold_df.itertuples(index=False)}

    folds = np.zeros((beat_ecg_all.shape[0],), dtype=np.int16)
    for i in range(beat_ecg_all.shape[0]):
        eid = int(beat_ecg_all[i])
        folds[i] = fold_map.get(eid, -1)

    all_idx = np.arange(beat_ecg_all.shape[0], dtype=np.int64)
    train_idx = all_idx[np.isin(folds, np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int16))]
    val_idx = all_idx[np.isin(folds, np.array([9], dtype=np.int16))]

    rng = np.random.default_rng(42)
    if MAX_TRAIN_BEATS > 0 and len(train_idx) > MAX_TRAIN_BEATS:
        train_idx = rng.choice(train_idx, size=MAX_TRAIN_BEATS, replace=False)
        train_idx = np.sort(train_idx)

    print(f"Training beats: {len(train_idx)}")
    print(f"PTB-XL val beats (fold 9): {len(val_idx)}")

    # Embed training data
    print("Embedding training beats...")
    train_emb = embed_from_memmap(embedder, X_train_path, train_idx, device, BATCH_SIZE)

    # Embed PTB-XL val data (for threshold tuning)
    print("Embedding PTB-XL val beats (fold 9)...")
    val_emb = embed_from_memmap(embedder, X_train_path, val_idx, device, BATCH_SIZE)

    # Build FAISS index
    print("Building FAISS HNSW index...")
    index = build_hnsw_index(train_emb, M=HNSW_M, ef_construction=EF_CONSTRUCTION)

    train_y = np.asarray(beat_y_all[train_idx], dtype=np.uint8)

    # ---- Tune thresholds on PTB-XL val fold ----
    print("kNN voting on PTB-XL val beats (fold 9) for threshold tuning...")
    val_scores_beat = knn_vote_scores(index, val_emb, train_y, k=K_NEIGHBORS,
                                       temperature=SOFTMAX_TEMP, ef_search=EF_SEARCH)
    val_ecg = np.asarray(beat_ecg_all[val_idx], dtype=np.int32)
    val_rec_ids, val_rec_scores = aggregate_beat_scores_to_record(val_scores_beat, val_ecg, AGG)

    # Record-level labels for val
    val_beat_y = np.asarray(beat_y_all[val_idx], dtype=np.uint8)
    val_order = np.argsort(val_ecg)
    val_ecg_sorted = val_ecg[val_order]
    val_y_sorted = val_beat_y[val_order]
    val_rec_y_list = []
    val_rec_ids_check = []
    start = 0
    while start < len(val_ecg_sorted):
        cur = val_ecg_sorted[start]
        end = start + 1
        while end < len(val_ecg_sorted) and val_ecg_sorted[end] == cur:
            end += 1
        val_rec_y_list.append(val_y_sorted[start])  # all beats same label for a record
        val_rec_ids_check.append(cur)
        start = end
    val_rec_y = np.array(val_rec_y_list, dtype=np.uint8)

    thr = tune_thresholds_max_f1(val_rec_y, val_rec_scores)
    print(f"Tuned thresholds: {dict(zip(TAGS, np.round(thr, 3)))}")

    # ---- Step 7: kNN inference on doctor-annotated beats ----
    print("\n" + "=" * 70)
    print("STEP 6: kNN retrieval on doctor-annotated validation beats")
    print("=" * 70)

    print("Embedding validation beats...")
    val_query_emb = embed_beats(embedder, X_val, device, BATCH_SIZE)

    print("kNN voting on validation beats...")
    val_query_scores = knn_vote_scores(index, val_query_emb, train_y, k=K_NEIGHBORS,
                                        temperature=SOFTMAX_TEMP, ef_search=EF_SEARCH)

    # ---- Step 8: Compute metrics ----
    print("\n" + "=" * 70)
    print("STEP 7: Computing metrics")
    print("=" * 70)

    # TAGS from the training dataset
    tags_train = np.load(f"{REFINED_PREFIX}_tags.npy", allow_pickle=True).tolist()
    print(f"Training tags order: {tags_train}")
    print(f"Validation tags order: {TAGS}")

    # Re-order scores to match our TAGS if needed
    tag_reorder = None
    if tags_train != TAGS:
        tag_reorder = [tags_train.index(t) for t in TAGS]
        val_query_scores = val_query_scores[:, tag_reorder]
        thr = thr[tag_reorder]

    # ----- Beat-level metrics vs doctor -----
    valid_mask = doc_valid.astype(bool)
    doc_mh_valid = doc_mh_val[valid_mask]
    scores_valid = val_query_scores[valid_mask]
    proxy_mh_valid = proxy_mh_val[valid_mask]
    ecg_ids_valid = ecg_ids_val[valid_mask]

    # Beat-level vs doctor
    beat_metrics_doc = compute_metrics_multilabel(doc_mh_valid, scores_valid, TAGS, thr=thr)

    # Beat-level vs proxy
    beat_metrics_proxy = compute_metrics_multilabel(proxy_mh_valid, scores_valid, TAGS, thr=thr)

    # ----- Record-level metrics -----
    rec_ids_clin, rec_scores_clin = aggregate_beat_scores_to_record(
        scores_valid, ecg_ids_valid, AGG
    )

    # Record-level doctor labels (majority per record)
    rec_doc_mh = []
    rec_proxy_mh = []
    for rid in rec_ids_clin:
        mask_r = ecg_ids_valid == rid
        rec_doc_mh.append(doc_mh_valid[mask_r][0])  # all beats share same proxy, doctor may differ
        # For doctor: take union of all beat labels
        beat_union = doc_mh_valid[mask_r].max(axis=0)
        rec_doc_mh[-1] = beat_union
        rec_proxy_mh.append(proxy_mh_valid[mask_r][0])
    rec_doc_mh = np.array(rec_doc_mh, dtype=np.uint8)
    rec_proxy_mh = np.array(rec_proxy_mh, dtype=np.uint8)

    rec_metrics_doc = compute_metrics_multilabel(rec_doc_mh, rec_scores_clin, TAGS, thr=thr)
    rec_metrics_proxy = compute_metrics_multilabel(rec_proxy_mh, rec_scores_clin, TAGS, thr=thr)

    # ----- Signal-level majority-vote prediction -----
    # Per-beat hard predictions → for each signal, vote = fraction of beats positive → threshold at 0.5
    beat_hard_preds = (scores_valid >= thr[None, :]).astype(np.uint8)  # (N_valid_beats, K)

    sig_vote_ids = []
    sig_vote_pred = []
    sig_vote_doc_mh = []
    sig_vote_proxy_mh = []
    sig_vote_scores = []  # mean soft score per signal (for AUC)

    for rid in np.unique(ecg_ids_valid):
        mask_r = ecg_ids_valid == rid
        beat_preds_r = beat_hard_preds[mask_r]  # (n_beats_signal, K)
        beat_scores_r = scores_valid[mask_r]    # (n_beats_signal, K)
        n_beats_r = beat_preds_r.shape[0]

        # Majority vote: fraction of beats predicting positive per tag
        vote_frac = beat_preds_r.mean(axis=0)  # (K,)
        # Final signal prediction: positive if >50% of beats predict positive
        sig_pred = (vote_frac >= 0.5).astype(np.uint8)

        sig_vote_ids.append(int(rid))
        sig_vote_pred.append(sig_pred)
        sig_vote_scores.append(beat_scores_r.mean(axis=0))
        # Doctor ground truth: union of all beat labels for this signal
        sig_vote_doc_mh.append(doc_mh_valid[mask_r].max(axis=0))
        sig_vote_proxy_mh.append(proxy_mh_valid[mask_r][0])

    sig_vote_ids = np.array(sig_vote_ids, dtype=np.int32)
    sig_vote_pred = np.array(sig_vote_pred, dtype=np.uint8)
    sig_vote_scores = np.array(sig_vote_scores, dtype=np.float32)
    sig_vote_doc_mh = np.array(sig_vote_doc_mh, dtype=np.uint8)
    sig_vote_proxy_mh = np.array(sig_vote_proxy_mh, dtype=np.uint8)

    # Compute signal-level metrics with vote predictions
    sig_metrics_doc = compute_metrics_multilabel(sig_vote_doc_mh, sig_vote_scores, TAGS, thr=thr)
    sig_metrics_proxy = compute_metrics_multilabel(sig_vote_proxy_mh, sig_vote_scores, TAGS, thr=thr)

    # Also compute F1 directly from majority-vote hard predictions (no threshold on scores)
    sig_vote_f1_doc = np.full((N_TAGS,), np.nan, dtype=np.float32)
    sig_vote_f1_proxy = np.full((N_TAGS,), np.nan, dtype=np.float32)
    for k in range(N_TAGS):
        if sig_vote_doc_mh[:, k].min() != sig_vote_doc_mh[:, k].max():
            sig_vote_f1_doc[k] = f1_score(sig_vote_doc_mh[:, k], sig_vote_pred[:, k], zero_division=0)
        if sig_vote_proxy_mh[:, k].min() != sig_vote_proxy_mh[:, k].max():
            sig_vote_f1_proxy[k] = f1_score(sig_vote_proxy_mh[:, k], sig_vote_pred[:, k], zero_division=0)

    # =====================================================================
    # PRINT REPORT
    # =====================================================================
    print("\n")
    print("=" * 80)
    print("  CLINICAL VALIDATION REPORT")
    print("  Case-Based Retrieval ECG Classification System")
    print("=" * 80)

    print("\n--- 1. DATASET OVERVIEW ---")
    print(f"Number of annotated signals: {len(doctor_annotations)}")
    print(f"Total beat-level annotations: {total_beats_doc}")
    print(f"Arrhythmia beats (excluded): {total_arrhythmia}")
    print(f"Valid beats used for evaluation: {int(doc_valid.sum())}")
    print(f"Diagnostic superclasses evaluated: {TAGS}")
    print(f"Source dataset: PTB-XL (test fold, strat_fold=10)")
    print(f"Sampling frequency: {FS} Hz")
    print(f"Embedding model: ECGConvBiLSTMEmbedderV3 (checkpoint: {os.path.basename(NORMAL_CKPT)})")
    print(f"Retrieval method: FAISS HNSW (M={HNSW_M}, k={K_NEIGHBORS}, softmax τ={SOFTMAX_TEMP})")

    print("\n--- 2. SEGMENTATION ALIGNMENT ---")
    print(f"{'ECG ID':>8}  {'Doctor':>8}  {'Segmented':>10}  {'Match':>6}")
    print("-" * 40)
    n_match = 0
    n_total_align = 0
    for ar in alignment_report:
        match_str = "✓" if ar["match"] else "✗"
        print(f"{ar['ecg_id']:>8}  {ar['doctor_beats']:>8}  {ar['segmented_beats']:>10}  {match_str:>6}")
        n_match += int(ar["match"])
        n_total_align += 1
    print(f"\nExact beat-count match: {n_match}/{n_total_align} signals "
          f"({100*n_match/max(1,n_total_align):.1f}%)")

    print("\n--- 3. INTER-ANNOTATOR AGREEMENT: DOCTOR vs PTB-XL PROXY LABELS ---")
    print(f"Record-level exact match rate: {agreement['exact_match_rate']*100:.1f}%")
    print(f"\n{'Tag':>6}  {'Proxy+':>8}  {'Doctor+':>9}  {'Both+':>7}")
    print("-" * 35)
    for tag in TAGS:
        print(f"{tag:>6}  {agreement[f'{tag}_proxy_pos']:>8}  "
              f"{agreement[f'{tag}_doctor_pos']:>9}  {agreement[f'{tag}_agreement']:>7}")

    # Detailed disagreements
    print("\nDetailed record-level disagreements:")
    print(f"{'ECG ID':>8}  {'Proxy':>25}  {'Doctor':>25}  {'Type':>10}")
    print("-" * 75)
    for d in agreement["record_details"]:
        if not d["exact_match"]:
            ptype = "partial" if d["partial_overlap"] else "complete"
            print(f"{d['ecg_id']:>8}  {str(d['proxy_labels']):>25}  "
                  f"{str(d['doctor_labels']):>25}  {ptype:>10}")

    # Per-tag Cohen's kappa (record-level binary)
    print("\nPer-tag Cohen's kappa (record-level, doctor vs proxy):")
    for tag in TAGS:
        y_proxy = np.array([1 if tag in d["proxy_labels"] else 0 for d in agreement["record_details"]])
        y_doc = np.array([1 if tag in d["doctor_labels"] else 0 for d in agreement["record_details"]])
        if y_proxy.min() == y_proxy.max() and y_doc.min() == y_doc.max():
            kappa = float("nan")
        else:
            kappa = cohen_kappa_score(y_proxy, y_doc)
        print(f"  {tag}: κ = {kappa:.3f}" if not np.isnan(kappa) else f"  {tag}: κ = N/A (constant)")

    print("\n--- 4. BEAT-LEVEL RETRIEVAL METRICS vs DOCTOR ANNOTATIONS ---")
    print(f"{'Tag':>6}  {'AUC':>8}  {'AP':>8}  {'F1':>8}  {'Thr':>6}")
    print("-" * 42)
    for i, tag in enumerate(TAGS):
        print(f"{tag:>6}  {beat_metrics_doc['auc_per_tag'][i]:>8.4f}  "
              f"{beat_metrics_doc['ap_per_tag'][i]:>8.4f}  "
              f"{beat_metrics_doc['f1_per_tag'][i]:>8.4f}  {thr[i]:>6.3f}")
    print(f"{'Macro':>6}  {beat_metrics_doc['auc_macro']:>8.4f}  "
          f"{beat_metrics_doc['ap_macro']:>8.4f}  {beat_metrics_doc['f1_macro']:>8.4f}")

    print("\n--- 5. BEAT-LEVEL RETRIEVAL METRICS vs PROXY LABELS ---")
    print(f"{'Tag':>6}  {'AUC':>8}  {'AP':>8}  {'F1':>8}")
    print("-" * 36)
    for i, tag in enumerate(TAGS):
        print(f"{tag:>6}  {beat_metrics_proxy['auc_per_tag'][i]:>8.4f}  "
              f"{beat_metrics_proxy['ap_per_tag'][i]:>8.4f}  "
              f"{beat_metrics_proxy['f1_per_tag'][i]:>8.4f}")
    print(f"{'Macro':>6}  {beat_metrics_proxy['auc_macro']:>8.4f}  "
          f"{beat_metrics_proxy['ap_macro']:>8.4f}  {beat_metrics_proxy['f1_macro']:>8.4f}")

    print("\n--- 6. RECORD-LEVEL RETRIEVAL METRICS vs DOCTOR ANNOTATIONS ---")
    print(f"Number of records: {len(rec_ids_clin)}")
    print(f"{'Tag':>6}  {'AUC':>8}  {'AP':>8}  {'F1':>8}")
    print("-" * 36)
    for i, tag in enumerate(TAGS):
        print(f"{tag:>6}  {rec_metrics_doc['auc_per_tag'][i]:>8.4f}  "
              f"{rec_metrics_doc['ap_per_tag'][i]:>8.4f}  "
              f"{rec_metrics_doc['f1_per_tag'][i]:>8.4f}")
    print(f"{'Macro':>6}  {rec_metrics_doc['auc_macro']:>8.4f}  "
          f"{rec_metrics_doc['ap_macro']:>8.4f}  {rec_metrics_doc['f1_macro']:>8.4f}")

    print("\n--- 7. RECORD-LEVEL RETRIEVAL METRICS vs PROXY LABELS ---")
    print(f"{'Tag':>6}  {'AUC':>8}  {'AP':>8}  {'F1':>8}")
    print("-" * 36)
    for i, tag in enumerate(TAGS):
        print(f"{tag:>6}  {rec_metrics_proxy['auc_per_tag'][i]:>8.4f}  "
              f"{rec_metrics_proxy['ap_per_tag'][i]:>8.4f}  "
              f"{rec_metrics_proxy['f1_per_tag'][i]:>8.4f}")
    print(f"{'Macro':>6}  {rec_metrics_proxy['auc_macro']:>8.4f}  "
          f"{rec_metrics_proxy['ap_macro']:>8.4f}  {rec_metrics_proxy['f1_macro']:>8.4f}")

    print("\n--- 8. SIGNAL-LEVEL MAJORITY-VOTE PREDICTION ---")
    print("Method: per-beat hard predictions (thresholded) → majority vote across beats per signal")
    print(f"Number of signals: {len(sig_vote_ids)}")
    print(f"\n{'Tag':>6}  {'AUC':>8}  {'AP':>8}  {'F1(thr)':>8}  {'F1(vote)':>9}  {'Doc+':>5}  {'Pred+':>6}")
    print("-" * 58)
    for i, tag in enumerate(TAGS):
        n_doc_pos = int(sig_vote_doc_mh[:, i].sum())
        n_pred_pos = int(sig_vote_pred[:, i].sum())
        auc_v = sig_metrics_doc['auc_per_tag'][i]
        ap_v = sig_metrics_doc['ap_per_tag'][i]
        f1_thr = sig_metrics_doc['f1_per_tag'][i] if 'f1_per_tag' in sig_metrics_doc else np.nan
        f1_vote = sig_vote_f1_doc[i]
        print(f"{tag:>6}  {auc_v:>8.4f}  {ap_v:>8.4f}  {f1_thr:>8.4f}  {f1_vote:>9.4f}  {n_doc_pos:>5}  {n_pred_pos:>6}")
    print(f"{'Macro':>6}  {sig_metrics_doc['auc_macro']:>8.4f}  "
          f"{sig_metrics_doc['ap_macro']:>8.4f}  "
          f"{float(np.nanmean(sig_metrics_doc.get('f1_per_tag', [np.nan]))):>8.4f}  "
          f"{float(np.nanmean(sig_vote_f1_doc)):>9.4f}")

    print(f"\nSignal-level majority-vote vs PROXY labels:")
    print(f"{'Tag':>6}  {'AUC':>8}  {'AP':>8}  {'F1(vote)':>9}  {'Proxy+':>7}  {'Pred+':>6}")
    print("-" * 50)
    for i, tag in enumerate(TAGS):
        n_proxy_pos = int(sig_vote_proxy_mh[:, i].sum())
        n_pred_pos = int(sig_vote_pred[:, i].sum())
        print(f"{tag:>6}  {sig_metrics_proxy['auc_per_tag'][i]:>8.4f}  "
              f"{sig_metrics_proxy['ap_per_tag'][i]:>8.4f}  "
              f"{sig_vote_f1_proxy[i]:>9.4f}  {n_proxy_pos:>7}  {n_pred_pos:>6}")
    print(f"{'Macro':>6}  {sig_metrics_proxy['auc_macro']:>8.4f}  "
          f"{sig_metrics_proxy['ap_macro']:>8.4f}  "
          f"{float(np.nanmean(sig_vote_f1_proxy)):>9.4f}")

    # Per-signal detailed predictions table
    print(f"\nPer-signal prediction detail (majority vote):")
    print(f"{'ECG ID':>8}  {'Doctor labels':>30}  {'Predicted labels':>30}  {'Match':>6}")
    print("-" * 80)
    n_sig_correct = 0
    for idx, rid in enumerate(sig_vote_ids):
        doc_tags = [TAGS[k] for k in range(N_TAGS) if sig_vote_doc_mh[idx, k] == 1]
        pred_tags = [TAGS[k] for k in range(N_TAGS) if sig_vote_pred[idx, k] == 1]
        match = (doc_tags == pred_tags)
        n_sig_correct += int(match)
        match_str = "✓" if match else "✗"
        print(f"{rid:>8}  {str(doc_tags):>30}  {str(pred_tags):>30}  {match_str:>6}")
    print(f"\nExact signal-level match: {n_sig_correct}/{len(sig_vote_ids)} "
          f"({100*n_sig_correct/max(1,len(sig_vote_ids)):.1f}%)")

    # ---- Confusion-style analysis: per-tag doctor vs retrieval prediction ----
    print("\n--- 9. CONFUSION ANALYSIS: RETRIEVAL PREDICTIONS vs DOCTOR (beat-level) ---")
    if "y_pred" in beat_metrics_doc:
        y_pred_doc = beat_metrics_doc["y_pred"]
        for i, tag in enumerate(TAGS):
            if not beat_metrics_doc["valid_mask"][i]:
                print(f"\n{tag}: skipped (constant in ground truth)")
                continue
            cm = confusion_matrix(doc_mh_valid[:, i], y_pred_doc[:, i], labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            sens = tp / max(1, tp + fn)
            spec = tn / max(1, tn + fp)
            ppv = tp / max(1, tp + fp)
            npv = tn / max(1, tn + fn)
            print(f"\n{tag}:")
            print(f"  TP={tp:>4}  FP={fp:>4}  FN={fn:>4}  TN={tn:>4}")
            print(f"  Sensitivity={sens:.3f}  Specificity={spec:.3f}  PPV={ppv:.3f}  NPV={npv:.3f}")

    # ---- Beat-level heterogeneity analysis ----
    print("\n--- 10. INTRA-SIGNAL BEAT HETEROGENEITY (DOCTOR) ---")
    print("Signals where doctor assigned different labels to different beats:")
    heterogeneous = 0
    for ecg_id in ecg_ids:
        beats = doctor_annotations[ecg_id]
        valid_beats = [tuple(sorted(b)) for b in beats if b is not None]
        unique_patterns = set(valid_beats)
        if len(unique_patterns) > 1:
            heterogeneous += 1
            print(f"  ECG {ecg_id}: {len(unique_patterns)} unique patterns across {len(valid_beats)} valid beats")
            for p in sorted(unique_patterns):
                cnt = valid_beats.count(p)
                print(f"    {list(p)}: {cnt} beats")
    print(f"\nHeterogeneous signals: {heterogeneous}/{len(ecg_ids)} ({100*heterogeneous/max(1,len(ecg_ids)):.1f}%)")

    # ---- Summary statistics ----
    print("\n--- 11. SUMMARY ---")
    print(f"Doctor-Proxy agreement (record-level exact match): {agreement['exact_match_rate']*100:.1f}%")
    print(f"Beat-level macro AUC  vs doctor: {beat_metrics_doc['auc_macro']:.4f}")
    print(f"Beat-level macro AP   vs doctor: {beat_metrics_doc['ap_macro']:.4f}")
    print(f"Beat-level macro F1   vs doctor: {beat_metrics_doc['f1_macro']:.4f}")
    print(f"Record-level macro AUC vs doctor: {rec_metrics_doc['auc_macro']:.4f}")
    print(f"Record-level macro AP  vs doctor: {rec_metrics_doc['ap_macro']:.4f}")
    print(f"Record-level macro F1  vs doctor: {rec_metrics_doc['f1_macro']:.4f}")
    print(f"Signal-level vote macro F1 vs doctor: {float(np.nanmean(sig_vote_f1_doc)):.4f}")
    print(f"Signal-level vote exact match:   {100*n_sig_correct/max(1,len(sig_vote_ids)):.1f}%")
    print(f"Beat-level macro AUC  vs proxy:  {beat_metrics_proxy['auc_macro']:.4f}")
    print(f"Record-level macro AUC vs proxy: {rec_metrics_proxy['auc_macro']:.4f}")
    print(f"Segmentation alignment rate:     {100*n_match/max(1,n_total_align):.1f}%")

    print("\n" + "=" * 80)
    print("  END OF CLINICAL VALIDATION REPORT")
    print("=" * 80)

    # Save results
    np.savez(
        os.path.join(OUT_DIR, "clinical_validation_results.npz"),
        tags=np.array(TAGS),
        thresholds=thr,
        beat_scores=val_query_scores,
        beat_doc_mh=doc_mh_val,
        beat_doc_valid=doc_valid,
        beat_proxy_mh=proxy_mh_val,
        beat_ecg_ids=ecg_ids_val,
        rec_ids=rec_ids_clin,
        rec_scores=rec_scores_clin,
        rec_doc_mh=rec_doc_mh,
        rec_proxy_mh=rec_proxy_mh,
        beat_auc_doc=beat_metrics_doc["auc_per_tag"],
        beat_ap_doc=beat_metrics_doc["ap_per_tag"],
        beat_f1_doc=beat_metrics_doc["f1_per_tag"],
        rec_auc_doc=rec_metrics_doc["auc_per_tag"],
        rec_ap_doc=rec_metrics_doc["ap_per_tag"],
        rec_f1_doc=rec_metrics_doc["f1_per_tag"],
    )
    print(f"\nResults saved to: {OUT_DIR}/clinical_validation_results.npz")


if __name__ == "__main__":
    main()
