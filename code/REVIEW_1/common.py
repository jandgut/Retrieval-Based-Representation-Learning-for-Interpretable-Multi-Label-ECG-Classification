"""Shared helpers: logging/IO, PTB-XL splits, embedding, FAISS search, kNN voting, record-level metrics.

The record aggregation, threshold search and metric definitions are imported from the original
eval_faiss_hnsw.py so every number here follows the manuscript protocol exactly.
"""
from __future__ import annotations

import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import faiss  # noqa: E402

from eval_faiss_hnsw import (  # noqa: E402
    aggregate_to_records,
    compute_metrics,
    load_strat_folds,
    make_split_indices_from_beats,
    record_labels_from_beats,
    tune_thresholds_max_f1,
)
from REVIEW_1 import config as C  # noqa: E402

LOG = logging.getLogger("review1")


# ---------------------------------------------------------------------------------------------
# logging / IO
# ---------------------------------------------------------------------------------------------
def setup_logging(log_path: Optional[Path] = None) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in LOG.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        LOG.addHandler(sh)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path.resolve() for h in LOG.handlers):
            fh = logging.FileHandler(log_path)
            fh.setFormatter(fmt)
            LOG.addHandler(fh)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False


def to_jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return x


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(to_jsonable(obj), indent=2, sort_keys=False))
    os.replace(tmp, path)


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "–"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(v):
        return "–"
    return f"{v:.{nd}f}"


def md_table(df: pd.DataFrame, nd: int = 3) -> str:
    """Markdown table without the tabulate dependency."""
    if df is None or len(df) == 0:
        return "_(no rows yet)_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(fmt(v, nd))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


class Timer:
    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t0 = time.perf_counter()
        LOG.info("[start] %s", self.name)
        return self

    def __exit__(self, *exc):
        LOG.info("[done]  %s (%.1fs)", self.name, time.perf_counter() - self.t0)


# ---------------------------------------------------------------------------------------------
# PTB-XL data and splits
# ---------------------------------------------------------------------------------------------
@dataclass
class PTBData:
    tags: List[str]
    y: np.ndarray            # (N, K) uint8, inherited record labels per beat
    ecg_id: np.ndarray       # (N,) int32
    train_idx: np.ndarray    # folds 1-8 (sorted global beat indices)
    val_idx: np.ndarray      # fold 9
    test_idx: np.ndarray     # fold 10
    ref_idx: np.ndarray      # training-reference subsample used for the retrieval index (sorted)
    patient_of_ecg: Dict[int, int]

    def patients(self, ecg_ids: np.ndarray) -> np.ndarray:
        return np.asarray([self.patient_of_ecg.get(int(e), -1) for e in ecg_ids], dtype=np.int64)


def reference_subsample(train_idx: np.ndarray, max_beats: int = C.MAX_REF_BEATS, seed: int = C.INDEX_SEED) -> np.ndarray:
    """Identical to eval_faiss_hnsw.evaluate_one_model: default_rng(seed).choice(..., replace=False), sorted."""
    if max_beats > 0 and len(train_idx) > max_beats:
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(train_idx, size=max_beats, replace=False))
    return np.asarray(train_idx)


@lru_cache(maxsize=1)
def ptb() -> PTBData:
    prefix = str(C.PTB_PREFIX)
    tags = np.load(f"{prefix}_tags.npy", allow_pickle=True).tolist()
    y = np.asarray(np.load(f"{prefix}_y.npy", mmap_mode="r"), dtype=np.uint8)
    ecg = np.asarray(np.load(f"{prefix}_ecg_id.npy", mmap_mode="r"), dtype=np.int32)
    train_idx, val_idx, test_idx = make_split_indices_from_beats(ecg, load_strat_folds(str(C.PTBXL_CSV)))
    if C.SMOKE:
        def keep(idx, n_rec, extra=()):
            recs = np.unique(ecg[idx])
            sel = np.random.default_rng(0).choice(recs, size=min(n_rec, len(recs)), replace=False)
            return idx[np.isin(ecg[idx], np.r_[sel, np.asarray(extra, dtype=sel.dtype)])]
        fig_rec = [ecg[C.FIG3_QUERY_BEAT]] if C.FIG3_QUERY_BEAT < len(ecg) else []
        train_idx = keep(train_idx, C.SMOKE_RECORDS["train"])
        val_idx = keep(val_idx, C.SMOKE_RECORDS["val"])
        test_idx = keep(test_idx, C.SMOKE_RECORDS["test"], fig_rec)
        LOG.warning("SMOKE MODE: %d/%d/%d beats", len(train_idx), len(val_idx), len(test_idx))
    ref_idx = reference_subsample(train_idx)
    df = pd.read_csv(C.PTBXL_CSV, usecols=["ecg_id", "patient_id"])
    pmap = {int(e): int(p) for e, p in zip(df.ecg_id, df.patient_id)}
    return PTBData(tags=tags, y=y, ecg_id=ecg, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
                   ref_idx=ref_idx, patient_of_ecg=pmap)


# ---------------------------------------------------------------------------------------------
# Model forward / embedding
# ---------------------------------------------------------------------------------------------
def model_forward(model: torch.nn.Module, x: torch.Tensor, aux: Optional[torch.Tensor]):
    if getattr(model, "aux_dim", 0):
        return model(x, aux)
    return model(x)


class PoolHook:
    """Captures the attention-pooled sequence representation (input to the projection / classifier head)."""

    def __init__(self, model: torch.nn.Module):
        self.out = None
        self.h = model.pool.register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out):
        self.out = out

    def close(self):
        self.h.remove()


@torch.inference_mode()
def run_encoder(model: torch.nn.Module, dataset, device: torch.device, classifier: bool = False,
                pooled: bool = False, batch_size: int = C.EVAL_BATCH, num_workers: int = C.NUM_WORKERS,
                amp: bool = True) -> Dict[str, np.ndarray]:
    """Returns {"emb": (N,D) float32} for embedders or {"probs": (N,K)} for classifiers, plus
    {"pooled": (N,P) float16} when pooled=True. The dataset yields (x, aux)."""
    from torch.utils.data import DataLoader

    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=(device.type == "cuda"))
    hook = PoolHook(model) if pooled else None
    main, pool_arr = None, None
    k0 = 0
    n = len(dataset)
    for x, aux in loader:
        x = x.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True) if getattr(model, "aux_dim", 0) else None
        with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
            out, _ = model_forward(model, x, aux)
        out = torch.sigmoid(out.float()) if classifier else out.float()
        out = out.cpu().numpy()
        if main is None:
            main = np.empty((n, out.shape[1]), dtype=np.float32)
        main[k0:k0 + len(out)] = out
        if hook is not None:
            p = hook.out.float().cpu().numpy()
            if pool_arr is None:
                pool_arr = np.empty((n, p.shape[1]), dtype=np.float16)
            pool_arr[k0:k0 + len(p)] = p.astype(np.float16)
        k0 += len(out)
    if hook is not None:
        hook.close()
    res = {("probs" if classifier else "emb"): main}
    if pooled:
        res["pooled"] = pool_arr
    return res


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


# ---------------------------------------------------------------------------------------------
# FAISS + voting
# ---------------------------------------------------------------------------------------------
def build_index(ref_emb: np.ndarray):
    index = faiss.IndexHNSWFlat(int(ref_emb.shape[1]), C.HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = C.EF_CONSTRUCTION
    index.add(np.ascontiguousarray(ref_emb, dtype=np.float32))
    return index


def search(index, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    index.hnsw.efSearch = C.EF_SEARCH
    sims, neigh = index.search(np.ascontiguousarray(query, dtype=np.float32), int(k))
    return sims.astype(np.float32), neigh.astype(np.int64)


def neighbour_weights(sims: np.ndarray, mode: str = C.WEIGHT_MODE, tau: float = C.TAU,
                      valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Same weighting as eval_faiss_hnsw.knn_vote_scores (normalised to sum 1 per query)."""
    sims = sims.astype(np.float32)
    if mode == "uniform":
        w = np.ones_like(sims)
    elif mode == "relu":
        w = np.maximum(0.0, sims)
    elif mode == "softmax":
        s = sims / float(tau)
        if valid is not None:
            s = np.where(valid, s, -np.inf)
        s = s - np.max(s, axis=1, keepdims=True)
        w = np.exp(s)
    else:
        raise ValueError(mode)
    if valid is not None:
        w = np.where(valid, w, 0.0)
    return (w / (w.sum(axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def vote(sims: np.ndarray, neigh: np.ndarray, ref_y: np.ndarray, k: Optional[int] = None,
         mode: str = C.WEIGHT_MODE, tau: float = C.TAU, chunk: int = 20000) -> np.ndarray:
    """Beat scores (Nq, K) from the first k neighbours. Equation (4) of the manuscript."""
    k = sims.shape[1] if k is None else int(k)
    out = np.empty((sims.shape[0], ref_y.shape[1]), dtype=np.float32)
    for s in range(0, sims.shape[0], chunk):
        si = sims[s:s + chunk, :k]
        ni = neigh[s:s + chunk, :k]
        valid = ni >= 0
        w = neighbour_weights(si, mode, tau, valid=valid if not valid.all() else None)
        ny = ref_y[np.where(valid, ni, 0)].astype(np.float32)
        out[s:s + chunk] = (w[:, :, None] * ny).sum(axis=1)
    return out


# ---------------------------------------------------------------------------------------------
# Record-level evaluation
# ---------------------------------------------------------------------------------------------
def to_records(beat_scores: np.ndarray, beat_idx: np.ndarray, d: Optional[PTBData] = None,
               ecg: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None):
    """Mean-aggregate beat scores to records (Equation 5); returns (rec_ids, rec_scores, rec_y)."""
    if d is not None:
        ecg = d.ecg_id[beat_idx]
        y = d.y[beat_idx]
    rid, rs = aggregate_to_records(beat_scores, np.asarray(ecg, dtype=np.int32), agg=C.AGG)
    rid2, ry = record_labels_from_beats(np.asarray(y, dtype=np.uint8), np.asarray(ecg, dtype=np.int32))
    assert np.array_equal(rid, rid2), "record id mismatch between scores and labels"
    return rid, rs, ry


def evaluate_split_scores(val_beat: np.ndarray, test_beat: np.ndarray, d: PTBData,
                          val_idx: Optional[np.ndarray] = None, test_idx: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Fold-9 threshold search (200-point per-class max F1) applied unchanged to fold 10."""
    val_idx = d.val_idx if val_idx is None else val_idx
    test_idx = d.test_idx if test_idx is None else test_idx
    vr, vs, vy = to_records(val_beat, val_idx, d)
    tr, ts, ty = to_records(test_beat, test_idx, d)
    thr = tune_thresholds_max_f1(vy, vs, n_grid=C.THR_GRID)
    return dict(tags=d.tags, thresholds=thr, val_rec_ids=vr, val_rec_scores=vs, val_rec_y=vy,
                test_rec_ids=tr, test_rec_scores=ts, test_rec_y=ty,
                val_metrics=compute_metrics(vy, vs, thr), test_metrics=compute_metrics(ty, ts, thr))


def val_only_metrics(val_beat: np.ndarray, d: PTBData) -> Dict[str, Any]:
    vr, vs, vy = to_records(val_beat, d.val_idx, d)
    thr = tune_thresholds_max_f1(vy, vs, n_grid=C.THR_GRID)
    m = compute_metrics(vy, vs, thr)
    return {"val_auc_macro": m["auc_macro_valid"], "val_f1_macro": m["f1_macro_valid"],
            "val_ap_macro": m["ap_macro_valid"]}


def flat_metrics(res: Dict[str, Any]) -> Dict[str, Any]:
    tags = res["tags"]
    out = {}
    for split in ("val", "test"):
        m = res[f"{split}_metrics"]
        out[f"{split}_auc_macro"] = m["auc_macro_valid"]
        out[f"{split}_f1_macro"] = m["f1_macro_valid"]
        out[f"{split}_ap_macro"] = m["ap_macro_valid"]
        for i, t in enumerate(tags):
            out[f"{split}_auc_{t}"] = m["auc_per_tag"][i]
            out[f"{split}_f1_{t}"] = m["f1_per_tag"][i]
    out["thresholds"] = {t: float(res["thresholds"][i]) for i, t in enumerate(tags)}
    return out


PRED_KEYS = ["thresholds", "val_rec_ids", "val_rec_scores", "val_rec_y", "test_rec_ids", "test_rec_scores", "test_rec_y"]


def save_predictions(path: Path, res: Dict[str, Any], **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, tags=np.asarray(res["tags"], dtype=object),
                        **{k: res[k] for k in PRED_KEYS}, **extra)


def load_predictions(path: Path) -> Dict[str, Any]:
    z = np.load(path, allow_pickle=True)
    out = {k: z[k] for k in z.files}
    out["tags"] = [str(t) for t in out["tags"]]
    return out


def predictions_metrics(p: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute metrics from a predictions file (used by aggregators)."""
    thr = p["thresholds"]
    return {"val_metrics": compute_metrics(p["val_rec_y"], p["val_rec_scores"], thr),
            "test_metrics": compute_metrics(p["test_rec_y"], p["test_rec_scores"], thr),
            "tags": p["tags"], "thresholds": thr}
