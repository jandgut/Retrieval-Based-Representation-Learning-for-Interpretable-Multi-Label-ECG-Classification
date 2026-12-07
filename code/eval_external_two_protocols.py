#!/usr/bin/env python3
# eval_external_two_protocols.py
#
# Core change: shared canonical three-way split
#
#   Both protocols now evaluate on the SAME test records.
#
#   split_external_canonical() produces one record-level split:
#     tune  (--ext-tune-frac,  default 0.10) → P1 threshold calibration
#     train (--ext-train-frac, default 0.70) → P2 FAISS index
#     test  (remainder,        default 0.20) → shared test set for P1 AND P2
#
#   test_emb is computed once and reused for both protocols — no double embedding.
#   The .npz output stores p1_* and p2_* arrays against the same test_rec_ids/test_rec_y.
#
#   Old --p1-tune-frac replaced by --ext-tune-frac.
#   Protocol 1 and Protocol 2 are now a single evaluate_external_single() /
#   evaluate_external_ensemble() call rather than two separate functions.

import os
import argparse
from typing import Dict, Tuple, Optional, Any, List

import numpy as np
import pandas as pd
from tqdm import tqdm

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


ENSEMBLE_TAGS = ["CD", "HYP", "MI", "NORM", "STTC"]


# ── checkpoint helpers ────────────────────────────────────────────────────────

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


# ── model loading ─────────────────────────────────────────────────────────────

def load_model(arch: str, emb_dim: int, device: torch.device,
               model_kwargs: Optional[dict] = None):
    model_kwargs = model_kwargs or {}
    if arch == "v2":
        from utils.embedding_model import ConvBiLSTMEmbedderV2
        kw = dict(in_leads=12, seq_len=256, emb_dim=emb_dim,
                  conv_widths=(128,192,256), lstm_hidden=192, lstm_layers=2, p_drop=0.15)
        kw.update(model_kwargs); kw["emb_dim"] = kw.get("emb_dim", emb_dim)
        model = ConvBiLSTMEmbedderV2(**kw)
    elif arch == "v1":
        from utils.embedding_model import ConvBiLSTMEmbedder
        model = ConvBiLSTMEmbedder(in_leads=12, in_ch_per_lead=6, seq_len=256,
                                   emb_dim=emb_dim, conv_widths=(128,192,256),
                                   lstm_hidden=192, lstm_layers=1, p_drop=0.15)
    elif arch == "v3":
        from utils.embedding_model import ECGConvBiLSTMEmbedderV3
        kw = dict(in_leads=12, seq_len=256, emb_dim=emb_dim,
                  conv_widths=(128,192,256), lstm_hidden=192, lstm_layers=2, p_drop=0.15)
        kw.update(model_kwargs); kw["emb_dim"] = kw.get("emb_dim", emb_dim)
        model = ECGConvBiLSTMEmbedderV3(**kw)
    else:
        raise ValueError("arch must be v1/v2/v3")
    model.to(device).eval()
    return model


def load_checkpoint_to_model(model: torch.nn.Module, ckpt_obj: Any):
    model.load_state_dict(_extract_state_dict(ckpt_obj), strict=True)


# ── embedding ─────────────────────────────────────────────────────────────────

class BeatMemmapDataset(Dataset):
    def __init__(self, X_path: str, indices: np.ndarray, copy_x: bool = True):
        self.X = np.load(X_path, mmap_mode="r")
        self.indices = indices.astype(np.int64)
        self.copy_x  = bool(copy_x)

    def __len__(self): return self.indices.shape[0]

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        x = np.array(self.X[idx], dtype=np.float32, copy=True) if self.copy_x \
            else np.asarray(self.X[idx], dtype=np.float32)
        return torch.from_numpy(x)


def _l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), eps, None)


@torch.inference_mode()
def embed_indices(model, X_path, indices, device, batch_size=256, num_workers=2,
                  amp=True, force_l2_normalize=False, copy_x=True) -> np.ndarray:
    ds     = BeatMemmapDataset(X_path, indices, copy_x=copy_x)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=(device.type=="cuda"), persistent_workers=(num_workers>0))
    z0, _ = model(ds[0].unsqueeze(0).to(device))
    embs   = np.empty((len(ds), int(z0.shape[1])), dtype=np.float32)
    k0 = 0
    for xb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(amp and device.type=="cuda")):
            z, _ = model(xb)
        z = z.detach().float().cpu().numpy()
        if force_l2_normalize: z = _l2_normalize_np(z)
        embs[k0:k0+z.shape[0]] = z; k0 += z.shape[0]
    return embs


# ── data helpers ──────────────────────────────────────────────────────────────

def load_refined_dataset(prefix: str):
    paths = {k: f"{prefix}_{k}.npy" for k in ["X","y","ecg_id","tags"]}
    for p in paths.values():
        if not os.path.exists(p): raise FileNotFoundError(p)
    return {"prefix": prefix, "X_path": paths["X"],
            "y":      np.load(paths["y"],      mmap_mode="r"),
            "ecg_id": np.load(paths["ecg_id"], mmap_mode="r"),
            "tags":   np.load(paths["tags"],   allow_pickle=True).tolist()}


def load_strat_folds(csv: str) -> Dict[int,int]:
    df = pd.read_csv(csv)
    if "ecg_id" not in df.columns or "strat_fold" not in df.columns:
        raise ValueError("ptbxl_database.csv must have ecg_id and strat_fold columns")
    return {int(r.ecg_id): int(r.strat_fold) for r in df.itertuples(index=False)}


def make_split_indices_from_beats(ecg_id_beats, fold_map):
    folds = np.array([fold_map.get(int(e), -1) for e in ecg_id_beats], dtype=np.int16)
    if (folds == -1).any():
        bad = int(ecg_id_beats[folds==-1][0])
        raise RuntimeError(f"ecg_id={bad} not found in fold map")
    all_idx = np.arange(len(folds), dtype=np.int64)
    return (all_idx[np.isin(folds, [1,2,3,4,5,6,7,8])],
            all_idx[np.isin(folds, [9])],
            all_idx[np.isin(folds, [10])])


# ── canonical three-way split ─────────────────────────────────────────────────

def split_external_canonical(
    ecg_id_beats: np.ndarray,
    tune_frac: float = 0.10,
    train_frac: float = 0.70,
    seed: int = 0,
) -> Tuple[np.ndarray,np.ndarray,np.ndarray, np.ndarray,np.ndarray,np.ndarray]:
    """
    Single record-level split into tune / train / test partitions.

    tune   → P1 threshold calibration
    train  → P2 FAISS reference index (leave-self-out threshold tuning)
    test   → SHARED evaluation for both P1 and P2

    Returns beat-level index arrays and record-level ID arrays.
    """
    if tune_frac <= 0 or train_frac <= 0:
        raise ValueError("tune_frac and train_frac must be > 0")
    if tune_frac + train_frac >= 1.0:
        raise ValueError(f"tune_frac+train_frac={tune_frac+train_frac:.2f} must be < 1.0")

    uniq = np.unique(np.asarray(ecg_id_beats, dtype=np.int32))
    perm = np.random.default_rng(seed).permutation(uniq)
    n    = len(perm)
    n_tune  = max(1, int(round(tune_frac  * n)))
    n_train = max(1, int(round(train_frac * n)))
    if n_tune + n_train >= n:
        raise RuntimeError(f"No records left for test: total={n} tune={n_tune} train={n_train}")

    tune_rec  = np.sort(perm[:n_tune])
    train_rec = np.sort(perm[n_tune:n_tune+n_train])
    test_rec  = np.sort(perm[n_tune+n_train:])

    arr = np.asarray(ecg_id_beats, dtype=np.int32)
    all_idx = np.arange(len(arr), dtype=np.int64)
    return (all_idx[np.isin(arr, tune_rec)],
            all_idx[np.isin(arr, train_rec)],
            all_idx[np.isin(arr, test_rec)],
            tune_rec, train_rec, test_rec)


# ── FAISS helpers ─────────────────────────────────────────────────────────────

def build_hnsw_index(emb: np.ndarray, M=32, ef_construction=200, metric="ip"):
    metric_id = faiss.METRIC_INNER_PRODUCT if metric=="ip" else faiss.METRIC_L2
    idx = faiss.IndexHNSWFlat(emb.shape[1], M, metric_id)
    idx.hnsw.efConstruction = ef_construction
    idx.add(emb.astype(np.float32, copy=False))
    return idx


def _weights(sims, mode, temp):
    if mode == "uniform": w = np.ones_like(sims, dtype=np.float32)
    elif mode == "relu":  w = np.maximum(0., sims).astype(np.float32)
    else:
        s = sims.astype(np.float32)/float(temp); s -= s.max(axis=1,keepdims=True)
        w = np.exp(s).astype(np.float32)
    return w / (w.sum(axis=1,keepdims=True)+1e-12)


def knn_scores(index, qemb, train_y, k=75, mode="softmax", temp=0.1, ef=256):
    if hasattr(index,"hnsw"): index.hnsw.efSearch = ef
    sims, neigh = index.search(qemb.astype(np.float32,copy=False), min(k,train_y.shape[0]))
    w = _weights(sims, mode, temp)[:,:,None]
    return (w * train_y[neigh].astype(np.float32)).sum(axis=1).astype(np.float32)


def knn_scores_lso(index, qemb, train_y, q_gidx, tr_gidx, k=75, mode="softmax", temp=0.1, ef=256):
    if hasattr(index,"hnsw"): index.hnsw.efSearch = ef
    sims, neigh = index.search(qemb.astype(np.float32,copy=False), min(k+1,train_y.shape[0]))
    out = np.zeros((qemb.shape[0], train_y.shape[1]), dtype=np.float32)
    tg  = tr_gidx.astype(np.int64)
    for i in range(qemb.shape[0]):
        keep = tg[neigh[i]] != int(q_gidx[i])
        ni = neigh[i][keep][:k]; si = sims[i][keep][:k]
        if ni.shape[0]==0: continue
        w = _weights(si[None,:], mode, temp)[:,:,None]
        out[i] = (w * train_y[ni][None].astype(np.float32)).sum(axis=1)[0]
    return out


# ── record aggregation ────────────────────────────────────────────────────────

def agg_to_records(beat_scores, beat_ecg, agg="mean"):
    order = np.argsort(beat_ecg)
    S = beat_scores[order]; E = beat_ecg[order]
    ids, scores = [], []
    start = 0; n = len(E)
    while start < n:
        eid = int(E[start]); end = start+1
        while end < n and int(E[end])==eid: end+=1
        c = S[start:end]
        if   agg=="mean":  s = c.mean(0)
        elif agg=="max":   s = c.max(0)
        elif agg=="top20":
            kk=max(1,int(round(c.shape[0]*0.2))); s=np.sort(c,0)[-kk:].mean(0)
        else: raise ValueError(agg)
        ids.append(eid); scores.append(s); start=end
    return np.array(ids,dtype=np.int32), np.array(scores,dtype=np.float32)


def rec_labels(beat_y, beat_ecg):
    order = np.argsort(beat_ecg)
    Y = beat_y[order]; E = beat_ecg[order]
    ids, ys = [], []
    start=0; n=len(E)
    while start<n:
        eid=int(E[start]); end=start+1
        while end<n and int(E[end])==eid: end+=1
        ids.append(eid); ys.append((Y[start:end].max(0)>0).astype(np.uint8)); start=end
    return np.array(ids,dtype=np.int32), np.array(ys,dtype=np.uint8)


# ── metrics ───────────────────────────────────────────────────────────────────

def tune_thresholds(y_true, y_score, n_grid=200):
    K = y_true.shape[1]; thr = np.zeros(K,dtype=np.float32)
    grid = np.linspace(0.,1.,n_grid,dtype=np.float32)
    for k in range(K):
        yt=y_true[:,k]; ys=y_score[:,k]
        if yt.min()==yt.max(): thr[k]=0.5; continue
        bf,bt=-1.,0.5
        for t in grid:
            f=f1_score(yt,(ys>=t).astype(np.uint8),zero_division=0)
            if f>bf: bf=f; bt=float(t)
        thr[k]=bt
    return thr


def compute_metrics(y_true, y_score, thr=None):
    K=y_true.shape[1]; valid=(y_true.min(0)!=y_true.max(0))
    aucs=np.full(K,np.nan,dtype=np.float32); aps=np.full(K,np.nan,dtype=np.float32)
    for k in range(K):
        if not valid[k]: continue
        aucs[k]=float(roc_auc_score(y_true[:,k],y_score[:,k]))
        aps[k] =float(average_precision_score(y_true[:,k],y_score[:,k]))
    out={"valid_mask":valid,"auc_per_tag":aucs,"auc_macro_valid":float(np.nanmean(aucs)),
         "ap_per_tag":aps,"ap_macro_valid":float(np.nanmean(aps))}
    if thr is not None:
        yp=(y_score>=thr[None,:]).astype(np.uint8)
        f1s=np.full(K,np.nan,dtype=np.float32)
        for k in range(K):
            if valid[k]: f1s[k]=float(f1_score(y_true[:,k],yp[:,k],zero_division=0))
        out["f1_per_tag"]=f1s; out["f1_macro_valid"]=float(np.nanmean(f1s))
    return out


def print_metrics(title, tags, metrics, thr=None):
    print(f"\n{title}")
    print("Tags:", tags)
    print("AUC per tag:", np.round(metrics["auc_per_tag"],4))
    print("AUC macro(valid):", round(metrics["auc_macro_valid"],4))
    print("AP  per tag:", np.round(metrics["ap_per_tag"],4))
    print("AP  macro(valid):", round(metrics["ap_macro_valid"],4))
    if "f1_per_tag" in metrics:
        print("F1  per tag:", np.round(metrics["f1_per_tag"],4))
        print("F1  macro(valid):", round(metrics["f1_macro_valid"],4))
    if thr is not None: print("thresholds:", np.round(thr,4))


# ── PTB reference — single model ─────────────────────────────────────────────

def prepare_ptb_reference_single(model, ptb_prefix, ptbxl_csv, device,
                                  bs, nw, amp, l2n, cpx, max_beats, seed,
                                  hnsw_m, ef_c, ef_s, k, wmode, temp, agg):
    ptb=load_refined_dataset(ptb_prefix)
    fmap=load_strat_folds(ptbxl_csv)
    tr_idx, val_idx, _=make_split_indices_from_beats(ptb["ecg_id"], fmap)
    rng=np.random.default_rng(seed)
    if max_beats>0 and len(tr_idx)>max_beats:
        tr_idx=np.sort(rng.choice(tr_idx,max_beats,replace=False))

    print("\n[PTB] embedding train/val...")
    tr_emb  = embed_indices(model,ptb["X_path"],tr_idx, device,bs,nw,amp,l2n,cpx)
    val_emb = embed_indices(model,ptb["X_path"],val_idx,device,bs,nw,amp,l2n,cpx)
    train_y = np.asarray(ptb["y"][tr_idx],  dtype=np.uint8)
    val_y   = np.asarray(ptb["y"][val_idx], dtype=np.uint8)
    val_ecg = np.asarray(ptb["ecg_id"][val_idx],dtype=np.int32)

    print("[PTB] building FAISS...")
    index=build_hnsw_index(tr_emb,M=hnsw_m,ef_construction=ef_c,metric="ip")
    vs=knn_scores(index,val_emb,train_y,k=k,mode=wmode,temp=temp,ef=ef_s)
    vrids,vrscores=agg_to_records(vs,val_ecg,agg)
    vrids2,vry=rec_labels(val_y,val_ecg)
    assert np.array_equal(vrids,vrids2)
    ptb_thr=tune_thresholds(vry,vrscores)
    print_metrics("[PTB val thresholds (reference only)]",ptb["tags"],
                  compute_metrics(vry,vrscores,ptb_thr),ptb_thr)
    return {"tags":ptb["tags"],"index":index,"train_y":train_y,"ptb_thresholds":ptb_thr,
            "cfg":dict(hnsw_m=hnsw_m,ef_construction=ef_c,ef_search=ef_s,
                       k=k,weight_mode=wmode,softmax_temp=temp,agg=agg)}


# ── PTB reference — ensemble ──────────────────────────────────────────────────

def prepare_ptb_reference_ensemble(ptb_prefix, ptbxl_csv, arch, emb_dim, device,
                                    bs, nw, amp, l2n, cpx, max_beats, seed,
                                    hnsw_m, ef_c, ef_s, k, wmode, temp, agg, ckpt_map):
    ptb=load_refined_dataset(ptb_prefix); tags=ptb["tags"]
    for t in ENSEMBLE_TAGS:
        if t not in tags: raise RuntimeError(f"Missing tag {t}")
    fmap=load_strat_folds(ptbxl_csv)
    tr_idx,val_idx,_=make_split_indices_from_beats(ptb["ecg_id"],fmap)
    rng=np.random.default_rng(seed)
    if max_beats>0 and len(tr_idx)>max_beats:
        tr_idx=np.sort(rng.choice(tr_idx,max_beats,replace=False))

    val_scores=np.zeros((len(val_idx),len(tags)),dtype=np.float32)
    train_refs={}
    for t in ENSEMBLE_TAGS:
        tid=int(tags.index(t))
        ckpt=safe_torch_load(ckpt_map[t],device)
        mkw=ckpt.get("model_kwargs",{}) if isinstance(ckpt,dict) and isinstance(ckpt.get("model_kwargs"),dict) else {}
        m=load_model(arch,emb_dim,device,mkw); load_checkpoint_to_model(m,ckpt)
        print(f"\n[PTB ensemble] tag={t}")
        te=embed_indices(m,ptb["X_path"],tr_idx, device,bs,nw,amp,l2n,cpx)
        ve=embed_indices(m,ptb["X_path"],val_idx,device,bs,nw,amp,l2n,cpx)
        ty=np.asarray(ptb["y"][tr_idx][:,tid:tid+1],dtype=np.uint8)
        idx=build_hnsw_index(te,M=hnsw_m,ef_construction=ef_c,metric="ip")
        val_scores[:,tid]=knn_scores(idx,ve,ty,k=k,mode=wmode,temp=temp,ef=ef_s)[:,0]
        train_refs[t]={"index":idx,"tid":tid}

    val_ecg=np.asarray(ptb["ecg_id"][val_idx],dtype=np.int32)
    val_y  =np.asarray(ptb["y"][val_idx],dtype=np.uint8)
    vrids,vrscores=agg_to_records(val_scores,val_ecg,agg)
    vrids2,vry=rec_labels(val_y,val_ecg); assert np.array_equal(vrids,vrids2)
    ptb_thr=tune_thresholds(vry,vrscores)
    print_metrics("[PTB val thresholds — ensemble (reference only)]",tags,
                  compute_metrics(vry,vrscores,ptb_thr),ptb_thr)
    return {"tags":tags,"train_refs":train_refs,"ptb_thresholds":ptb_thr,
            "cfg":dict(hnsw_m=hnsw_m,ef_construction=ef_c,ef_search=ef_s,
                       k=k,weight_mode=wmode,softmax_temp=temp,agg=agg)}


# ── evaluate both protocols — single model ────────────────────────────────────

def evaluate_external_single(model, ref, ext_prefix, device, bs, nw, amp, l2n, cpx,
                              out_dir, mode_name, tune_frac, train_frac, seed):
    """
    Compute one canonical split and run both protocols on the shared test partition.
    test_emb is embedded once and reused for P1 and P2.
    """
    ds=load_refined_dataset(ext_prefix)
    name=(os.path.basename(ext_prefix)
          .replace("_ecg_windows_1536_500hz_12lead_v2stack","").replace("_v2stack",""))
    if ds["tags"]!=ref["tags"]:
        raise RuntimeError(f"Tag mismatch {name}: {ds['tags']} vs {ref['tags']}")

    beat_ecg=np.asarray(ds["ecg_id"],dtype=np.int32)
    beat_y  =np.asarray(ds["y"],     dtype=np.uint8)
    cfg=ref["cfg"]

    # ── canonical split ──────────────────────────────────────────────────
    tune_idx,train_idx,test_idx,tune_rec,train_rec,test_rec=\
        split_external_canonical(beat_ecg,tune_frac=tune_frac,train_frac=train_frac,seed=seed)
    print(f"\n[{name}] canonical split  "
          f"tune={len(tune_rec)} train={len(train_rec)} test={len(test_rec)} records | "
          f"beats: tune={len(tune_idx)} train={len(train_idx)} test={len(test_idx)}")

    test_ecg=beat_ecg[test_idx]
    test_rids_gt, test_ry = rec_labels(beat_y[test_idx], test_ecg)

    # ── embed test once ──────────────────────────────────────────────────
    print(f"[{name}] embedding shared test beats (used by both protocols)...")
    test_emb=embed_indices(model,ds["X_path"],test_idx,device,bs,nw,amp,l2n,cpx)

    # ── Protocol 1 ───────────────────────────────────────────────────────
    print(f"\n[Protocol 1: {name}] embedding tune beats...")
    tune_emb=embed_indices(model,ds["X_path"],tune_idx,device,bs,nw,amp,l2n,cpx)
    ts=knn_scores(ref["index"],tune_emb,ref["train_y"],
                  k=cfg["k"],mode=cfg["weight_mode"],temp=cfg["softmax_temp"],ef=cfg["ef_search"])
    t_rids,t_rscores=agg_to_records(ts,beat_ecg[tune_idx],cfg["agg"])
    _,t_ry=rec_labels(beat_y[tune_idx],beat_ecg[tune_idx])
    ext_thr=tune_thresholds(t_ry,t_rscores)
    print_metrics(f"[P1 tune: {name} | {mode_name}]",ds["tags"],
                  compute_metrics(t_ry,t_rscores,ext_thr),ext_thr)

    p1s=knn_scores(ref["index"],test_emb,ref["train_y"],
                   k=cfg["k"],mode=cfg["weight_mode"],temp=cfg["softmax_temp"],ef=cfg["ef_search"])
    p1_rids,p1_rscores=agg_to_records(p1s,test_ecg,cfg["agg"])
    assert np.array_equal(p1_rids,test_rids_gt)
    p1_m=compute_metrics(test_ry,p1_rscores,ext_thr)
    print_metrics(f"[P1 test: {name} | {mode_name}]",ds["tags"],p1_m,ext_thr)
    # PTB thresholds on same records — informational
    print_metrics(f"[P1 test PTB-thr (ref only): {name} | {mode_name}]",ds["tags"],
                  compute_metrics(test_ry,p1_rscores,ref["ptb_thresholds"]),ref["ptb_thresholds"])

    # ── Protocol 2 ───────────────────────────────────────────────────────
    train_yext=np.asarray(beat_y[train_idx],dtype=np.uint8)
    train_ecg =beat_ecg[train_idx]
    print(f"\n[Protocol 2: {name}] embedding train beats...")
    train_emb=embed_indices(model,ds["X_path"],train_idx,device,bs,nw,amp,l2n,cpx)
    print(f"[Protocol 2: {name}] building external FAISS...")
    ext_idx=build_hnsw_index(train_emb,M=cfg["hnsw_m"],ef_construction=cfg["ef_construction"],metric="ip")
    print(f"[Protocol 2: {name}] leave-self-out scoring on train...")
    lso=knn_scores_lso(ext_idx,train_emb,train_yext,train_idx,train_idx,
                       k=cfg["k"],mode=cfg["weight_mode"],temp=cfg["softmax_temp"],ef=cfg["ef_search"])
    tr_rids,tr_rscores=agg_to_records(lso,train_ecg,cfg["agg"])
    _,tr_ry=rec_labels(train_yext,train_ecg)
    p2_thr=tune_thresholds(tr_ry,tr_rscores)
    print_metrics(f"[P2 train/tune: {name} | {mode_name}]",ds["tags"],
                  compute_metrics(tr_ry,tr_rscores,p2_thr),p2_thr)

    # Reuse test_emb — no re-embedding
    p2s=knn_scores(ext_idx,test_emb,train_yext,
                   k=cfg["k"],mode=cfg["weight_mode"],temp=cfg["softmax_temp"],ef=cfg["ef_search"])
    p2_rids,p2_rscores=agg_to_records(p2s,test_ecg,cfg["agg"])
    assert np.array_equal(p2_rids,test_rids_gt)
    p2_m=compute_metrics(test_ry,p2_rscores,p2_thr)
    print_metrics(f"[P2 test: {name} | {mode_name}]",ds["tags"],p2_m,p2_thr)

    # ── save ─────────────────────────────────────────────────────────────
    os.makedirs(out_dir,exist_ok=True)
    np.savez(os.path.join(out_dir,f"{name}_both_protocols_{mode_name}.npz"),
             dataset_name=np.asarray([name],dtype=object),
             eval_mode=np.asarray([mode_name],dtype=object),
             tags=np.asarray(ds["tags"],dtype=object),
             tune_rec_ids=tune_rec, train_rec_ids=train_rec, test_rec_ids=test_rids_gt,
             test_rec_y=test_ry,
             p1_test_rec_scores=p1_rscores, p1_thresholds=ext_thr,
             p1_ptb_thresholds=ref["ptb_thresholds"],
             p1_test_auc_per_tag=p1_m["auc_per_tag"],
             p1_test_auc_macro=np.asarray([p1_m["auc_macro_valid"]],dtype=np.float32),
             p1_test_ap_per_tag=p1_m["ap_per_tag"],
             p1_test_ap_macro=np.asarray([p1_m["ap_macro_valid"]],dtype=np.float32),
             p1_test_f1_per_tag=p1_m["f1_per_tag"],
             p1_test_f1_macro=np.asarray([p1_m["f1_macro_valid"]],dtype=np.float32),
             p2_test_rec_scores=p2_rscores, p2_thresholds=p2_thr,
             p2_test_auc_per_tag=p2_m["auc_per_tag"],
             p2_test_auc_macro=np.asarray([p2_m["auc_macro_valid"]],dtype=np.float32),
             p2_test_ap_per_tag=p2_m["ap_per_tag"],
             p2_test_ap_macro=np.asarray([p2_m["ap_macro_valid"]],dtype=np.float32),
             p2_test_f1_per_tag=p2_m["f1_per_tag"],
             p2_test_f1_macro=np.asarray([p2_m["f1_macro_valid"]],dtype=np.float32))
    print(f"Saved: {os.path.join(out_dir, name+'_both_protocols_'+mode_name+'.npz')}")


# ── evaluate both protocols — ensemble ───────────────────────────────────────

def evaluate_external_ensemble(ref, ext_prefix, arch, emb_dim, device, bs, nw,
                                amp, l2n, cpx, out_dir, tune_frac, train_frac, seed):
    ds=load_refined_dataset(ext_prefix); tags=ds["tags"]
    name=(os.path.basename(ext_prefix)
          .replace("_ecg_windows_1536_500hz_12lead_v2stack","").replace("_v2stack",""))
    if tags!=ref["tags"]: raise RuntimeError(f"Tag mismatch: {tags} vs {ref['tags']}")
    beat_ecg=np.asarray(ds["ecg_id"],dtype=np.int32); beat_y=np.asarray(ds["y"],dtype=np.uint8)
    cfg=ref["cfg"]

    tune_idx,train_idx,test_idx,tune_rec,train_rec,test_rec=\
        split_external_canonical(beat_ecg,tune_frac=tune_frac,train_frac=train_frac,seed=seed)
    print(f"\n[{name} ensemble] canonical split  "
          f"tune={len(tune_rec)} train={len(train_rec)} test={len(test_rec)} records")

    test_ecg=beat_ecg[test_idx]
    test_rids_gt,test_ry=rec_labels(beat_y[test_idx],test_ecg)
    train_yext=np.asarray(beat_y[train_idx],dtype=np.uint8)
    train_ecg =beat_ecg[train_idx]; tune_ecg=beat_ecg[tune_idx]

    nt=len(tags)
    tune_all =np.zeros((len(tune_idx),  nt),dtype=np.float32)
    train_all=np.zeros((len(train_idx), nt),dtype=np.float32)
    p1_all   =np.zeros((len(test_idx),  nt),dtype=np.float32)
    p2_all   =np.zeros((len(test_idx),  nt),dtype=np.float32)

    for t in ENSEMBLE_TAGS:
        tid=int(tags.index(t))
        ckpt=safe_torch_load(ref["ckpt_paths_by_tag"][t],device)
        mkw=ckpt.get("model_kwargs",{}) if isinstance(ckpt,dict) and isinstance(ckpt.get("model_kwargs"),dict) else {}
        m=load_model(arch,emb_dim,device,mkw); load_checkpoint_to_model(m,ckpt)
        print(f"\n[{name} ensemble] tag={t}: embedding tune/train/test...")
        tne=embed_indices(m,ds["X_path"],tune_idx, device,bs,nw,amp,l2n,cpx)
        tre=embed_indices(m,ds["X_path"],train_idx,device,bs,nw,amp,l2n,cpx)
        tse=embed_indices(m,ds["X_path"],test_idx, device,bs,nw,amp,l2n,cpx)
        tyt=train_yext[:,tid:tid+1]
        pi=ref["train_refs"][t]["index"]; pty=ref["train_y_by_tag"][t]
        tune_all[:,tid] =knn_scores(pi,tne,pty,k=cfg["k"],mode=cfg["weight_mode"],temp=cfg["softmax_temp"],ef=cfg["ef_search"])[:,0]
        p1_all[:,tid]   =knn_scores(pi,tse,pty,k=cfg["k"],mode=cfg["weight_mode"],temp=cfg["softmax_temp"],ef=cfg["ef_search"])[:,0]
        ei=build_hnsw_index(tre,M=cfg["hnsw_m"],ef_construction=cfg["ef_construction"],metric="ip")
        train_all[:,tid]=knn_scores_lso(ei,tre,tyt,train_idx,train_idx,
                                        k=cfg["k"],mode=cfg["weight_mode"],temp=cfg["softmax_temp"],ef=cfg["ef_search"])[:,0]
        p2_all[:,tid]   =knn_scores(ei,tse,tyt,k=cfg["k"],mode=cfg["weight_mode"],temp=cfg["softmax_temp"],ef=cfg["ef_search"])[:,0]

    t_rids,t_rscores=agg_to_records(tune_all, tune_ecg, cfg["agg"]); _,t_ry=rec_labels(beat_y[tune_idx],tune_ecg)
    tr_rids,tr_rscores=agg_to_records(train_all,train_ecg,cfg["agg"]); _,tr_ry=rec_labels(train_yext,train_ecg)
    ext_thr=tune_thresholds(t_ry,t_rscores);  p2_thr=tune_thresholds(tr_ry,tr_rscores)
    print_metrics(f"[P1 tune: {name} | ensemble]",tags,compute_metrics(t_ry,t_rscores,ext_thr),ext_thr)
    print_metrics(f"[P2 train/tune: {name} | ensemble]",tags,compute_metrics(tr_ry,tr_rscores,p2_thr),p2_thr)

    p1_rids,p1_rscores=agg_to_records(p1_all,test_ecg,cfg["agg"])
    p2_rids,p2_rscores=agg_to_records(p2_all,test_ecg,cfg["agg"])
    assert np.array_equal(p1_rids,test_rids_gt); assert np.array_equal(p2_rids,test_rids_gt)
    p1_m=compute_metrics(test_ry,p1_rscores,ext_thr); p2_m=compute_metrics(test_ry,p2_rscores,p2_thr)
    print_metrics(f"[P1 test: {name} | ensemble]",tags,p1_m,ext_thr)
    print_metrics(f"[P2 test: {name} | ensemble]",tags,p2_m,p2_thr)

    os.makedirs(out_dir,exist_ok=True)
    np.savez(os.path.join(out_dir,f"{name}_both_protocols_ensemble.npz"),
             dataset_name=np.asarray([name],dtype=object),
             eval_mode=np.asarray(["ensemble"],dtype=object),
             tags=np.asarray(tags,dtype=object),
             tune_rec_ids=tune_rec,train_rec_ids=train_rec,test_rec_ids=test_rids_gt,
             test_rec_y=test_ry,
             p1_test_rec_scores=p1_rscores,p1_thresholds=ext_thr,p1_ptb_thresholds=ref["ptb_thresholds"],
             p1_test_auc_per_tag=p1_m["auc_per_tag"],p1_test_auc_macro=np.asarray([p1_m["auc_macro_valid"]],dtype=np.float32),
             p1_test_ap_per_tag=p1_m["ap_per_tag"],p1_test_ap_macro=np.asarray([p1_m["ap_macro_valid"]],dtype=np.float32),
             p1_test_f1_per_tag=p1_m["f1_per_tag"],p1_test_f1_macro=np.asarray([p1_m["f1_macro_valid"]],dtype=np.float32),
             p2_test_rec_scores=p2_rscores,p2_thresholds=p2_thr,
             p2_test_auc_per_tag=p2_m["auc_per_tag"],p2_test_auc_macro=np.asarray([p2_m["auc_macro_valid"]],dtype=np.float32),
             p2_test_ap_per_tag=p2_m["ap_per_tag"],p2_test_ap_macro=np.asarray([p2_m["ap_macro_valid"]],dtype=np.float32),
             p2_test_f1_per_tag=p2_m["f1_per_tag"],p2_test_f1_macro=np.asarray([p2_m["f1_macro_valid"]],dtype=np.float32))
    print(f"Saved: {os.path.join(out_dir,name+'_both_protocols_ensemble.npz')}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_ckpt_map(s):
    out={}
    for p in (s or "").strip().split(","):
        p=p.strip()
        if not p: continue
        if "=" not in p: raise ValueError(f"Bad --ckpt-map entry: {p}")
        k,v=p.split("=",1); out[k.strip().upper()]=v.strip()
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--eval-mode",default="normal",choices=["normal","ensemble","unsupervised"])
    ap.add_argument("--ptb-refined-prefix",required=True)
    ap.add_argument("--ptbxl-database-csv",required=True)
    ap.add_argument("--external-prefixes", required=True)
    ap.add_argument("--checkpoints",default="")
    ap.add_argument("--arch",default="v3",choices=["v1","v2","v3"])
    ap.add_argument("--emb-dim",type=int,default=128)
    ap.add_argument("--out-dir",default="")
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--batch-size",type=int,default=256)
    ap.add_argument("--num-workers",type=int,default=2)
    ap.add_argument("--no-amp",action="store_true")
    ap.add_argument("--copy-x",action="store_true")
    ap.add_argument("--force-l2-normalize",action="store_true")
    ap.add_argument("--max-train-beats",type=int,default=150000)
    ap.add_argument("--k",type=int,default=75)
    ap.add_argument("--weight-mode",default="softmax",choices=["softmax","uniform","relu"])
    ap.add_argument("--softmax-temp",type=float,default=0.1)
    ap.add_argument("--agg",default="mean",choices=["mean","max","top20"])
    ap.add_argument("--hnsw-m",type=int,default=32)
    ap.add_argument("--ef-construction",type=int,default=200)
    ap.add_argument("--ef-search",type=int,default=256)
    # Shared split
    ap.add_argument("--ext-tune-frac", type=float,default=0.10,
                    help="Fraction of external records for P1 threshold tuning (default 0.10)")
    ap.add_argument("--ext-train-frac",type=float,default=0.70,
                    help="Fraction of external records for P2 FAISS index (default 0.70). "
                         "Remainder becomes the shared test set.")
    # Ensemble
    ap.add_argument("--ckpt-root",default="runs/embedder_ensemble_supcon")
    ap.add_argument("--ckpt-name",default="best.pt")
    ap.add_argument("--ckpt-map", default="")
    args=ap.parse_args()

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp=not args.no_amp
    out_dir=args.out_dir or {"normal":"runs/external_eval","unsupervised":"runs/external_eval_unsup",
                              "ensemble":"runs/external_eval_ensemble"}.get(args.eval_mode,"runs/external_eval")
    os.makedirs(out_dir,exist_ok=True)
    ext_prefixes=[x.strip() for x in args.external_prefixes.split(",") if x.strip()]
    if not ext_prefixes: raise ValueError("No external prefixes provided")

    kw=dict(bs=args.batch_size,nw=args.num_workers,amp=amp,l2n=args.force_l2_normalize,
            cpx=args.copy_x,tune_frac=args.ext_tune_frac,train_frac=args.ext_train_frac,seed=args.seed)

    if args.eval_mode in {"normal","unsupervised"}:
        ckpts=[c.strip() for c in args.checkpoints.split(",") if c.strip()]
        if not ckpts: raise ValueError(f"--checkpoints required for {args.eval_mode}")
        for cp in ckpts:
            print("\n"+"="*100+f"\nCHECKPOINT: {cp}\n"+"="*100)
            ckpt=safe_torch_load(cp,device)
            mkw=ckpt.get("model_kwargs",{}) if isinstance(ckpt,dict) and isinstance(ckpt.get("model_kwargs"),dict) else {}
            model=load_model(args.arch,args.emb_dim,device,mkw); load_checkpoint_to_model(model,ckpt)
            cpdir=os.path.join(out_dir,os.path.splitext(os.path.basename(cp))[0])
            os.makedirs(cpdir,exist_ok=True)
            ref=prepare_ptb_reference_single(model,args.ptb_refined_prefix,args.ptbxl_database_csv,device,
                                             args.batch_size,args.num_workers,amp,args.force_l2_normalize,args.copy_x,
                                             args.max_train_beats,args.seed,args.hnsw_m,args.ef_construction,args.ef_search,
                                             args.k,args.weight_mode,args.softmax_temp,args.agg)
            for ep in ext_prefixes:
                evaluate_external_single(model,ref,ep,device,out_dir=cpdir,mode_name=args.eval_mode,**kw)

    elif args.eval_mode=="ensemble":
        ckpt_map={t:os.path.join(args.ckpt_root,t,args.ckpt_name) for t in ENSEMBLE_TAGS}
        for t,p in _parse_ckpt_map(args.ckpt_map).items():
            if t not in ENSEMBLE_TAGS: raise ValueError(f"Unknown tag {t}")
            ckpt_map[t]=p
        for t in ENSEMBLE_TAGS:
            if not os.path.isfile(ckpt_map[t]): raise FileNotFoundError(f"{t}: {ckpt_map[t]}")
        ref=prepare_ptb_reference_ensemble(args.ptb_refined_prefix,args.ptbxl_database_csv,
                                           args.arch,args.emb_dim,device,
                                           args.batch_size,args.num_workers,amp,args.force_l2_normalize,args.copy_x,
                                           args.max_train_beats,args.seed,args.hnsw_m,args.ef_construction,args.ef_search,
                                           args.k,args.weight_mode,args.softmax_temp,args.agg,ckpt_map)
        ptb=load_refined_dataset(args.ptb_refined_prefix)
        fmap=load_strat_folds(args.ptbxl_database_csv)
        ti,_,_=make_split_indices_from_beats(ptb["ecg_id"],fmap)
        rng=np.random.default_rng(args.seed)
        if args.max_train_beats>0 and len(ti)>args.max_train_beats:
            ti=np.sort(rng.choice(ti,args.max_train_beats,replace=False))
        ref["ckpt_paths_by_tag"]=ckpt_map
        ref["train_y_by_tag"]={t:np.asarray(ptb["y"][ti][:,ptb["tags"].index(t):ptb["tags"].index(t)+1],dtype=np.uint8)
                               for t in ENSEMBLE_TAGS}
        edir=os.path.join(out_dir,"ensemble"); os.makedirs(edir,exist_ok=True)
        for ep in ext_prefixes:
            evaluate_external_ensemble(ref,ep,args.arch,args.emb_dim,device,out_dir=edir,**kw)
    else:
        raise ValueError(args.eval_mode)


if __name__=="__main__":
    main()
