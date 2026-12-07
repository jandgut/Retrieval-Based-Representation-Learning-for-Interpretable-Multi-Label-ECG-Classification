"""Evaluation of one trained encoder / classifier. Produces everything the aggregators need:

predictions/<readout>.npz   record-level val/test scores, labels, fold-9 thresholds (one file per readout)
metrics.json                flat metrics for every readout + neighbourhood/weight summaries
sweep_k_tau.csv             A4: 25 (k, tau) settings, val and test metrics
weights_*.csv/.png          C : neighbour-weight statistics on fold-10 beats, weighting comparison
fig3_*.csv/json             C : full decomposition of the Figure 3 query (when it is a fold-10 beat)
test_neighbours_k75.npz     the k=75 neighbourhoods of all fold-10 beats (for later re-analysis)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from REVIEW_1 import config as C  # noqa: E402
from REVIEW_1.common import (LOG, PTBData, Timer, build_index, evaluate_split_scores, flat_metrics, l2n,  # noqa: E402
                             neighbour_weights, ptb, run_encoder, save_json, save_predictions, search,
                             val_only_metrics, vote)
from REVIEW_1.inputs import BeatDataset, InputSpec, get_spec  # noqa: E402
from retrieval_coherence_test import (compute_class_conditional_coherence_single_space,  # noqa: E402
                                      compute_global_coherence)


def embed_split(model, spec: InputSpec, idx: np.ndarray, device, pooled: bool = False, classifier: bool = False):
    return run_encoder(model, BeatDataset(spec, idx, mode="eval"), device, classifier=classifier, pooled=pooled)


# ---------------------------------------------------------------------------------------------
# Used during training for checkpoint selection (fold 9 only)
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def val_retrieval_metrics(model, spec: InputSpec, device) -> Dict[str, float]:
    d = ptb()
    ref = embed_split(model, spec, d.ref_idx, device)["emb"]
    val = embed_split(model, spec, d.val_idx, device)["emb"]
    index = build_index(ref)
    sims, neigh = search(index, val, C.K)
    return val_only_metrics(vote(sims, neigh, d.y[d.ref_idx], C.K, C.WEIGHT_MODE, C.TAU), d)


# ---------------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------------
def retrieval_sweep(v: Tuple[np.ndarray, np.ndarray], t: Tuple[np.ndarray, np.ndarray], ref_y: np.ndarray,
                    d: PTBData, exact: Optional[Dict[int, Tuple]] = None) -> pd.DataFrame:
    """exact: {k: (val_search, test_search)} from a dedicated k-NN search, used instead of truncating the
    K_MAX search so that e.g. the default k=75 row equals the reported kNN result exactly."""
    rows = []
    exact = exact or {}
    for k in C.SWEEP_K:
        vk, tk = exact.get(k, (v, t))
        for tau in C.SWEEP_TAU:
            res = evaluate_split_scores(vote(*vk, ref_y, k, "softmax", tau), vote(*tk, ref_y, k, "softmax", tau), d)
            fm = flat_metrics(res)
            rows.append({"k": k, "tau": tau, **{c: fm[c] for c in fm if c != "thresholds"}})
    df = pd.DataFrame(rows)
    df["is_default"] = (df.k == C.K) & np.isclose(df.tau, C.TAU)
    df["val_rank_f1"] = df["val_f1_macro"].rank(ascending=False, method="min").astype(int)
    df["val_rank_auc"] = df["val_auc_macro"].rank(ascending=False, method="min").astype(int)
    return df


def knn_readouts(prefix: str, ref_feat: np.ndarray, val_feat: np.ndarray, test_feat: np.ndarray, d: PTBData,
                 out_dir: Path, normalise: bool = True) -> Dict[str, Any]:
    """kNN readout on arbitrary features: default (k=75, tau=0.1) and the (k, tau) chosen on fold 9."""
    f = (lambda a: l2n(a)) if normalise else (lambda a: np.asarray(a, np.float32))
    index = build_index(f(ref_feat))
    ref_y = d.y[d.ref_idx]
    qv, qt = f(val_feat), f(test_feat)
    v = search(index, qv, C.K_MAX)
    t = search(index, qt, C.K_MAX)
    v75, t75 = search(index, qv, C.K), search(index, qt, C.K)
    out: Dict[str, Any] = {}
    res = evaluate_split_scores(vote(*v75, ref_y, C.K), vote(*t75, ref_y, C.K), d)
    save_predictions(out_dir / "predictions" / f"{prefix}.npz", res)
    out[prefix] = flat_metrics(res)
    sw = retrieval_sweep(v, t, ref_y, d, exact={C.K: (v75, t75)})
    sw.to_csv(out_dir / f"sweep_{prefix}.csv", index=False)
    best = sw.sort_values(["val_f1_macro", "val_auc_macro"], ascending=False).iloc[0]
    k_b, tau_b = int(best.k), float(best.tau)
    vb, tb = (v75, t75) if k_b == C.K else (v, t)
    res_b = evaluate_split_scores(vote(*vb, ref_y, k_b, "softmax", tau_b), vote(*tb, ref_y, k_b, "softmax", tau_b), d)
    save_predictions(out_dir / "predictions" / f"{prefix}_tuned.npz", res_b, k=k_b, tau=tau_b)
    out[f"{prefix}_tuned"] = {**flat_metrics(res_b), "k": k_b, "tau": tau_b}
    out[f"{prefix}_coherence"] = coherence(t[1][:, :C.K], d)
    out[f"{prefix}_similarity"] = {"test_top1_sim_median": float(np.median(t[0][:, 0])),
                                   "test_sim_range_median": float(np.median(t[0][:, 0] - t[0][:, C.K - 1]))}
    return out


def coherence(neigh_test: np.ndarray, d: PTBData) -> Dict[str, Any]:
    qy = d.y[d.test_idx]
    ry = d.y[d.ref_idx]
    return {"class_macro": compute_class_conditional_coherence_single_space(qy, ry, neigh_test, d.tags),
            "global": compute_global_coherence(qy, ry, neigh_test)}


class _MLP(nn.Module):
    def __init__(self, d_in: int, n_out: int, hidden: int = 512, p: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), nn.Dropout(p), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


def train_probe(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, Xte: np.ndarray, d: PTBData, kind: str,
                seed: int, device) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Frozen-feature head trained with BCE on all fold 1-8 beats; epoch chosen by fold-9 record macro F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device

    def to_t(a):
        return torch.from_numpy(np.asarray(a, dtype=np.float32)).to(dev)

    Xt = to_t(Xtr)
    mu = Xt.mean(0, keepdim=True)
    sd = Xt.std(0, keepdim=True).clamp_min(1e-6)
    Xt = (Xt - mu) / sd
    Xv = (to_t(Xva) - mu) / sd
    Xs = (to_t(Xte) - mu) / sd
    yt = to_t(ytr)
    n, dim = Xt.shape
    head = (nn.Linear(dim, ytr.shape[1]) if kind == "linear" else _MLP(dim, ytr.shape[1])).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=C.PROBE_LR, weight_decay=C.PROBE_WD)
    crit = nn.BCEWithLogitsLoss()

    @torch.no_grad()
    def predict(X):
        head.eval()
        out = torch.cat([torch.sigmoid(head(X[i:i + 65536])) for i in range(0, len(X), 65536)])
        return out.float().cpu().numpy()

    best, best_state, best_ep, bad, hist = -1.0, None, -1, 0, []
    for ep in range(1, C.PROBE_MAX_EPOCHS + 1):
        head.train()
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, C.PROBE_BATCH):
            idx = perm[i:i + C.PROBE_BATCH]
            loss = crit(head(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        m = val_only_metrics(predict(Xv), d)
        hist.append({"epoch": ep, "train_loss": tot / n, **m})
        if m["val_f1_macro"] > best + 1e-6:
            best, best_ep, bad = m["val_f1_macro"], ep, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= C.PROBE_PATIENCE:
                break
    head.load_state_dict(best_state)
    return predict(Xv), predict(Xs), {"best_epoch": best_ep, "best_val_f1": best, "history": hist,
                                      "feature_dim": int(dim), "kind": kind}


# ---------------------------------------------------------------------------------------------
# C: neighbour weights
# ---------------------------------------------------------------------------------------------
def _describe(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {"mean": float(x.mean()), "p5": q[0], "q1": q[1], "median": q[2], "q3": q[3], "p95": q[4],
            "min": float(x.min()), "max": float(x.max())}


def weight_analysis(t75, v75, d: PTBData, out_dir: Path, name: str) -> Dict[str, Any]:
    sims, neigh = t75
    ref_y = d.y[d.ref_idx]
    w = neighbour_weights(sims, "softmax", C.TAU)
    ws = -np.sort(-w, axis=1)
    per_beat = pd.DataFrame({
        "query_beat": d.test_idx,
        "ecg_id": d.ecg_id[d.test_idx],
        "sim_top1": sims[:, 0],
        "sim_k": sims[:, -1],
        "sim_range": sims[:, 0] - sims[:, -1],
        "w_top1": ws[:, 0],
        "w_top8": ws[:, :8].sum(1),
        "neff": 1.0 / np.square(w).sum(1),
    })
    ref_ecg = d.ecg_id[d.ref_idx][neigh]
    srt = np.sort(ref_ecg, axis=1)
    per_beat["n_ref_records"] = 1 + (np.diff(srt, axis=1) != 0).sum(1)
    run_max = np.ones(len(srt), dtype=np.int64)
    cur = np.ones(len(srt), dtype=np.int64)
    for j in range(1, srt.shape[1]):
        same = srt[:, j] == srt[:, j - 1]
        cur = np.where(same, cur + 1, 1)
        run_max = np.maximum(run_max, cur)
    per_beat["max_neigh_same_record"] = run_max
    ref_pat = d.patients(d.ecg_id[d.ref_idx])
    q_pat = d.patients(d.ecg_id[d.test_idx])
    per_beat["n_neigh_same_patient_as_query"] = (ref_pat[neigh] == q_pat[:, None]).sum(1)
    per_beat.to_csv(out_dir / "weights_per_test_beat.csv.gz", index=False)

    summ = {c: _describe(per_beat[c].values) for c in
            ["sim_top1", "sim_k", "sim_range", "w_top1", "w_top8", "neff", "n_ref_records", "max_neigh_same_record"]}
    summ["uniform_reference"] = {"w_each": 1.0 / C.K, "w_top8": 8.0 / C.K, "neff": float(C.K)}
    summ["fraction_beats_with_same_patient_neighbour"] = float((per_beat.n_neigh_same_patient_as_query > 0).mean())
    summ["n_patients_shared_test_vs_reference"] = int(len(np.intersect1d(np.unique(q_pat), np.unique(ref_pat))))
    pd.DataFrame([{"statistic": k, **v} for k, v in summ.items() if isinstance(v, dict) and "median" in v]) \
        .to_csv(out_dir / "weights_summary.csv", index=False)

    # record level: how many distinct reference beats / records feed one record score
    flat = pd.DataFrame({"rec": np.repeat(d.ecg_id[d.test_idx], neigh.shape[1]),
                         "ref_beat": d.ref_idx[neigh].ravel(), "ref_rec": ref_ecg.ravel()})
    g = flat.groupby("rec")
    rec = pd.DataFrame({"n_query_beats": per_beat.groupby("ecg_id").size(),
                        "n_unique_ref_beats": g.ref_beat.nunique(), "n_unique_ref_records": g.ref_rec.nunique()})
    rec.to_csv(out_dir / "weights_per_test_record.csv.gz")
    summ["record_level"] = {c: _describe(rec[c].values) for c in rec.columns}

    # weighting comparison (C2): uniform vs progressively sharper softmax, same neighbourhoods
    rows = []
    modes = [("uniform", None)] + [("softmax", t) for t in C.WEIGHT_TAUS]
    for mode, tau in modes:
        res = evaluate_split_scores(vote(*v75, ref_y, C.K, mode, tau or 1.0), vote(*t75, ref_y, C.K, mode, tau or 1.0), d)
        ww = neighbour_weights(sims, mode, tau or 1.0)
        fm = flat_metrics(res)
        rows.append({"weighting": mode if tau is None else f"softmax tau={tau}",
                     "test_neff_median": float(np.median(1.0 / np.square(ww).sum(1))),
                     "test_w_top1_median": float(np.median(ww.max(1))),
                     **{k: fm[k] for k in ["val_auc_macro", "val_f1_macro", "test_auc_macro", "test_f1_macro"]}})
        if mode == "uniform":
            save_predictions(out_dir / "predictions" / "knn_uniform.npz", res)
            summ["knn_uniform_metrics"] = fm
    pd.DataFrame(rows).to_csv(out_dir / "weights_mode_comparison.csv", index=False)
    summ["mode_comparison"] = rows

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ax[0].hist(per_beat.sim_range, bins=80, color="#4c72b0")
    ax[0].set_title("top-1 minus 75th similarity")
    ax[1].hist(per_beat.neff, bins=80, color="#55a868")
    ax[1].axvline(C.K, color="k", ls="--", lw=1)
    ax[1].set_title("effective neighbours 1/Σw²  (dashed: uniform)")
    ax[2].hist(per_beat.w_top8, bins=80, color="#c44e52")
    ax[2].axvline(8 / C.K, color="k", ls="--", lw=1)
    ax[2].set_title("weight mass of top-8 (dashed: 8/75)")
    fig.suptitle(f"{name}: neighbour weights on PTB-XL fold-10 beats (k={C.K}, tau={C.TAU})")
    fig.tight_layout()
    fig.savefig(out_dir / "weights_hist.png", dpi=130)
    plt.close(fig)
    return summ


def fig3_decomposition(t75, d: PTBData, res: Dict[str, Any], out_dir: Path) -> Optional[Dict[str, Any]]:
    g = int(C.FIG3_QUERY_BEAT)
    pos = int(np.searchsorted(d.test_idx, g))
    if pos >= len(d.test_idx) or d.test_idx[pos] != g:
        return None
    sims, neigh = t75
    ref_y = d.y[d.ref_idx]
    s, n = sims[pos], neigh[pos]
    w = neighbour_weights(s[None], "softmax", C.TAU)[0]
    lab = ref_y[n].astype(np.float32)
    contrib = w[:, None] * lab
    beat_score = contrib.sum(0)
    vote_score = vote(s[None], n[None], ref_y, C.K)[0]
    ref_beats = d.ref_idx[n]
    ref_ecg = d.ecg_id[ref_beats]
    df = pd.DataFrame({"rank": np.arange(1, len(n) + 1), "ref_beat": ref_beats, "ref_ecg_id": ref_ecg,
                       "ref_patient": d.patients(ref_ecg), "similarity": s.astype(np.float64),
                       "weight_softmax": w, "weight_uniform": 1.0 / len(n)})
    for i, t in enumerate(d.tags):
        df[f"label_{t}"] = lab[:, i].astype(int)
    for i, t in enumerate(d.tags):
        df[f"contrib_{t}"] = contrib[:, i]
    df.to_csv(out_dir / "fig3_query_neighbours.csv", index=False, float_format="%.9f")

    ecg = int(d.ecg_id[g])
    rec_pos = np.flatnonzero(d.ecg_id[d.test_idx] == ecg)
    rs, rn = sims[rec_pos], neigh[rec_pos]
    beats_soft = vote(rs, rn, ref_y, C.K)
    beats_unif = vote(rs, rn, ref_y, C.K, "uniform")
    bdf = pd.DataFrame(beats_soft, columns=[f"score_{t}" for t in d.tags])
    bdf.insert(0, "beat", d.test_idx[rec_pos])
    for i, t in enumerate(d.tags):
        bdf[f"uniform_{t}"] = beats_unif[:, i]
    bdf.to_csv(out_dir / "fig3_record_beats.csv", index=False, float_format="%.6f")
    rid = list(res["test_rec_ids"]).index(ecg) if ecg in set(res["test_rec_ids"].tolist()) else None
    rec_score = beats_soft.mean(0)
    thr = res["thresholds"]
    out = {
        "query_beat": g, "ecg_id": ecg, "patient": int(d.patients(np.array([ecg]))[0]),
        "query_labels": [t for i, t in enumerate(d.tags) if d.y[g, i]],
        "similarity_max": float(s.max()), "similarity_min": float(s.min()), "similarity_range": float(s.max() - s.min()),
        "weight_top1": float(w.max()), "weight_top8": float(np.sort(w)[::-1][:8].sum()),
        "neff": float(1.0 / np.square(w).sum()), "uniform_weight": 1.0 / len(n),
        "beat_score": {t: float(beat_score[i]) for i, t in enumerate(d.tags)},
        "beat_score_uniform": {t: float(lab[:, i].mean()) for i, t in enumerate(d.tags)},
        "decomposition_max_abs_error": float(np.abs(beat_score - vote_score).max()),
        "n_neighbours_from_distinct_records": int(len(np.unique(ref_ecg))),
        "record_n_beats": int(len(rec_pos)),
        "record_score": {t: float(rec_score[i]) for i, t in enumerate(d.tags)},
        "record_score_matches_predictions_file": (bool(np.allclose(rec_score, res["test_rec_scores"][rid], atol=1e-5))
                                                  if rid is not None else None),
        "thresholds": {t: float(thr[i]) for i, t in enumerate(d.tags)},
        "record_predicted": [t for i, t in enumerate(d.tags) if rec_score[i] >= thr[i]],
        "record_labels": [t for i, t in enumerate(d.tags) if d.y[g, i]],
    }
    save_json(out, out_dir / "fig3_summary.json")
    return out


# ---------------------------------------------------------------------------------------------
# Full evaluations
# ---------------------------------------------------------------------------------------------
def eval_encoder(run_name: str, model, spec: InputSpec, out_dir: Path, device, probes: bool, seed: int = 0) -> Dict:
    d = ptb()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"run": run_name, "input": spec.name, "n_ref": int(len(d.ref_idx)),
                               "n_val_beats": int(len(d.val_idx)), "n_test_beats": int(len(d.test_idx))}
    with Timer(f"{run_name}: embedding"):
        if probes:
            tr = embed_split(model, spec, d.train_idx, device, pooled=True)
            pos = np.searchsorted(d.train_idx, d.ref_idx)
            ref_emb, ref_pool = tr["emb"][pos], tr["pooled"][pos]
        else:
            tr = None
            ref_emb = embed_split(model, spec, d.ref_idx, device)["emb"]
        va = embed_split(model, spec, d.val_idx, device, pooled=probes)
        te = embed_split(model, spec, d.test_idx, device, pooled=probes)

    ref_y = d.y[d.ref_idx]
    index = build_index(ref_emb)
    v75, t75 = search(index, va["emb"], C.K), search(index, te["emb"], C.K)
    v150, t150 = search(index, va["emb"], C.K_MAX), search(index, te["emb"], C.K_MAX)

    res = evaluate_split_scores(vote(*v75, ref_y, C.K), vote(*t75, ref_y, C.K), d)
    save_predictions(out_dir / "predictions" / "knn.npz", res)
    summary["knn"] = flat_metrics(res)
    np.savez_compressed(out_dir / "test_neighbours_k75.npz", sims=t75[0], ref_pos=t75[1].astype(np.int32),
                        ref_beat=d.ref_idx[t75[1]].astype(np.int32), query_beat=d.test_idx.astype(np.int32))
    LOG.info("%s knn: val AUROC/F1 %.4f/%.4f  test %.4f/%.4f", run_name, summary["knn"]["val_auc_macro"],
             summary["knn"]["val_f1_macro"], summary["knn"]["test_auc_macro"], summary["knn"]["test_f1_macro"])

    with Timer(f"{run_name}: A4 sweep"):
        sw = retrieval_sweep(v150, t150, ref_y, d, exact={C.K: (v75, t75)})
        sw.to_csv(out_dir / "sweep_k_tau.csv", index=False)
        best = sw.sort_values(["val_f1_macro", "val_auc_macro"], ascending=False).iloc[0]
        summary["sweep"] = {"val_selected_k": int(best.k), "val_selected_tau": float(best.tau),
                            "default_val_rank_f1": int(sw.loc[sw.is_default, "val_rank_f1"].iloc[0]),
                            "default_val_rank_auc": int(sw.loc[sw.is_default, "val_rank_auc"].iloc[0])}
    with Timer(f"{run_name}: coherence + weights"):
        summary["coherence"] = coherence(t75[1], d)
        summary["weights"] = weight_analysis(t75, v75, d, out_dir, run_name)
        summary["knn_uniform"] = summary["weights"].pop("knn_uniform_metrics")
        summary["fig3"] = fig3_decomposition(t75, d, res, out_dir)

    if probes:
        summary["probes"] = {}
        ytr = d.y[d.train_idx]
        for feat_name, Xtr, Xva, Xte, kinds in [
            ("emb", tr["emb"], va["emb"], te["emb"], ["linear", "mlp"]),
            ("pool", tr["pooled"], va["pooled"], te["pooled"], ["linear"]),
        ]:
            for kind in kinds:
                with Timer(f"{run_name}: {kind} probe on {feat_name}"):
                    pv, pt, info = train_probe(Xtr, ytr, Xva, Xte, d, kind, seed, device)
                    r = evaluate_split_scores(pv, pt, d)
                    save_predictions(out_dir / "predictions" / f"{kind}_{feat_name}.npz", r)
                    summary[f"{kind}_{feat_name}"] = flat_metrics(r)
                    summary["probes"][f"{kind}_{feat_name}"] = info
        with Timer(f"{run_name}: kNN on pooled features"):
            summary.update(knn_readouts("knn_pool", ref_pool, va["pooled"], te["pooled"], d, out_dir))
    save_json(summary, out_dir / "metrics.json")
    return summary


def eval_classifier(run_name: str, model, out_dir: Path, device, seed: int = 0, spec: Optional[InputSpec] = None) -> Dict:
    d = ptb()
    spec = spec or get_spec("v2stack")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"run": run_name, "input": spec.name}
    with Timer(f"{run_name}: classifier forward"):
        tr = embed_split(model, spec, d.train_idx, device, pooled=True, classifier=True)
        va = embed_split(model, spec, d.val_idx, device, pooled=True, classifier=True)
        te = embed_split(model, spec, d.test_idx, device, pooled=True, classifier=True)
    res = evaluate_split_scores(va["probs"], te["probs"], d)
    save_predictions(out_dir / "predictions" / "head.npz", res)
    summary["head"] = flat_metrics(res)
    LOG.info("%s head: val AUROC/F1 %.4f/%.4f  test %.4f/%.4f", run_name, summary["head"]["val_auc_macro"],
             summary["head"]["val_f1_macro"], summary["head"]["test_auc_macro"], summary["head"]["test_f1_macro"])
    pos = np.searchsorted(d.train_idx, d.ref_idx)
    with Timer(f"{run_name}: kNN on classifier features"):
        summary.update(knn_readouts("knn_pool", tr["pooled"][pos], va["pooled"], te["pooled"], d, out_dir))
    with Timer(f"{run_name}: linear probe on classifier features"):
        pv, pt, info = train_probe(tr["pooled"], d.y[d.train_idx], va["pooled"], te["pooled"], d, "linear", seed, device)
        r = evaluate_split_scores(pv, pt, d)
        save_predictions(out_dir / "predictions" / "linear_pool.npz", r)
        summary["linear_pool"] = flat_metrics(r)
        summary["probes"] = {"linear_pool": info}
    save_json(summary, out_dir / "metrics.json")
    return summary
