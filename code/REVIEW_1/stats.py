"""Statistics for the review: patient-level paired bootstrap across seeds, DeLong, stratified bootstrap.

Bootstrap replicates are represented as integer weights per record (number of times the record's patient
was drawn), so AUROC and F1 for every method and seed are computed on exactly the same resample.
AUROC with weights counts tied scores as 1/2 (as in Equation 7); F1 uses the fold-9 thresholds unchanged.
A class whose resample contains no positive or no negative weight is excluded from that replicate's macro
average, mirroring compute_metrics' "macro over valid classes" rule; the fraction of such replicates is reported.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sps


# ---------------------------------------------------------------------------------------------
# weighted metrics over many replicates
# ---------------------------------------------------------------------------------------------
class _AucPrep:
    def __init__(self, scores: np.ndarray, y: np.ndarray):
        order = np.argsort(scores, kind="mergesort")
        s = scores[order]
        self.order = order
        self.y = y[order].astype(np.float64)
        self.starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]

    def auc(self, W: np.ndarray) -> np.ndarray:
        """W: (R, n) weights in the original record order -> (R,) AUROC (nan where undefined)."""
        w = W[:, self.order]
        wp = w * self.y
        wn = w - wp
        gp = np.add.reduceat(wp, self.starts, axis=1)
        gn = np.add.reduceat(wn, self.starts, axis=1)
        below = np.cumsum(gn, axis=1) - gn
        num = (gp * (below + 0.5 * gn)).sum(1)
        P, N = gp.sum(1), gn.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where((P > 0) & (N > 0), num / (P * N), np.nan)


def weighted_f1(W: np.ndarray, y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    y = y.astype(bool)
    pred = pred.astype(bool)
    tp = W @ (y & pred).astype(np.float64)
    fp = W @ (~y & pred).astype(np.float64)
    fn = W @ (y & ~pred).astype(np.float64)
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * tp / den, 0.0)


def macro_metrics(W: np.ndarray, scores: np.ndarray, y: np.ndarray, thr: np.ndarray,
                  preps: List[_AucPrep] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (macro AUROC (R,), macro F1 (R,), any_class_invalid (R,) bool)."""
    K = y.shape[1]
    preps = preps or [_AucPrep(scores[:, k], y[:, k]) for k in range(K)]
    aucs = np.stack([preps[k].auc(W) for k in range(K)], 1)
    valid = ~np.isnan(aucs)
    pred = scores >= thr[None, :]
    f1s = np.stack([weighted_f1(W, y[:, k], pred[:, k]) for k in range(K)], 1)
    f1s = np.where(valid, f1s, np.nan)
    with np.errstate(invalid="ignore"):
        return np.nanmean(aucs, 1), np.nanmean(f1s, 1), (~valid).any(1)


# ---------------------------------------------------------------------------------------------
# paired patient-level bootstrap across methods and seeds
# ---------------------------------------------------------------------------------------------
def paired_bootstrap(methods: Dict[str, Dict[int, Dict]], comparisons: Sequence[Tuple[str, str]],
                     patient_of_rec: np.ndarray, rec_ids: np.ndarray, n_boot: int, seed: int,
                     chunk: int = 500) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """methods: name -> {seed -> predictions dict (test_rec_ids, test_rec_scores, test_rec_y, thresholds)}.
    Every predictions dict must cover the same fold-10 records (rec_ids order is enforced).
    Each comparison A-B averages each method's metric over the seeds BOTH methods have, within every
    replicate, then subtracts. Returns (per-method table, comparison table)."""
    rng = np.random.default_rng(seed)
    pats, pat_index = np.unique(patient_of_rec, return_inverse=True)
    P = len(pats)

    aligned: Dict[str, Dict[int, Tuple]] = {}
    for m, by_seed in methods.items():
        aligned[m] = {}
        for s, p in by_seed.items():
            ids = np.asarray(p["test_rec_ids"])
            if not np.array_equal(ids, rec_ids):
                pos = {int(r): i for i, r in enumerate(ids)}
                sel = np.asarray([pos[int(r)] for r in rec_ids])
                sc, yy = np.asarray(p["test_rec_scores"])[sel], np.asarray(p["test_rec_y"])[sel]
            else:
                sc, yy = np.asarray(p["test_rec_scores"]), np.asarray(p["test_rec_y"])
            thr = np.asarray(p["thresholds"])
            preps = [_AucPrep(sc[:, k], yy[:, k]) for k in range(yy.shape[1])]
            aligned[m][s] = (sc, yy, thr, preps)

    ones = np.ones((1, len(rec_ids)))
    point = {m: {s: macro_metrics(ones, *v[:3], v[3]) for s, v in d.items()} for m, d in aligned.items()}
    boot = {m: {s: [[], [], []] for s in d} for m, d in aligned.items()}
    done = 0
    while done < n_boot:
        r = min(chunk, n_boot - done)
        counts = rng.multinomial(P, np.full(P, 1.0 / P), size=r).astype(np.float64)
        W = counts[:, pat_index]
        for m, d in aligned.items():
            for s, (sc, yy, thr, preps) in d.items():
                a, f, inv = macro_metrics(W, sc, yy, thr, preps)
                boot[m][s][0].append(a)
                boot[m][s][1].append(f)
                boot[m][s][2].append(inv)
        done += r
    boot = {m: {s: [np.concatenate(v[0]), np.concatenate(v[1]), np.concatenate(v[2])] for s, v in d.items()}
            for m, d in boot.items()}

    rows = []
    for m, d in aligned.items():
        seeds = sorted(d)
        auc_pt = np.array([point[m][s][0][0] for s in seeds])
        f1_pt = np.array([point[m][s][1][0] for s in seeds])
        auc_b = np.mean([boot[m][s][0] for s in seeds], 0)
        f1_b = np.mean([boot[m][s][1] for s in seeds], 0)
        rows.append({"method": m, "n_seeds": len(seeds), "seeds": ",".join(map(str, seeds)),
                     "auc_mean": auc_pt.mean(), "auc_sd_seeds": auc_pt.std(ddof=1) if len(seeds) > 1 else np.nan,
                     "auc_ci_lo": np.nanpercentile(auc_b, 2.5), "auc_ci_hi": np.nanpercentile(auc_b, 97.5),
                     "f1_mean": f1_pt.mean(), "f1_sd_seeds": f1_pt.std(ddof=1) if len(seeds) > 1 else np.nan,
                     "f1_ci_lo": np.nanpercentile(f1_b, 2.5), "f1_ci_hi": np.nanpercentile(f1_b, 97.5)})
    per_method = pd.DataFrame(rows)

    crow = []
    for a_name, b_name in comparisons:
        if a_name not in aligned or b_name not in aligned:
            continue
        seeds = sorted(set(aligned[a_name]) & set(aligned[b_name]))
        if not seeds:
            continue
        res = {"comparison": f"{a_name} − {b_name}", "A": a_name, "B": b_name, "n_seeds": len(seeds),
               "seeds": ",".join(map(str, seeds))}
        for j, met in ((0, "auc"), (1, "f1")):
            per_seed = np.array([point[a_name][s][j][0] - point[b_name][s][j][0] for s in seeds])
            diff_b = (np.mean([boot[a_name][s][j] for s in seeds], 0) - np.mean([boot[b_name][s][j] for s in seeds], 0))
            diff_b = diff_b[~np.isnan(diff_b)]
            res.update({f"d_{met}": per_seed.mean(),
                        f"d_{met}_sd_seeds": per_seed.std(ddof=1) if len(seeds) > 1 else np.nan,
                        f"d_{met}_min_seed": per_seed.min(), f"d_{met}_max_seed": per_seed.max(),
                        f"d_{met}_seeds_positive": int((per_seed > 0).sum()),
                        f"d_{met}_ci_lo": np.percentile(diff_b, 2.5), f"d_{met}_ci_hi": np.percentile(diff_b, 97.5),
                        f"d_{met}_ci90_lo": np.percentile(diff_b, 5.0),  # one-sided 95% lower bound
                        f"d_{met}_p_boot": float(min(1.0, 2 * min((diff_b <= 0).mean(), (diff_b >= 0).mean())))})
        inv = np.mean([np.mean(boot[a_name][s][2]) for s in seeds])
        res["frac_replicates_missing_a_class"] = inv
        res["n_boot"] = n_boot
        crow.append(res)
    return per_method, pd.DataFrame(crow)


def record_bootstrap_ci(stat_fn, n: int, n_boot: int, seed: int, clusters: np.ndarray = None) -> Tuple[float, float]:
    """Generic percentile CI. stat_fn(index_array) -> float. clusters: optional cluster id per unit."""
    rng = np.random.default_rng(seed)
    vals = []
    if clusters is None:
        for _ in range(n_boot):
            vals.append(stat_fn(rng.integers(0, n, n)))
    else:
        uc, inv = np.unique(clusters, return_inverse=True)
        members = [np.flatnonzero(inv == i) for i in range(len(uc))]
        for _ in range(n_boot):
            pick = rng.integers(0, len(uc), len(uc))
            vals.append(stat_fn(np.concatenate([members[i] for i in pick])))
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------------------------------------
# DeLong (paired, same cases) and stratified bootstrap for a single binary label
# ---------------------------------------------------------------------------------------------
def _midrank(x: np.ndarray) -> np.ndarray:
    return sps.rankdata(x, method="average")


def delong_paired(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray) -> Tuple[float, float, float]:
    """AUROC(a) - AUROC(b), z and two-sided p (Sun & Xu fast DeLong)."""
    y = np.asarray(y).astype(bool)
    m, n = int(y.sum()), int((~y).sum())
    aucs, v10, v01 = [], [], []
    for s in (s_a, s_b):
        pos, neg = s[y], s[~y]
        tx, ty, tz = _midrank(pos), _midrank(neg), _midrank(np.r_[pos, neg])
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[:m] - tx) / n)
        v01.append(1.0 - (tz[m:] - ty) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    cov = s10 / m + s01 / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    z = diff / np.sqrt(var) if var > 0 else np.nan
    p = 2 * sps.norm.sf(abs(z)) if var > 0 else np.nan
    return float(diff), float(z), float(p)


def stratified_bootstrap_auc_diff(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n_boot: int, seed: int):
    """Percentile CI for AUROC(a) - AUROC(b), resampling positives and negatives separately."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    pi, ni = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.r_[rng.choice(pi, len(pi)), rng.choice(ni, len(ni))]
        diffs[b] = roc_auc_score(y[idx], s_a[idx]) - roc_auc_score(y[idx], s_b[idx])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float((diffs >= 0).mean())
