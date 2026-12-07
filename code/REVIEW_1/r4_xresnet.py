"""Round 4, X3: xresnet1d101 from the PTB-XL benchmark (Strodthoff et al. 2021, IEEE JBHI; ecg_ptbxl_benchmarking),
trained on the five diagnostic superclasses and made case-traceable by indexing its features, without retraining.

Benchmark protocol reproduced (code/models/fastai_model.py, code/models/xresnet1d.py, code/utils/utils.py):
  * data: PTB-XL 1.0.3 records100 (100 Hz, 10 s), superdiagnostic labels = diagnostic_class of every SCP code with
    diagnostic == 1 in scp_statements.csv (likelihood ignored), records with >= 1 label; folds 1-8 train, 9 val, 10 test;
    one StandardScaler (all leads pooled) fitted on the training signals;
  * model: xresnet1d101 (expansion 4, layers [3, 4, 23, 3], kernel size 5, stem 32-32-64), concat-pool head with one
    128-unit hidden layer (BN, dropout 0.25 / 0.5, ReLU), Kaiming-normal initialisation, zero-init last BN of each block;
  * training: random 2.5-s crops (250 samples) of each training record per epoch, batch 128, 50 epochs, one-cycle
    (max lr 1e-2, div 25, pct_start 0.3, cosine, final div 1e4, momentum 0.95->0.85->0.95), AdamW (betas 0.9/0.99,
    true weight decay 1e-2), BCE with logits; final-epoch model (no early stopping, as in the benchmark);
  * inference: 2.5-s crops with stride 1.25 s (7 crops per record), record score = max of the crop sigmoids.
Readouts on the same trained network (fold-9 thresholds for all):
  (a) its own sigmoid head; (b) kNN over its pooled penultimate features (AdaptiveConcatPool output; record feature =
  mean over the 7 crops, L2-normalised) with the TRAINING records as references, cosine similarity, softmax weights,
  default k = 75 / tau = 0.1 and the (k, tau) chosen on fold 9 from the 25-setting A4 grid; (c) a linear head trained on
  the frozen pooled record features (BCE, epoch chosen by fold-9 macro F1, as the A2 probes).
"""
from __future__ import annotations

import ast
import os
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from REVIEW_1 import config as C
from REVIEW_1.common import LOG, build_index, l2n, save_json, save_predictions, search, vote
from eval_faiss_hnsw import compute_metrics, tune_thresholds_max_f1

REC100_ROOT = C.PTBXL_DIR        # PTB-XL 1.0.3 root (contains records100/, ptbxl_database.csv, scp_statements.csv)
RAW_ZIP_DIR = Path(os.environ.get("PTBXL_ZIP_DIR", str(C.DATA_ROOT)))   # fallback only: folder with the PhysioNet "ptbxl.zip"
CACHE = C.WORK_ROOT / "derived" / "x3_ptbxl100"
TAGS = list(C.TAGS)                                # ["CD", "HYP", "MI", "NORM", "STTC"] (benchmark order is sorted too)
FS = 100
INPUT = 250
STRIDE_VALID = 125
HP = dict(bs=128, epochs=50, lr=1e-2, wd=1e-2, div_factor=25.0, pct_start=0.3, final_div_factor=1e4,
          betas=(0.9, 0.99), moms=(0.95, 0.85), kernel_size=5, lin_ftrs_head=[128], ps_head=0.5)


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------
def _find_root() -> Path:
    """records100 of PTB-XL 1.0.3, extracted from the PhysioNet zip to local disk (small files are slow on NFS)."""
    import os
    import subprocess
    for p in [REC100_ROOT] + sorted(REC100_ROOT.glob("*")):
        if (p / "ptbxl_database.csv").exists() and (p / "records100").exists():
            return p
    tmp = Path(f"/tmp/x3_ptbxl100_{os.getpid()}")
    tmp.mkdir(parents=True, exist_ok=True)
    LOG.info("x3_prep: extracting records100 from %s to %s", RAW_ZIP_DIR / "ptbxl.zip", tmp)
    subprocess.run(["unzip", "-q", "-o", str(RAW_ZIP_DIR / "ptbxl.zip"), "*/records100/*", "*/ptbxl_database.csv",
                    "*/scp_statements.csv", "-d", str(tmp)], check=True)
    for p in sorted(tmp.glob("*")):
        if (p / "ptbxl_database.csv").exists() and (p / "records100").exists():
            return p
    raise FileNotFoundError(f"records100 not found under {tmp}")


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def superdiagnostic_labels(db: pd.DataFrame, scp_csv: Path) -> List[List[str]]:
    agg = pd.read_csv(scp_csv, index_col=0)
    agg = agg[agg.diagnostic == 1]
    out = []
    for codes in db.scp_codes:
        d = ast.literal_eval(codes) if isinstance(codes, str) else codes
        s = sorted({agg.loc[k].diagnostic_class for k in d if k in agg.index})
        out.append(s)
    return out


def prepare_data(force: bool = False) -> Path:
    import wfdb
    f = CACHE / "data.npz"
    if f.exists() and not force:
        return f
    CACHE.mkdir(parents=True, exist_ok=True)
    root = _find_root()
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    labs = superdiagnostic_labels(db, root / "scp_statements.csv")
    y = np.array([[int(t in l) for t in TAGS] for l in labs], np.uint8)
    keep = y.sum(1) > 0
    ids = db.index.values[keep]
    if C.SMOKE:
        rng = np.random.default_rng(0)
        sel = np.concatenate([rng.choice(ids[(db.loc[ids].strat_fold.values == fo)], n, replace=False)
                              for fo, n in ((1, 300), (2, 300), (9, 120), (10, 120))])
        keep_ids = set(sel.tolist())
        keep = np.array([i in keep_ids for i in db.index.values]) & keep
        ids = db.index.values[keep]
    X = np.empty((len(ids), 1000, 12), np.float32)
    t0 = time.time()
    for i, e in enumerate(ids):
        sig, _ = wfdb.rdsamp(str(root / db.loc[e, "filename_lr"]))
        X[i] = sig.astype(np.float32)
        if i % 2000 == 0:
            LOG.info("x3_prep: %d/%d records (%.0fs)", i, len(ids), time.time() - t0)
    folds = db.loc[ids, "strat_fold"].values.astype(int)
    tr = folds <= 8
    mu = float(X[tr].astype(np.float64).mean())
    sd = float(X[tr].astype(np.float64).std())
    X = (X - mu) / sd
    np.savez(f, X=X, y=y[keep], ecg_id=ids.astype(np.int64), fold=folds,
             patient=db.loc[ids, "patient_id"].values.astype(np.int64))
    save_json({"n_records": int(len(ids)), "n_train": int(tr.sum()), "n_val": int((folds == 9).sum()),
               "n_test": int((folds == 10).sum()), "scaler_mean": mu, "scaler_std": sd, "tags": TAGS,
               "label_rule": "diagnostic_class of every scp_code with diagnostic == 1 (likelihood ignored); records "
                             "with >= 1 superclass kept", "source": str(root),
               "positives_train": dict(zip(TAGS, y[keep][tr].sum(0).tolist())),
               "zip_sha256": _sha256(RAW_ZIP_DIR / "ptbxl.zip") if (RAW_ZIP_DIR / "ptbxl.zip").exists() else None}, CACHE / "data_info.json")
    if str(root).startswith("/tmp/x3_ptbxl100_"):
        import shutil
        shutil.rmtree(root.parent, ignore_errors=True)
    LOG.info("x3_prep: saved %s (%d records)", f, len(ids))
    return f


def load_data() -> Dict[str, np.ndarray]:
    z = np.load(CACHE / "data.npz")
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------------------------
# model: xresnet1d101 + concat-pool head (ecg_ptbxl_benchmarking code/models/xresnet1d.py, basic_conv1d.py)
# ---------------------------------------------------------------------------------------------
def _conv(ni, nf, ks=3, stride=1):
    return nn.Conv1d(ni, nf, kernel_size=ks, stride=stride, padding=ks // 2, bias=False)


def conv_layer(ni, nf, ks=3, stride=1, zero_bn=False, act=True):
    bn = nn.BatchNorm1d(nf)
    nn.init.constant_(bn.weight, 0.0 if zero_bn else 1.0)
    layers = [_conv(ni, nf, ks, stride), bn]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    def __init__(self, expansion, ni, nh, stride=1, kernel_size=3):
        super().__init__()
        nf, ni = nh * expansion, ni * expansion
        if expansion == 1:
            layers = [conv_layer(ni, nh, kernel_size, stride=stride), conv_layer(nh, nf, kernel_size, zero_bn=True, act=False)]
        else:
            layers = [conv_layer(ni, nh, 1), conv_layer(nh, nh, kernel_size, stride=stride),
                      conv_layer(nh, nf, 1, zero_bn=True, act=False)]
        self.convs = nn.Sequential(*layers)
        self.idconv = nn.Identity() if ni == nf else conv_layer(ni, nf, 1, act=False)
        self.pool = nn.Identity() if stride == 1 else nn.AvgPool1d(2, ceil_mode=True)

    def forward(self, x):
        return F.relu(self.convs(x) + self.idconv(self.pool(x)))


class AdaptiveConcatPool1d(nn.Module):
    def forward(self, x):
        return torch.cat([F.adaptive_max_pool1d(x, 1), F.adaptive_avg_pool1d(x, 1)], 1).flatten(1)


def bn_drop_lin(n_in, n_out, bn=True, p=0.0, actn=None):
    layers = [nn.BatchNorm1d(n_in)] if bn else []
    if p != 0:
        layers.append(nn.Dropout(p))
    layers.append(nn.Linear(n_in, n_out))
    if actn is not None:
        layers.append(actn)
    return layers


class XResNet1d(nn.Module):
    def __init__(self, expansion, layers, input_channels=12, num_classes=5, kernel_size=5, lin_ftrs_head=(128,),
                 ps_head=0.5):
        super().__init__()
        sizes = [input_channels, 32, 32, 64]
        stem = [conv_layer(sizes[i], sizes[i + 1], ks=kernel_size, stride=2 if i == 0 else 1) for i in range(3)]
        block_szs = [64 // expansion, 64, 128, 256, 512] + [256] * (len(layers) - 4)
        blocks = [self._make_layer(expansion, block_szs[i], block_szs[i + 1], l, 1 if i == 0 else 2, kernel_size)
                  for i, l in enumerate(layers)]
        self.body = nn.Sequential(*stem, nn.MaxPool1d(kernel_size=3, stride=2, padding=1), *blocks)
        nf = block_szs[-1] * expansion
        lin = [2 * nf] + list(lin_ftrs_head) + [num_classes]
        ps = [ps_head / 2] * (len(lin) - 2) + [ps_head]
        actns = [nn.ReLU(inplace=True)] * (len(lin) - 2) + [None]
        self.pool = AdaptiveConcatPool1d()
        head = []
        for ni, no, p, a in zip(lin[:-1], lin[1:], ps, actns):
            head += bn_drop_lin(ni, no, True, p, a)
        self.head = nn.Sequential(*head)
        self.feature_dim = 2 * nf
        _init_cnn(self)

    @staticmethod
    def _make_layer(expansion, ni, nf, blocks, stride, kernel_size):
        return nn.Sequential(*[ResBlock(expansion, ni if i == 0 else nf, nf, stride if i == 0 else 1, kernel_size)
                               for i in range(blocks)])

    def forward(self, x, return_features=False):
        feat = self.pool(self.body(x))
        out = self.head(feat)
        return (out, feat) if return_features else out


def _init_cnn(m):
    if getattr(m, "bias", None) is not None:
        nn.init.constant_(m.bias, 0)
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight)
    for c in m.children():
        _init_cnn(c)


def xresnet1d101(**kw):
    return XResNet1d(4, [3, 4, 23, 3], **kw)


# ---------------------------------------------------------------------------------------------
# training / inference
# ---------------------------------------------------------------------------------------------
def crop_starts(L=1000, size=INPUT, stride=STRIDE_VALID) -> List[int]:
    return list(range(0, L - size + 1, stride))


@torch.no_grad()
def infer(model, X: np.ndarray, device, bs: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Record-level (max over crops of sigmoid, mean over crops of pooled features)."""
    model.eval()
    starts = crop_starts(X.shape[1])
    probs = np.zeros((len(X), 5), np.float32)
    feats = None
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device).transpose(1, 2)    # (B, 12, 1000)
        cp, cf = [], []
        for s in starts:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                o, f = model(xb[:, :, s:s + INPUT].contiguous(), return_features=True)
            cp.append(torch.sigmoid(o.float()))
            cf.append(f.float())
        probs[i:i + bs] = torch.stack(cp, 0).max(0).values.cpu().numpy()
        fm = torch.stack(cf, 0).mean(0).cpu().numpy()
        if feats is None:
            feats = np.zeros((len(X), fm.shape[1]), np.float32)
        feats[i:i + bs] = fm
    return probs, feats


def _res(val_scores, val_y, test_scores, test_y, val_ids, test_ids) -> Dict[str, Any]:
    thr = tune_thresholds_max_f1(val_y, val_scores, n_grid=C.THR_GRID)
    return dict(tags=TAGS, thresholds=thr, val_rec_ids=val_ids, val_rec_scores=val_scores, val_rec_y=val_y,
                test_rec_ids=test_ids, test_rec_scores=test_scores, test_rec_y=test_y,
                val_metrics=compute_metrics(val_y, val_scores, thr), test_metrics=compute_metrics(test_y, test_scores, thr))


def _flat(res) -> Dict[str, Any]:
    out = {}
    for sp in ("val", "test"):
        m = res[f"{sp}_metrics"]
        out[f"{sp}_auc_macro"] = m["auc_macro_valid"]
        out[f"{sp}_f1_macro"] = m["f1_macro_valid"]
        for i, t in enumerate(TAGS):
            out[f"{sp}_auc_{t}"] = m["auc_per_tag"][i]
            out[f"{sp}_f1_{t}"] = m["f1_per_tag"][i]
    out["thresholds"] = {t: float(res["thresholds"][i]) for i, t in enumerate(TAGS)}
    return out


def linear_probe(Ftr, ytr, Fva, yva, Fte, seed, device) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """A2-style frozen linear head on record features: standardised inputs, AdamW, BCE, epoch by fold-9 macro F1."""
    torch.manual_seed(seed)
    t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(device)  # noqa: E731
    Xt = t(Ftr)
    mu, sd = Xt.mean(0, keepdim=True), Xt.std(0, keepdim=True).clamp_min(1e-6)
    Xt, Xv, Xs = (Xt - mu) / sd, (t(Fva) - mu) / sd, (t(Fte) - mu) / sd
    yt = t(ytr)
    head = nn.Linear(Xt.shape[1], ytr.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=C.PROBE_LR, weight_decay=C.PROBE_WD)
    crit = nn.BCEWithLogitsLoss()
    bs = 256   # record-level: ~17k training records (the beat-level probes use 4096 of ~1.2M beats)
    best, best_state, best_ep, bad, hist = -1.0, None, -1, 0, []
    for ep in range(1, C.PROBE_MAX_EPOCHS + 1):
        head.train()
        perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            loss = crit(head(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            pv = torch.sigmoid(head(Xv)).cpu().numpy()
        thr = tune_thresholds_max_f1(yva, pv, n_grid=C.THR_GRID)
        f1 = compute_metrics(yva, pv, thr)["f1_macro_valid"]
        hist.append({"epoch": ep, "val_f1_macro": f1})
        if f1 > best + 1e-6:
            best, best_ep, bad = f1, ep, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= C.PROBE_PATIENCE:
                break
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        return (torch.sigmoid(head(Xv)).cpu().numpy(), torch.sigmoid(head(Xs)).cpu().numpy(),
                {"best_epoch": best_ep, "best_val_f1": best, "history": hist, "batch": bs})


def knn_record_readouts(Ftr, ytr, Fva, yva, Fte, yte, ids_va, ids_te) -> Tuple[Dict, Dict, pd.DataFrame]:
    index = build_index(l2n(Ftr))
    qv, qt = l2n(Fva), l2n(Fte)
    v, t = search(index, qv, C.K_MAX), search(index, qt, C.K_MAX)
    v75, t75 = search(index, qv, C.K), search(index, qt, C.K)
    ref_y = ytr.astype(np.uint8)
    rows, res_by = [], {}
    for k in C.SWEEP_K:
        vk, tk = ((v75, t75) if k == C.K else (v, t))
        for tau in C.SWEEP_TAU:
            r = _res(vote(*vk, ref_y, k, "softmax", tau), yva, vote(*tk, ref_y, k, "softmax", tau), yte, ids_va, ids_te)
            fm = _flat(r)
            rows.append({"k": k, "tau": tau, **{c: fm[c] for c in fm if c != "thresholds"}})
            res_by[(k, tau)] = r
    sw = pd.DataFrame(rows)
    sw["is_default"] = (sw.k == C.K) & np.isclose(sw.tau, C.TAU)
    best = sw.sort_values(["val_f1_macro", "val_auc_macro"], ascending=False).iloc[0]
    default = res_by[(C.K, C.TAU)]
    tuned = res_by[(int(best.k), float(best.tau))]
    tuned["k"], tuned["tau"] = int(best.k), float(best.tau)
    return default, tuned, sw


def train_and_eval(seed: int, run_dir: Path, out_dir: Path, device) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    D = load_data()
    fold = D["fold"]
    tr, va, te = fold <= 8, fold == 9, fold == 10
    Xtr, ytr = D["X"][tr], D["y"][tr].astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = xresnet1d101(input_channels=12, num_classes=5, kernel_size=HP["kernel_size"],
                         lin_ftrs_head=HP["lin_ftrs_head"], ps_head=HP["ps_head"]).to(device)
    final = run_dir / "final.pt"
    hist = []
    if final.exists():
        ck = torch.load(final, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        hist = ck["history"]
    else:
        epochs = 1 if C.SMOKE else HP["epochs"]
        steps = int(math.ceil(len(Xtr) / HP["bs"]))
        opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"] / HP["div_factor"], betas=(HP["moms"][0], HP["betas"][1]),
                                weight_decay=HP["wd"])
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=HP["lr"], total_steps=steps * epochs, pct_start=HP["pct_start"], anneal_strategy="cos",
            cycle_momentum=True, base_momentum=HP["moms"][1], max_momentum=HP["moms"][0], div_factor=HP["div_factor"],
            final_div_factor=HP["final_div_factor"])
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        crit = nn.BCEWithLogitsLoss()
        g = np.random.default_rng(seed)
        Xtr_t = torch.from_numpy(Xtr).to(device).transpose(1, 2).contiguous()   # (N, 12, 1000) on GPU (~0.8 GB)
        ytr_t = torch.from_numpy(ytr).to(device)
        for ep in range(1, epochs + 1):
            model.train()
            t0 = time.time()
            perm = g.permutation(len(Xtr))
            tot, n = 0.0, 0
            for i in range(0, len(perm), HP["bs"]):
                idx = perm[i:i + HP["bs"]]
                if len(idx) < 2:
                    continue
                st = g.integers(0, Xtr.shape[1] - INPUT + 1, len(idx))          # random 2.5-s crop per record
                ii = torch.from_numpy(idx).to(device)
                ar = torch.from_numpy(st).to(device)[:, None] + torch.arange(INPUT, device=device)[None, :]
                xb = torch.gather(Xtr_t[ii], 2, ar[:, None, :].expand(-1, 12, -1))
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    loss = crit(model(xb).float(), ytr_t[ii])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += float(loss.item())
                n += 1
                if C.SMOKE and n >= C.SMOKE_MAX_STEPS:
                    break
            pv, _ = infer(model, D["X"][va], device)
            yv = D["y"][va]
            thr = tune_thresholds_max_f1(yv, pv, n_grid=C.THR_GRID)
            m = compute_metrics(yv, pv, thr)
            hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "lr": opt.param_groups[0]["lr"],
                         "val_auc_macro": m["auc_macro_valid"], "val_f1_macro": m["f1_macro_valid"],
                         "seconds": time.time() - t0})
            LOG.info("x3 s%d ep %02d/%d loss %.4f val AUROC/F1 %.4f/%.4f (%.0fs)", seed, ep, epochs, hist[-1]["train_loss"],
                     m["auc_macro_valid"], m["f1_macro_valid"], hist[-1]["seconds"])
            pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
        del Xtr_t
        torch.save({"model_state": model.state_dict(), "history": hist, "hp": HP, "seed": seed,
                    "arch": "xresnet1d101", "note": "final-epoch model (benchmark protocol)"}, final)
    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)

    # inference on all splits
    P, Fe = infer(model, D["X"], device)
    y = D["y"].astype(np.uint8)
    ids = D["ecg_id"]
    res_head = _res(P[va], y[va], P[te], y[te], ids[va], ids[te])
    save_predictions(out_dir / "predictions" / "head.npz", res_head)
    summ: Dict[str, Any] = {"run": out_dir.name, "seed": seed, "head": _flat(res_head),
                            "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
                            "feature_dim": int(Fe.shape[1]), "hp": HP}
    LOG.info("x3 s%d head: test AUROC/F1 %.4f/%.4f", seed, summ["head"]["test_auc_macro"], summ["head"]["test_f1_macro"])
    d75, dt, sw = knn_record_readouts(Fe[tr], y[tr], Fe[va], y[va], Fe[te], y[te], ids[va], ids[te])
    save_predictions(out_dir / "predictions" / "knn_pool.npz", d75)
    save_predictions(out_dir / "predictions" / "knn_pool_tuned.npz", dt, k=dt["k"], tau=dt["tau"])
    sw.to_csv(out_dir / "sweep_knn_pool.csv", index=False)
    summ["knn_pool"] = _flat(d75)
    summ["knn_pool_tuned"] = {**_flat(dt), "k": dt["k"], "tau": dt["tau"]}
    pv, pt, info = linear_probe(Fe[tr], y[tr], Fe[va], y[va], Fe[te], seed, device)
    rl = _res(pv, y[va], pt, y[te], ids[va], ids[te])
    save_predictions(out_dir / "predictions" / "linear_pool.npz", rl)
    summ["linear_pool"] = _flat(rl)
    summ["probes"] = {"linear_pool": info}
    for k in ("knn_pool", "knn_pool_tuned", "linear_pool"):
        LOG.info("x3 s%d %s: test AUROC/F1 %.4f/%.4f", seed, k, summ[k]["test_auc_macro"], summ[k]["test_f1_macro"])
    # pooled record features (fp16) for later re-analysis / the release package
    np.savez_compressed(run_dir / "record_features.npz", feat=Fe.astype(np.float16), ecg_id=ids, fold=fold)
    save_json(summ, out_dir / "metrics.json")
    return summ
