"""Training loops for the new runs (resumable at epoch boundaries).

Contrastive runs reproduce train_embedder_supcon.py (same sampler, loss, AMP, clipping, warmup-cosine
schedule, per-epoch retrieval evaluation on fold 9 for checkpoint selection) with three differences that
are needed for the review experiments:
  * the loss / input / record-consistency term can be switched per variant,
  * the retrieval reference subsample is fixed (INDEX_SEED) for every run instead of following the run seed,
  * only fold 9 is evaluated during training (fold 10 is touched once, after selection).
Classifier runs reproduce train_v3_classifier_baseline.py with its published arguments.
"""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from REVIEW_1 import config as C
from REVIEW_1.common import LOG, get_device, model_forward, ptb, save_json, set_seed, val_only_metrics
from REVIEW_1.evaluate import embed_split, val_retrieval_metrics
from REVIEW_1.inputs import BeatDataset, get_spec, make_augment
from REVIEW_1.losses import RecordSupConLoss, build_loss
from REVIEW_1.models import build_classifier, build_encoder, published_classifier_args, published_supervised_config, \
    save_run_checkpoint
from train_embedder_supcon import TagBalancedBatchSampler as ContrastiveSampler
from train_embedder_supcon import build_warmup_cosine_scheduler
from train_v3_classifier_baseline import TagBalancedBatchSampler as ClassifierSampler


def contrastive_run_config(variant: str) -> Dict:
    base, model_kwargs = published_supervised_config()
    v = {**C.VARIANTS, **C.R3_VARIANTS, **C.R4_VARIANTS}[variant]
    cfg = dict(base)
    cfg["loss_mode"] = v["loss_mode"]
    cfg["input"] = v["input"]
    cfg["variant"] = variant
    if v.get("record_toggle"):
        if float(base["lambda_rec"]) > 0:
            cfg["lambda_rec"] = 0.0          # same-record pairs stay in the sampler, the term is removed
            cfg["record_toggle_direction"] = "off"
        else:
            cfg["lambda_rec"] = C.REC_ON_LAMBDA
            cfg["record_pair_frac"] = C.REC_ON_PAIR_FRAC
            cfg["record_toggle_direction"] = "on"
    if v.get("arch"):
        cfg["arch"] = v["arch"]
        model_kwargs = {**model_kwargs, "arch": v["arch"]}
    return {"train": cfg, "model_kwargs": model_kwargs}


def classifier_run_config() -> Dict:
    return {"train": published_classifier_args()}


def _load_resume(path: Path, device):
    if not path.exists():
        return None
    try:
        return torch.load(str(path), map_location=device, weights_only=False)
    except Exception as e:  # noqa: BLE001
        LOG.warning("could not read %s (%s); starting from scratch", path, e)
        return None


def _save_resume(path: Path, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, str(tmp))
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------
def train_contrastive(run_dir: Path, variant: str, seed: int) -> Path:
    best_path = run_dir / "best.pt"
    done = run_dir / "train_done.json"
    if done.exists() and best_path.exists():
        return best_path
    run_dir.mkdir(parents=True, exist_ok=True)
    rc = contrastive_run_config(variant)
    cfg, mk = rc["train"], rc["model_kwargs"]
    cfg["seed"] = seed
    save_json(rc, run_dir / "run_config.json")
    spec = get_spec(cfg["input"])
    device = get_device()
    amp = device.type == "cuda"
    set_seed(seed)
    d = ptb()

    ds = BeatDataset(spec, None, mode="twoview", augment=make_augment(spec))
    sampler = ContrastiveSampler(
        y_multihot=d.y, indices_pool=d.train_idx, tags=d.tags, ecg_id_full=d.ecg_id,
        batch_size=int(cfg["batch_size"]), tags_per_batch=int(cfg["tags_per_batch"]),
        samples_per_tag=int(cfg["samples_per_tag"]), exclude_tag=(cfg.get("exclude_tag") or None),
        always_include_tag=(cfg.get("always_include_tag") or None), norm_tag="NORM",
        norm_cap_frac=float(cfg["norm_cap_frac"]), record_pair_frac=float(cfg["record_pair_frac"]), seed=seed)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=C.NUM_WORKERS, pin_memory=(device.type == "cuda"),
                        persistent_workers=C.NUM_WORKERS > 0)

    model = build_encoder(spec, {**mk, "emb_dim": int(cfg["emb_dim"])}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["wd"]))
    steps = len(loader)
    epochs = 1 if C.SMOKE else int(cfg["epochs"])
    sched = build_warmup_cosine_scheduler(opt, total_steps=steps * epochs, warmup_steps=steps * int(cfg["warmup_epochs"]),
                                          min_lr_ratio=float(cfg["min_lr_ratio"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = build_loss(cfg["loss_mode"], float(cfg["temperature"]), float(cfg["pos_p"]), float(cfg["min_jacc"]))
    rec_fn = RecordSupConLoss(temperature=float(cfg["temperature"]))
    lam = float(cfg["lambda_rec"])

    meta = {"kind": "contrastive", "variant": variant, "input": spec.name, "seed": seed,
            "model_kwargs": {**mk, "emb_dim": int(cfg["emb_dim"]), "in_ch_per_lead": spec.in_ch_per_lead,
                             "seq_len": spec.seq_len}, "train_config": cfg}
    start_ep, best, best_ep, hist = 1, -1e9, -1, []
    resume = _load_resume(run_dir / "last.pt", device)
    if resume is not None:
        model.load_state_dict(resume["model_state"])
        opt.load_state_dict(resume["optim_state"])
        sched.load_state_dict(resume["sched_state"])
        scaler.load_state_dict(resume["scaler_state"])
        start_ep, best, best_ep, hist = resume["epoch"] + 1, resume["best"], resume["best_epoch"], resume["history"]
        LOG.info("resuming %s at epoch %d (best %.4f @ %d)", run_dir.name, start_ep, best, best_ep)

    for ep in range(start_ep, epochs + 1):
        sampler.rng = random.Random(seed * 100_003 + ep)   # deterministic batches per epoch (resume-safe)
        torch.manual_seed(seed * 100_003 + ep)
        model.train()
        t0 = time.time()
        tot_j = tot_r = 0.0
        n = 0
        for x1, x2, y, eid, aux in loader:
            x1, x2, y = x1.to(device, non_blocking=True), x2.to(device, non_blocking=True), y.to(device, non_blocking=True)
            eid = torch.as_tensor(eid, device=device, dtype=torch.long)
            aux = aux.to(device, non_blocking=True) if spec.aux_dim else None
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                z1, _ = model_forward(model, x1, aux)
                z2, _ = model_forward(model, x2, aux)
                z = torch.cat([z1, z2], 0)
                jl = loss_fn(z, torch.cat([y, y], 0))
                rl = rec_fn(z, torch.cat([eid, eid], 0)) if lam > 0 else torch.zeros((), device=device)
                loss = jl + lam * rl
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_j += float(jl.item())
            tot_r += float(rl.item())
            n += 1
            if C.SMOKE and n >= C.SMOKE_MAX_STEPS:
                break
        dt = time.time() - t0
        model.eval()
        vm = val_retrieval_metrics(model, spec, device)
        row = {"epoch": ep, "train_jloss": tot_j / max(1, n), "train_rloss": tot_r / max(1, n), "seconds": dt,
               "lr": opt.param_groups[0]["lr"], **vm}
        hist.append(row)
        LOG.info("%s ep %02d/%d  jloss %.4f rloss %.4f  val AUROC/F1 %.4f/%.4f  (%.0fs)", run_dir.name, ep, epochs,
                 row["train_jloss"], row["train_rloss"], vm["val_auc_macro"], vm["val_f1_macro"], dt)
        if vm["val_f1_macro"] > best:
            best, best_ep = vm["val_f1_macro"], ep
            save_run_checkpoint(best_path, model, {**meta, "epoch": ep, "best_val_f1": best})
        pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
        _save_resume(run_dir / "last.pt", model_state=model.state_dict(), optim_state=opt.state_dict(),
                     sched_state=sched.state_dict(), scaler_state=scaler.state_dict(), epoch=ep, best=best,
                     best_epoch=best_ep, history=hist)
    save_json({"best_epoch": best_ep, "best_val_f1": best, "epochs": epochs}, done)
    (run_dir / "last.pt").unlink(missing_ok=True)
    return best_path


# ---------------------------------------------------------------------------------------------
def train_classifier(run_dir: Path, seed: int, input_name: str = "v2stack", epochs: Optional[int] = None) -> Path:
    """input_name / epochs: round 3 input-matched classifier. With the defaults the run is the published matched
    classifier (run_config.json and every training step unchanged)."""
    best_path = run_dir / "best.pt"
    done = run_dir / "train_done.json"
    if done.exists() and best_path.exists():
        return best_path
    run_dir.mkdir(parents=True, exist_ok=True)
    a = dict(classifier_run_config()["train"])
    a["seed"] = seed
    if input_name != "v2stack":
        sp = get_spec(input_name)
        a.update(input=sp.name, in_ch_per_lead=sp.in_ch_per_lead, seq_len=sp.seq_len)
    if epochs is not None and int(epochs) != int(a["epochs"]):
        a["epochs_published"] = int(a["epochs"])
        a["epochs"] = int(epochs)
    save_json({"train": a}, run_dir / "run_config.json")
    spec = get_spec(a.get("input", "v2stack"))
    device = get_device()
    amp = device.type == "cuda" and not a.get("no_amp", False)
    set_seed(seed)
    d = ptb()

    aug = make_augment(spec) if a.get("use_aug") else None
    if a.get("use_balanced_sampler"):
        ds = BeatDataset(spec, None, mode="single", augment=aug)
        sampler = ClassifierSampler(y_multihot=d.y, indices_pool=d.train_idx, tags=d.tags,
                                    batch_size=int(a["batch_size"]), tags_per_batch=int(a["tags_per_batch"]),
                                    samples_per_tag=int(a["samples_per_tag"]),
                                    exclude_tag=(a.get("exclude_tag") or None),
                                    always_include_tag=(a.get("always_include_tag") or None), norm_tag="NORM",
                                    norm_cap_frac=float(a.get("norm_cap_frac", 0.35)), seed=seed)
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=C.NUM_WORKERS, pin_memory=True,
                            persistent_workers=C.NUM_WORKERS > 0)
    else:
        sampler = None
        ds = BeatDataset(spec, d.train_idx, mode="single", augment=aug)
        gen = torch.Generator()
        gen.manual_seed(seed)
        loader = DataLoader(ds, batch_size=int(a["batch_size"]), shuffle=True, num_workers=C.NUM_WORKERS,
                            pin_memory=True, persistent_workers=C.NUM_WORKERS > 0, generator=gen)

    model = build_classifier(a).to(device)
    if a.get("use_pos_weight"):
        yt = d.y[d.train_idx].astype(np.float64)
        pw = (len(yt) - yt.sum(0)) / np.clip(yt.sum(0), 1, None)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32, device=device))
    else:
        crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=float(a["lr"]), weight_decay=float(a["wd"]))
    steps = len(loader)
    epochs = 1 if C.SMOKE else int(a["epochs"])
    sched = build_warmup_cosine_scheduler(opt, total_steps=steps * epochs, warmup_steps=steps * int(a.get("warmup_epochs", 2)),
                                          min_lr_ratio=float(a.get("min_lr_ratio", 0.05)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ls = float(a.get("label_smoothing", 0.0))
    meta = {"kind": "classifier", "input": spec.name, "seed": seed, "classifier_args": a}

    start_ep, best, best_ep, hist = 1, -1e9, -1, []
    micro = None  # set only after a CUDA out-of-memory error (exact gradient accumulation over the same batch)
    resume = _load_resume(run_dir / "last.pt", device)
    if resume is not None:
        model.load_state_dict(resume["model_state"])
        opt.load_state_dict(resume["optim_state"])
        sched.load_state_dict(resume["sched_state"])
        scaler.load_state_dict(resume["scaler_state"])
        start_ep, best, best_ep, hist = resume["epoch"] + 1, resume["best"], resume["best_epoch"], resume["history"]
        micro = resume.get("micro_batch")
        LOG.info("resuming %s at epoch %d", run_dir.name, start_ep)

    def accumulate(x, y, mb):
        """Backward over micro-batches of size mb; each loss is weighted by its share of the batch, so the
        gradient equals the full-batch BCE (mean) gradient."""
        tot_l = 0.0
        for i in range(0, len(x), mb):
            xs, ys = x[i:i + mb], y[i:i + mb]
            with torch.autocast(device_type=device.type, enabled=amp):
                logits, _ = model(xs)
                loss = crit(logits, ys) * (len(xs) / len(x))
            scaler.scale(loss).backward()
            tot_l += float(loss.item())
        return tot_l

    for ep in range(start_ep, epochs + 1):
        if sampler is not None:
            sampler.rng = random.Random(seed * 100_003 + ep)
        torch.manual_seed(seed * 100_003 + ep)
        model.train()
        t0 = time.time()
        tot, n = 0.0, 0
        for x, y, _eid, _aux in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if ls > 0:
                y = y * (1.0 - ls) + 0.5 * ls
            opt.zero_grad(set_to_none=True)
            while True:
                try:
                    if micro is None:
                        with torch.autocast(device_type=device.type, enabled=amp):
                            logits, _ = model(x)
                            loss = crit(logits, y)
                        scaler.scale(loss).backward()
                        loss_v = float(loss.item())
                    else:
                        loss_v = accumulate(x, y, micro)
                    break
                except torch.OutOfMemoryError:
                    if device.type != "cuda" or (micro is not None and micro <= 32):
                        raise
                    opt.zero_grad(set_to_none=True)
                    loss = logits = None
                    torch.cuda.empty_cache()
                    micro = (micro or len(x)) // 2
                    LOG.warning("%s: CUDA out of memory at batch %d; exact gradient accumulation with micro-batches "
                                "of %d (effective batch unchanged)", run_dir.name, len(x), micro)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss_v
            n += 1
            if C.SMOKE and n >= C.SMOKE_MAX_STEPS:
                break
        dt = time.time() - t0
        model.eval()
        probs = embed_split(model, spec, d.val_idx, device, classifier=True)["probs"]
        vm = val_only_metrics(probs, d)
        row = {"epoch": ep, "train_loss": tot / max(1, n), "seconds": dt, "lr": opt.param_groups[0]["lr"], **vm}
        if micro is not None:
            row["micro_batch"] = micro
        hist.append(row)
        LOG.info("%s ep %02d/%d  loss %.4f  val AUROC/F1 %.4f/%.4f  (%.0fs)", run_dir.name, ep, epochs,
                 row["train_loss"], vm["val_auc_macro"], vm["val_f1_macro"], dt)
        if vm["val_f1_macro"] > best:
            best, best_ep = vm["val_f1_macro"], ep
            save_run_checkpoint(best_path, model, {**meta, "epoch": ep, "best_val_f1": best})
        pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
        _save_resume(run_dir / "last.pt", model_state=model.state_dict(), optim_state=opt.state_dict(),
                     sched_state=sched.state_dict(), scaler_state=scaler.state_dict(), epoch=ep, best=best,
                     best_epoch=best_ep, history=hist, micro_batch=micro)
    save_json({"best_epoch": best_ep, "best_val_f1": best, "epochs": epochs}, done)
    (run_dir / "last.pt").unlink(missing_ok=True)
    return best_path
