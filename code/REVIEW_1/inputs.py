"""Input representations used by the training runs.

v2stack      published 12 x 6 x 256 tensor (P/QRS/T waves + presence masks)                     [full model]
waves_only   12 x 3 x 256: the same waves without the three presence channels                  [B4]
timing_crop  12 x 2 x 700: native-spacing 500 Hz crop centred on the QRS (signal + in-window
             mask), cut from the same 1536-sample windows the beats were extracted from        [B5]
v2stack_dur  v2stack + 11 measured timing features per beat (durations/intervals at 500 Hz,
             missingness flags), re-derived from the delineation with the original rules     [B6]

All variants address the SAME beats through their global index, so splits, reference subsample,
labels and record aggregation are identical across runs.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from REVIEW_1 import config as C
from REVIEW_1.common import LOG
from utils.augmentations import AugConfig, ECGTwoViewAugment

DUR_NAMES = ["qrs_dur_s", "p_dur_s", "t_dur_s", "pr_s", "qt_s", "rr_prev_s", "rr_next_s",
             "has_p", "has_t", "has_rr_prev", "has_rr_next", "has_features"]
N_CONT = 7  # first 7 are continuous (standardised), the rest are binary flags
# presence flag governing each continuous feature (has_features for QRS duration)
FLAG_FOR = {0: 11, 1: 7, 3: 7, 2: 8, 4: 8, 5: 9, 6: 10}
DUR_PATH = C.DUR_ROOT / "derived" / "ptbxl_v2stack_durations.npy"
DUR_STATS = C.DUR_ROOT / "derived" / "ptbxl_v2stack_durations_stats.json"
# Round 3: per-beat boundaries of the current beat (window coordinates, half-open), always in the full-run work root
BOUNDS_PATH = C.REPO_ROOT / "REVIEW_1_round3_work" / "derived" / "ptbxl_beat_bounds.npz"
BOUNDS_STATS = C.REPO_ROOT / "REVIEW_1_round3_work" / "derived" / "ptbxl_beat_bounds_stats.json"
RR_COLS = (5, 6, 9, 10)  # rr_prev_s, rr_next_s, has_rr_prev, has_rr_next in DUR_NAMES


@dataclass(frozen=True)
class InputSpec:
    name: str
    in_ch_per_lead: int
    seq_len: int
    aux_dim: int = 0
    aux_cols: tuple = ()  # subset of DUR_NAMES columns used as auxiliary features (empty = all)


SPECS = {
    "v2stack": InputSpec("v2stack", 6, 256, 0),
    "waves_only": InputSpec("waves_only", 3, 256, 0),
    "timing_crop": InputSpec("timing_crop", 2, C.CROP_PRE + C.CROP_POST, 0),
    "v2stack_dur": InputSpec("v2stack_dur", 6, 256, len(DUR_NAMES)),
    # round 3
    "timing_beat": InputSpec("timing_beat", 2, C.CROP_PRE + C.CROP_POST, 0),
    "timing_beat_rr": InputSpec("timing_beat_rr", 2, C.CROP_PRE + C.CROP_POST, len(RR_COLS), RR_COLS),
    # round 4 (X1): v2stack with components removed (layout: waves [P, QRS, T], presence masks [mP, mQRS, mT])
    "v2stack_noP": InputSpec("v2stack_noP", 6, 256, 0),
    "v2stack_noT": InputSpec("v2stack_noT", 6, 256, 0),
    "v2stack_qrs_only": InputSpec("v2stack_qrs_only", 6, 256, 0),
}
# channels set to zero for every beat (applied after augmentation, so augmentation noise cannot re-enter them)
ZERO_CHANNELS = {"v2stack_noP": (0, 3), "v2stack_noT": (2, 5), "v2stack_qrs_only": (0, 2, 3, 5)}
RAW_CROP_INPUTS = ("timing_crop", "timing_beat", "timing_beat_rr")
BEAT_RESTRICTED_INPUTS = ("timing_beat", "timing_beat_rr")


def get_spec(name: str) -> InputSpec:
    return SPECS[name]


# ---------------------------------------------------------------------------------------------
# Augmentation for the raw crop (same nuisance model and magnitudes as utils.augmentations.AugConfig)
# ---------------------------------------------------------------------------------------------
class RawCropAugment:
    """x: (12, 2, L) with channel 0 = signal, channel 1 = in-window mask."""

    def __init__(self, cfg: AugConfig):
        self.cfg = cfg

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        sig = x[:, 0, :].clone()
        mask = x[:, 1, :].clone()
        L = sig.shape[-1]
        scale = (cfg.amp_max - cfg.amp_min) * torch.rand(()) + cfg.amp_min
        sig = sig * scale
        if cfg.baseline_amp > 0:
            t = torch.linspace(0, 1, L)
            freq = (cfg.baseline_freq_max - cfg.baseline_freq_min) * torch.rand(()) + cfg.baseline_freq_min
            phase = 2 * math.pi * torch.rand(())
            sig = sig + cfg.baseline_amp * torch.sin(2 * math.pi * freq * t + phase)[None, :]
        if cfg.noise_std > 0:
            sig = sig + cfg.noise_std * torch.randn_like(sig)
        sig = sig * mask
        if cfg.shift_max > 0:
            sh = int(torch.randint(-cfg.shift_max, cfg.shift_max + 1, (1,)).item())
            if sh:
                sig = torch.roll(sig, sh, dims=-1)
                mask = torch.roll(mask, sh, dims=-1)
        if cfg.p_drop_lead > 0 and torch.rand(()).item() < cfg.p_drop_lead:
            n = int(torch.randint(1, cfg.max_leads_drop + 1, (1,)).item())
            leads = torch.randperm(12)[:n]
            sig[leads] = 0.0
        return torch.stack([sig, mask], dim=1)


def make_augment(spec: InputSpec):
    if spec.name in RAW_CROP_INPUTS:
        return RawCropAugment(AugConfig())
    return ECGTwoViewAugment(AugConfig())


# ---------------------------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------------------------
class BeatDataset(Dataset):
    """mode="eval":    (x, aux)
    mode="twoview": (x1, x2, y uint8, ecg_id, aux)       -- contrastive training, global indexing by default
    mode="single":  (x, y float32, ecg_id, aux)          -- classifier training
    indices=None means the dataset is indexed by global beat index (needed with batch samplers)."""

    def __init__(self, spec: InputSpec, indices: Optional[np.ndarray] = None, mode: str = "eval",
                 augment=None, prefix: Optional[str] = None):
        self.spec = spec
        self.mode = mode
        self.augment = augment
        self.indices = None if indices is None else np.asarray(indices, dtype=np.int64)
        prefix = str(prefix or C.PTB_PREFIX)
        if spec.name != "v2stack" and prefix != str(C.PTB_PREFIX):
            raise ValueError(f"input {spec.name} is only defined for PTB-XL")
        self.prefix = prefix
        # Large arrays are memory-mapped lazily in each process. Python 3.14 starts DataLoader workers with
        # forkserver, which pickles the dataset; pickling an open np.memmap would copy the whole file into RAM.
        self._mm = {}
        self.n_total = int(np.load(f"{prefix}_ecg_id.npy", mmap_mode="r").shape[0])
        if spec.name in RAW_CROP_INPUTS:
            self.win_global = np.asarray(np.load(f"{prefix}_win_global.npy", mmap_mode="r"), dtype=np.int64)
            self.qrs_center = np.asarray(np.load(f"{prefix}_qrs_center.npy", mmap_mode="r"), dtype=np.int64)
        self.beat_on = self.beat_off = None
        if spec.name in BEAT_RESTRICTED_INPUTS:
            self.beat_on, self.beat_off = load_beat_bounds()
        self.aux = None
        if spec.aux_dim:
            self.aux = load_standardised_durations()
            if spec.aux_cols:
                self.aux = np.ascontiguousarray(self.aux[:, list(spec.aux_cols)])

    def _map(self, key: str) -> np.ndarray:
        a = self._mm.get(key)
        if a is None:
            path = {"y": f"{self.prefix}_y.npy", "ecg": f"{self.prefix}_ecg_id.npy", "X": f"{self.prefix}_X.npy",
                    "windows": f"{C.PTB_BASE_PREFIX}_windows.npy"}[key]
            a = self._mm[key] = np.load(path, mmap_mode="r")
        return a

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mm"] = {}
        return state

    @property
    def y(self):
        return self._map("y")

    @property
    def ecg(self):
        return self._map("ecg")

    @property
    def X(self):
        return self._map("X")

    @property
    def windows(self):
        return self._map("windows")

    def __len__(self):
        return self.n_total if self.indices is None else len(self.indices)

    def _x(self, g: int) -> torch.Tensor:
        name = self.spec.name
        if name in RAW_CROP_INPUTS:
            w = self.windows[self.win_global[g]]
            L_w = w.shape[-1]
            c = int(self.qrs_center[g])
            s, e = c - C.CROP_PRE, c + C.CROP_POST
            out = np.zeros((12, 2, e - s), dtype=np.float32)
            a, b = max(s, 0), min(e, L_w)
            if self.beat_on is not None:  # keep only [P onset | QRS onset, T offset | QRS offset) of this beat
                a, b = max(a, int(self.beat_on[g])), min(b, int(self.beat_off[g]))
            if b > a:
                out[:, 0, a - s:b - s] = w[:, a:b]
                out[:, 1, a - s:b - s] = 1.0
            return torch.from_numpy(out)
        x = np.array(self.X[g], dtype=np.float32, copy=True)
        if name == "waves_only":
            x = np.ascontiguousarray(x[:, :3, :])
        if name in ZERO_CHANNELS:
            x[:, list(ZERO_CHANNELS[name]), :] = 0.0
        return torch.from_numpy(x)

    def _zero(self, x: torch.Tensor) -> torch.Tensor:
        zc = ZERO_CHANNELS.get(self.spec.name)
        if zc is not None:
            x[:, list(zc), :] = 0.0
        return x

    def _aux(self, g: int) -> torch.Tensor:
        if self.aux is None:  # 1-element placeholder: zero-size tensors break shared-memory collate in workers
            return torch.zeros(1, dtype=torch.float32)
        return torch.from_numpy(np.array(self.aux[g], dtype=np.float32, copy=True))

    def __getitem__(self, i: int):
        g = int(i) if self.indices is None else int(self.indices[i])
        x = self._x(g)
        aux = self._aux(g)
        if self.mode == "eval":
            return x, aux
        eid = int(self.ecg[g])
        if self.mode == "twoview":
            y = torch.from_numpy(np.array(self.y[g], dtype=np.uint8, copy=True))
            x1 = self._zero(self.augment(x)) if self.augment is not None else x.clone()
            x2 = self._zero(self.augment(x)) if self.augment is not None else x.clone()
            return x1, x2, y, eid, aux
        if self.mode == "single":
            y = torch.from_numpy(np.array(self.y[g], dtype=np.float32, copy=True))
            if self.augment is not None:
                x = self._zero(self.augment(x))
            return x, y, eid, aux
        raise ValueError(self.mode)


# ---------------------------------------------------------------------------------------------
# Measured timing features for B6 (re-derived with the exact rules of refine_into_samplewise_dataset.py)
# ---------------------------------------------------------------------------------------------
def _refine_params(prefix: str) -> Dict:
    p = Path(f"{prefix}_refine_params.npy")
    defaults = dict(p_id=3, qrs_id=1, t_id=2, max_pre=250, max_post=600, p_min=10, p_max=200,
                    qrs_min=20, qrs_max=120, t_min=20, t_max=400, require_p=False, require_t=False)
    if p.exists():
        defaults.update(np.load(p, allow_pickle=True)[0])
    return defaults


def build_durations(force: bool = False) -> Path:
    """Writes (N, 11) float32 features aligned with the v2stack beat order, plus a json report that also
    records how many windows reproduced the stored beat count / QRS onsets exactly."""
    from refine_into_samplewise_dataset import (duration_ok, iter_qrs_in_window, pick_post_segment_strict,
                                                pick_pre_segment_strict)

    if DUR_PATH.exists() and DUR_STATS.exists() and not force:
        return DUR_PATH
    DUR_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock = DUR_PATH.with_suffix(".lock")

    def _stale() -> bool:
        try:
            pid = int(lock.read_text().strip() or "0")
            if time.time() - lock.stat().st_mtime > 3600:
                return True
            os.kill(pid, 0)  # raises if the builder process is gone (same host)
            return False
        except (ProcessLookupError, ValueError, FileNotFoundError):
            return True
        except PermissionError:
            return False

    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            if DUR_PATH.exists() and DUR_STATS.exists():
                return DUR_PATH
            if _stale():
                LOG.warning("removing stale lock %s", lock)
                lock.unlink(missing_ok=True)
                continue
            time.sleep(30)
    try:
        if DUR_PATH.exists() and DUR_STATS.exists() and not force:
            return DUR_PATH
        prefix = str(C.PTB_PREFIX)
        rp = _refine_params(prefix)
        LOG.info("B6: deriving beat timing features with refine params %s", rp)
        segs_all = np.load(f"{C.PTB_BASE_PREFIX}_pred_segments.npy", allow_pickle=True)
        win_global = np.asarray(np.load(f"{prefix}_win_global.npy", mmap_mode="r"), dtype=np.int64)
        beat_in_win = np.asarray(np.load(f"{prefix}_beat_in_win.npy", mmap_mode="r"), dtype=np.int64)
        qrs_start = np.asarray(np.load(f"{prefix}_qrs_start.npy", mmap_mode="r"), dtype=np.int64)
        N = len(win_global)
        feats = np.zeros((N, len(DUR_NAMES)), dtype=np.float32)
        fs = float(C.FS)

        starts = np.r_[0, np.flatnonzero(np.diff(win_global)) + 1]
        ends = np.r_[starts[1:], N]
        n_win_ok, n_win_bad, n_beat_bad = 0, 0, 0
        for s0, e0 in zip(starts, ends):
            wi = int(win_global[s0])
            segs = segs_all[wi]
            beats = []
            valid_qrs = []
            for qs, qe in iter_qrs_in_window(segs, rp["qrs_id"]):
                if not duration_ok(qs, qe, rp["qrs_min"], rp["qrs_max"]):
                    continue
                valid_qrs.append((qs, qe))
                p_seg = pick_pre_segment_strict(segs, anchor_start=qs, target_id=rp["p_id"],
                                                max_pre=rp["max_pre"], stop_ids=(rp["qrs_id"],))
                t_seg = pick_post_segment_strict(segs, anchor_end=qe, target_id=rp["t_id"],
                                                 max_post=rp["max_post"], stop_ids=(rp["qrs_id"],))
                if p_seg is not None and not duration_ok(p_seg[0], p_seg[1], rp["p_min"], rp["p_max"]):
                    p_seg = None
                if t_seg is not None and not duration_ok(t_seg[0], t_seg[1], rp["t_min"], rp["t_max"]):
                    t_seg = None
                if rp.get("require_p") and p_seg is None:
                    continue
                if rp.get("require_t") and t_seg is None:
                    continue
                if p_seg is not None and (p_seg[1] - p_seg[0]) < 2:
                    p_seg = None
                if t_seg is not None and (t_seg[1] - t_seg[0]) < 2:
                    t_seg = None
                beats.append((qs, qe, p_seg, t_seg))
            onsets = sorted(q[0] for q in valid_qrs)
            if len(beats) != (e0 - s0):
                n_win_bad += 1
                n_beat_bad += (e0 - s0)
                feats[s0:e0] = 0.0
                continue
            n_win_ok += 1
            for k in range(s0, e0):
                qs, qe, p_seg, t_seg = beats[int(beat_in_win[k])]
                if qs != int(qrs_start[k]):
                    n_beat_bad += 1
                    continue
                f = np.zeros(len(DUR_NAMES), dtype=np.float32)
                f[0] = (qe - qs) / fs
                f[11] = 1.0
                if p_seg is not None:
                    f[1] = (p_seg[1] - p_seg[0]) / fs
                    f[3] = (qs - p_seg[0]) / fs
                    f[7] = 1.0
                if t_seg is not None:
                    f[2] = (t_seg[1] - t_seg[0]) / fs
                    f[4] = (t_seg[1] - qs) / fs
                    f[8] = 1.0
                i_on = onsets.index(qs) if qs in onsets else -1
                if i_on > 0:
                    f[5] = (qs - onsets[i_on - 1]) / fs
                    f[9] = 1.0
                if 0 <= i_on < len(onsets) - 1:
                    f[6] = (onsets[i_on + 1] - qs) / fs
                    f[10] = 1.0
                feats[k] = f
        np.save(DUR_PATH, feats)

        # standardisation statistics from training beats only, over present values
        from REVIEW_1.common import ptb
        d = ptb()
        tr = feats[d.train_idx]
        mu, sd = [], []
        for j in range(N_CONT):
            col = tr[:, j]
            present = tr[:, FLAG_FOR[j]] > 0
            v = col[present]
            mu.append(float(v.mean()) if len(v) else 0.0)
            sd.append(float(v.std()) if len(v) and v.std() > 0 else 1.0)
        stats = dict(names=DUR_NAMES, mean=mu, std=sd, n_beats=N, windows_reproduced=n_win_ok,
                     windows_not_reproduced=n_win_bad, beats_without_features=n_beat_bad,
                     refine_params={k: (v if not isinstance(v, np.generic) else v.item()) for k, v in rp.items()},
                     presence_train={n: float(tr[:, i].mean()) for i, n in enumerate(DUR_NAMES) if i >= N_CONT})
        DUR_STATS.write_text(json.dumps(stats, indent=2))
        LOG.info("B6 features: %d windows reproduced, %d not reproduced, %d beats without features",
                 n_win_ok, n_win_bad, n_beat_bad)
    finally:
        lock.unlink(missing_ok=True)
    return DUR_PATH


def load_standardised_durations() -> np.ndarray:
    if not (DUR_PATH.exists() and DUR_STATS.exists()):
        build_durations()
    feats = np.load(DUR_PATH).astype(np.float32)
    st = json.loads(DUR_STATS.read_text())
    mu = np.asarray(st["mean"], np.float32)
    sd = np.asarray(st["std"], np.float32)
    out = feats.copy()
    for j in range(N_CONT):
        z = (feats[:, j] - mu[j]) / sd[j]
        out[:, j] = np.where(feats[:, FLAG_FOR[j]] > 0, z, 0.0)
    return out


# ---------------------------------------------------------------------------------------------
# Round 3 (B7/B8): boundaries of the current beat, re-derived with the rules used for B6 and the v2stack beats
# ---------------------------------------------------------------------------------------------
def build_beat_bounds(force: bool = False) -> Path:
    """Writes per-beat [on, off) in window coordinates: on = P onset (QRS onset if no valid P),
    off = T offset (QRS offset if no valid T); segment ends are exclusive, as in the refinement slicing
    window[:, s:e]. Every beat is checked against the stored qrs_start / qrs_end / present_bits; any mismatch
    raises instead of silently producing a different input."""
    from refine_into_samplewise_dataset import (duration_ok, iter_qrs_in_window, pick_post_segment_strict,
                                                pick_pre_segment_strict)

    if BOUNDS_PATH.exists() and BOUNDS_STATS.exists() and not force:
        return BOUNDS_PATH
    BOUNDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    prefix = str(C.PTB_PREFIX)
    rp = _refine_params(prefix)
    LOG.info("B7: deriving beat boundaries with refine params %s", rp)
    segs_all = np.load(f"{C.PTB_BASE_PREFIX}_pred_segments.npy", allow_pickle=True)
    win_global = np.asarray(np.load(f"{prefix}_win_global.npy", mmap_mode="r"), dtype=np.int64)
    beat_in_win = np.asarray(np.load(f"{prefix}_beat_in_win.npy", mmap_mode="r"), dtype=np.int64)
    qrs_start = np.asarray(np.load(f"{prefix}_qrs_start.npy", mmap_mode="r"), dtype=np.int64)
    qrs_end = np.asarray(np.load(f"{prefix}_qrs_end.npy", mmap_mode="r"), dtype=np.int64)
    present = np.asarray(np.load(f"{prefix}_present_bits.npy", mmap_mode="r"), dtype=np.uint8)
    N = len(win_global)
    on = np.full(N, -1, np.int32)
    off = np.full(N, -1, np.int32)
    has_p = np.zeros(N, np.uint8)
    has_t = np.zeros(N, np.uint8)
    starts = np.r_[0, np.flatnonzero(np.diff(win_global)) + 1]
    ends = np.r_[starts[1:], N]
    bad = {"windows_count_mismatch": 0, "qrs_start_mismatch": 0, "qrs_end_mismatch": 0, "p_presence_mismatch": 0,
           "t_presence_mismatch": 0}
    for s0, e0 in zip(starts, ends):
        segs = segs_all[int(win_global[s0])]
        beats = []
        for qs, qe in iter_qrs_in_window(segs, rp["qrs_id"]):
            if not duration_ok(qs, qe, rp["qrs_min"], rp["qrs_max"]):
                continue
            p_seg = pick_pre_segment_strict(segs, anchor_start=qs, target_id=rp["p_id"], max_pre=rp["max_pre"],
                                            stop_ids=(rp["qrs_id"],))
            t_seg = pick_post_segment_strict(segs, anchor_end=qe, target_id=rp["t_id"], max_post=rp["max_post"],
                                             stop_ids=(rp["qrs_id"],))
            if p_seg is not None and not duration_ok(p_seg[0], p_seg[1], rp["p_min"], rp["p_max"]):
                p_seg = None
            if t_seg is not None and not duration_ok(t_seg[0], t_seg[1], rp["t_min"], rp["t_max"]):
                t_seg = None
            if rp.get("require_p") and p_seg is None:
                continue
            if rp.get("require_t") and t_seg is None:
                continue
            if p_seg is not None and (p_seg[1] - p_seg[0]) < 2:   # not used as a P wave in v2stack
                p_seg = None
            if t_seg is not None and (t_seg[1] - t_seg[0]) < 2:
                t_seg = None
            beats.append((qs, qe, p_seg, t_seg))
        if len(beats) != (e0 - s0):
            bad["windows_count_mismatch"] += 1
            continue
        for k in range(s0, e0):
            qs, qe, p_seg, t_seg = beats[int(beat_in_win[k])]
            bad["qrs_start_mismatch"] += int(qs != int(qrs_start[k]))
            bad["qrs_end_mismatch"] += int(qe != int(qrs_end[k]))
            bad["p_presence_mismatch"] += int((p_seg is not None) != bool(present[k] & 1))
            bad["t_presence_mismatch"] += int((t_seg is not None) != bool(present[k] & 4))
            on[k] = int(p_seg[0]) if p_seg is not None else int(qs)
            off[k] = int(t_seg[1]) if t_seg is not None else int(qe)
            has_p[k], has_t[k] = int(p_seg is not None), int(t_seg is not None)
    n_missing = int((on < 0).sum())
    if any(bad.values()) or n_missing:
        raise RuntimeError(f"beat boundaries do not reproduce the stored beats: {bad}, beats without bounds {n_missing}")
    centre = np.asarray(np.load(f"{prefix}_qrs_center.npy", mmap_mode="r"), dtype=np.int64)
    lo = np.maximum(on, centre - C.CROP_PRE)
    hi = np.minimum(off, centre + C.CROP_POST)
    tmp = BOUNDS_PATH.with_name(BOUNDS_PATH.stem + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, on=on, off=off, has_p=has_p, has_t=has_t)
    os.replace(tmp, BOUNDS_PATH)
    stats = {"n_beats": int(N), "n_windows": int(len(starts)), **bad, "beats_without_bounds": n_missing,
             "has_p_fraction": float(has_p.mean()), "has_t_fraction": float(has_t.mean()),
             "beat_len_samples": {q: float(v) for q, v in zip(["p5", "median", "p95", "max"],
                                                                 np.percentile(off - on, [5, 50, 95, 100]))},
             "beats_clipped_by_crop_start": int((on < centre - C.CROP_PRE).sum()),
             "beats_clipped_by_crop_end": int((off > centre + C.CROP_POST).sum()),
             "kept_samples_in_crop_median": float(np.median(np.maximum(hi - lo, 0))),
             "rule": "on = P onset if valid P else QRS onset; off = T offset if valid T else QRS offset; half-open; "
                     "no margin; signal and mask zero outside [on, off) within the B5 crop",
             "refine_params": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in rp.items()}}
    BOUNDS_STATS.write_text(json.dumps(stats, indent=2))
    LOG.info("B7 bounds: %s", stats)
    return BOUNDS_PATH


def load_beat_bounds():
    if not (BOUNDS_PATH.exists() and BOUNDS_STATS.exists()):
        build_beat_bounds()
    z = np.load(BOUNDS_PATH)
    return z["on"].astype(np.int64), z["off"].astype(np.int64)
