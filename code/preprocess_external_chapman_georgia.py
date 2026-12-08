#!/usr/bin/env python3
"""
Download (if needed) and preprocess Chapman + Georgia into the same beat-level
format as your PTB-XL pipeline:
  - base windows:   (Nwin, 12, 1536)
  - refined beats:  (Nbeats, 12, 6, 256)
  - labels:         PTB-XL diagnostic superclasses in fixed order

It performs:
  1) download-if-missing
  2) record discovery
  3) record-level label parsing + conservative mapping to PTB-XL superclasses
  4) window extraction
  5) PTB-trained delineation model inference
  6) beat extraction / P-QRS-T stacking
  7) saving memmaps and metadata

Default superclass order:
    ["CD", "HYP", "MI", "NORM", "STTC"]

You can change it by pointing --ptb-tags-path to the tags saved from your PTB dataset.

Example:
python preprocess_external_chapman_georgia.py \
    --raw-root "$ECG_DATA_ROOT" \
    --out-dir datasets_external \
    --saved-model-path ../checkpoints/delineator/unet_segmentation_model_acc-89.39.pt \
    --ptb-tags-path datasets/ptbxl_ecg_windows_1536_500hz_12lead_tags.npy \
    --datasets chapman,georgia
"""

import os
import re
import csv
import sys
import ast
import json
import math
import shutil
import random
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import scipy.io
from scipy.signal import resample_poly

import torch
from torch.utils.data import TensorDataset, DataLoader

from numpy.lib.format import open_memmap

# ---- Your project imports ----
from segmentation.models import UNet_3Plus
from segmentation.postprocessing import defragment_prediction


# ----------------------------
# Configuration defaults
# ----------------------------
WINDOW_SIZE = 1536
STRIDE = 1536
BATCH_SIZE = 256
TARGET_FS = 500
OUT_LEN = 256

# ----------------------------
# Revised superclass mapping
# ----------------------------
# Goal:
#   Map external dataset diagnosis codes/names into PTB-XL diagnostic superclasses:
#     ["CD", "HYP", "MI", "NORM", "STTC"]
#
# Notes:
# - PTB-XL diagnostic labels are aggregated into superclasses/subclasses rather than
#   being a pure rhythm task, so "sinus rhythm" alone should not automatically mean
#   PTB-XL-equivalent NORM unless no other relevant abnormalities are present.
# - Georgia uses SNOMED-CT diagnosis codes in #Dx header fields.
# - Chapman exposes condition labels that can be related to SNOMED-CT codes, but also
#   has dataset-native condition names. We support both:
#     1) direct SNOMED code mapping
#     2) name-based fallback mapping for Chapman condition strings

DEFAULT_TAGS = ["CD", "HYP", "MI", "NORM", "STTC"]
 
# ---------------------------------------------------------------------------
# SNOMED → PTB-XL diagnostic superclass
# ---------------------------------------------------------------------------
# Only diagnostic SNOMED codes belong here.
# Form-only and rhythm-only SNOMED codes must NOT be mapped to any superclass.
SNOMED_TO_SUPER = {
 
    # =========================================================
    # CD: Conduction Disturbances
    # =========================================================
    # AV blocks  (PTB-XL: 1AVB, 2AVB, 3AVB → CD/_AVB)
    "270492004": {"CD"},   # first-degree AV block
    "195042002": {"CD"},   # second-degree AV block (generic)
    "54016002":  {"CD"},   # Mobitz type I (Wenckebach)
    "28189009":  {"CD"},   # Mobitz type II
    "27885002":  {"CD"},   # complete (third-degree) AV block
    "233917008": {"CD"},   # AV block (unspecified degree — parent code used in Georgia)
 
    # Bundle branch & fascicular blocks  (PTB-XL: CLBBB, ILBBB, CRBBB, IRBBB, LAFB, LPFB, IVCD)
    "164909002": {"CD"},   # left bundle branch block (generic parent → CLBBB/ILBBB)
    "733534002": {"CD"},   # complete LBBB
    "445118002": {"CD"},   # left anterior fascicular block  (LAFB)
    "164947007": {"CD"},   # prolonged PR interval (defining criterion of 1AVB; Chapman PRIE)
    "59118001":  {"CD"},   # right bundle branch block (generic parent → CRBBB/IRBBB)
    "713427006": {"CD"},   # complete RBBB
    "713426002": {"CD"},   # incomplete RBBB
    "251120003": {"CD"},   # incomplete LBBB (PTB-XL ILBBB -> CD)
    "6374002":   {"CD"},   # bundle branch block, unspecified
    "164942007": {"CD"},   # incomplete LBBB
    "698252002": {"CD"},   # non-specific intraventricular conduction disorder (IVCD)
 
    # WPW  (PTB-XL: WPW → CD)
    "74390002":  {"CD"},   # Wolff-Parkinson-White syndrome
    # Note: "195060002" (ventricular pre-excitation) is a parent of WPW; map it too for robustness.
    "195060002": {"CD"},
 
    # =========================================================
    # HYP: Hypertrophy / Chamber Enlargement
    # =========================================================
    # Ventricular hypertrophy  (PTB-XL: LVH, RVH, SEHYP)
    "164873001": {"HYP"},  # left ventricular hypertrophy (LVH)
    # 55827005 (left ventricular high voltage) is deliberately unmapped: PTB-XL keeps voltage
    # criteria (VCLVH, HVOLT) as form statements outside HYP.
    "89792004":  {"HYP"},  # right ventricular hypertrophy (RVH)
    "253339007": {"HYP"},  # right atrial abnormality (CinC 2021 name)
 
    # Atrial enlargement / overload  (PTB-XL: LAO/LAE, RAO/RAE)
    "67741000119109": {"HYP"},  # left atrial enlargement (LAE)
    "446813000":      {"HYP"},  # left atrial overload (LAO)   ← was missing
    "446358003":      {"HYP"},  # right atrial enlargement (RAE)
    "67751000119109": {"HYP"},  # right atrial overload (RAO)  ← was missing
    "195126007":      {"HYP"},  # biatrial enlargement
 
    # =========================================================
    # MI: Myocardial Infarction  (PTB-XL: IMI, AMI, LMI, PMI, ILMI, IPLMI, IPMI,
    #                                      ASMI, ALMI, INJAS, INJAL, INJIN, INJLA, INJIL)
    # =========================================================
    # Generic / parent codes
    "164865005": {"MI"},   # myocardial infarction (generic)
    "57054005":  {"MI"},   # acute myocardial infarction
    "54329005":  {"MI"},   # anterior myocardial infarction
 
    # Localisation-specific MI codes used by Georgia
    "164867002": {"MI"},   # old myocardial infarction
    "164861001": {"MI"},   # myocardial ischemia (CinC 2021 name; absent from Chapman)
    "164862008": {"MI"},   # posterior MI       (PMI)
    "164863003": {"MI"},   # lateral MI         (LMI)
    "164866006": {"MI"},   # septal MI
 
    # Subendocardial injury codes  (PTB-XL maps INJAS/INJAL/INJIN/INJLA/INJIL → MI)
    # SNOMED code for subendocardial injury:
    "425623009": {"MI"},   # lateral ischaemia (CinC 2021 name; absent from Chapman)
    "52674009":  {"MI"},   # ischemia of heart (when used as injury-type label)
 
    # =========================================================
    # STTC: ST/T Changes
    # =========================================================
    # Specific ST/T findings  (PTB-XL: NDT, NST_, DIG, LNGQT, ISC_, ISCAL, ISCIN,
    #                                   ISCIL, ISCAS, ISCLA, ISCAN, ANEUR, EL)
    "428750005": {"STTC"}, # non-specific ST-T change  (NST_)
    "164934002": {"STTC"}, # T-wave abnormal            (NDT/TAB family diagnostic rows)
    "59931005":  {"STTC"}, # T-wave inversion
    "429622005": {"STTC"}, # ST depression (diagnostic context — not form-only STD_)
    "164930006": {"STTC"}, # ST elevation  (diagnostic context — not form-only STE_)
    "164931005": {"STTC"}, # ST upsloping
    "164933008": {"STTC"}, # ST abnormality (generic parent)
    "55930002":  {"STTC"}, # ST segment finding (generic parent used in Georgia)
 
    # Ischemic ST-T changes  (ISC_ family → STTC)
    "418289004": {"STTC"}, # ischemia-related T-wave change
    "428417006": {"STTC"}, # early repolarization
    "413444003": {"STTC"}, # ischemic chest pain with ST change (maps to STTC in challenge)
 
    # Long QT / drug/electrolyte effect  (PTB-XL: LNGQT, DIG, EL → STTC)
    "111975006": {"STTC"}, # prolonged QT interval (LNGQT)
}
 
# ---------------------------------------------------------------------------
# Codes that are purely "normal/sinus rhythm" — enable NORM only if
# no abnormal diagnostic superclass is also present.
# ---------------------------------------------------------------------------
NORMAL_SNOMED = {
    "426783006",   # normal sinus rhythm (SR in PTB-XL — rhythm-only, but used as normality proxy)
    "11854006",    # normal ECG finding (direct NORM equivalent)
}
 
# ---------------------------------------------------------------------------
# Rhythm-only and ventricular-ectopy SNOMED codes that BLOCK NORM assignment but
# do NOT themselves map to any PTB-XL diagnostic superclass.
# These correspond to PTB-XL rhythm statements (rhythm=1.0, diagnostic=NaN) and to
# ventricular ectopy (PVC, ventricular premature beats, fusion beats).
# ---------------------------------------------------------------------------
RHYTHM_ONLY_SNOMED = {
    "164889003",   # atrial fibrillation  (AFIB)
    "164890007",   # atrial flutter       (AFLT)
    "427172004",   # premature ventricular contractions
    "426761007",   # supraventricular tachycardia
    "426995002",   # junctional escape
    "427393009",   # sinus arrhythmia     (SARRH)
    "17338001",    # ventricular premature beat (PVC-like)
    "13640000",    # ventricular fusion beats (ventricular ectopy)
    "233896004",   # AV nodal re-entrant tachycardia (Chapman AVNRT)
    "10742009",    # sick sinus syndrome
    "49260003",    # idioventricular rhythm
    "29320008",    # atrioventricular junctional rhythm
}
 
# ---------------------------------------------------------------------------
# Form-only SNOMED codes (diagnostic=NaN in PTB-XL) that must NOT
# map to any superclass and must NOT block NORM on their own.
# Having these here makes the intent explicit; the code ignores them via
# the SNOMED_TO_SUPER lookup (they are simply absent from that dict).
# Annotated for documentation — not used in code logic.
# ---------------------------------------------------------------------------
# "164854000" STD_ (non-specific ST depression — form only)
# "164861001" STE_ (non-specific ST elevation  — form only; NOTE: same concept as diagnostic
#             ST elevation; context-dependence is unavoidable when using SNOMED without
#             PTB-XL metadata. We keep "164930006" in STTC above and accept this ambiguity.)
# "164934002" inverted T-waves (form) — also maps to STTC diagnostically via T-wave abnormal;
#             keeping it in STTC is conservative and consistent with most challenge approaches.
# "59931005"  T-wave inversion — same dual-role note as above.
 
# ---------------------------------------------------------------------------
# Chapman text-name fallback mapping
# Based on Chapman's ConditionNames_SNOMED-CT.csv condition abbreviations.
# ---------------------------------------------------------------------------
CHAPMAN_NAME_TO_SUPER = {
    # -- CD --
    "AVB":   {"CD"},   # AV block (unspecified)
    "1AVB":  {"CD"},   # first-degree AV block
    "2AVB":  {"CD"},   # second-degree AV block
    "2AVB1": {"CD"},   # Mobitz type I
    "2AVB2": {"CD"},   # Mobitz type II
    "3AVB":  {"CD"},   # third-degree AV block
    "CLBBB": {"CD"},   # complete LBBB
    "LBBB":  {"CD"},   # LBBB generic
    "ILBBB": {"CD"},   # incomplete LBBB
    "CRBBB": {"CD"},   # complete RBBB
    "RBBB":  {"CD"},   # RBBB generic
    "IRBBB": {"CD"},   # incomplete RBBB
    "IVB":   {"CD"},   # intraventricular block (IVCD)
    "WPW":   {"CD"},   # Wolff-Parkinson-White
    "LAFB":  {"CD"},   # left anterior fascicular block
    "LPFB":  {"CD"},   # left posterior fascicular block
 
    # -- HYP --
    "LVH":   {"HYP"},  # left ventricular hypertrophy
    "RVH":   {"HYP"},  # right ventricular hypertrophy
    "LAH":   {"HYP"},  # left atrial hypertrophy/enlargement
    "LAE":   {"HYP"},  # left atrial enlargement (alias)
    "RAH":   {"HYP"},  # right atrial hypertrophy/enlargement
    "RAE":   {"HYP"},  # right atrial enlargement (alias)
 
    # -- MI --
    "MI":    {"MI"},   # myocardial infarction (generic)
    "AMI":   {"MI"},   # acute MI
    "OMI":   {"MI"},   # old MI
    "MIBW":  {"MI"},   # MI in posterior wall
    "MIFW":  {"MI"},   # MI in front wall
    "MILW":  {"MI"},   # MI in lateral wall
    "MISW":  {"MI"},   # MI in septal wall
 
    # -- STTC --
    "STTC":  {"STTC"}, # ST/T changes (direct PTB-XL label name used in Chapman)
    "STD":   {"STTC"}, # ST depression  ← FIXED: was "STDD" (wrong) in original
    "STE":   {"STTC"}, # ST elevation
    "STTD":  {"STTC"}, # ST-T depression (alias)
    "TWC":   {"STTC"}, # T-wave change
    "TWO":   {"STTC"}, # T-wave opposite (inverted)
    # "TWA" deliberately EXCLUDED: in Chapman TWA = T-wave alternans (rhythm/form finding),
    # NOT T-wave abnormality.  Mapping it to STTC was incorrect.
}
 
# Chapman text names that indicate a normal/sinus ECG (enable NORM if no abnormalities).
CHAPMAN_NORMAL_NAMES = {
    "SR",    # sinus rhythm
    "NSR",   # normal sinus rhythm
}
 
# Chapman text names that are rhythm-only and block NORM.
# These mirror PTB-XL's rhythm-only statements.
CHAPMAN_RHYTHM_BLOCK_NAMES = {
    "AF",    "AFIB",                # atrial fibrillation
    "AFL",                          # atrial flutter
    "SVT",   "AT", "AVNRT", "AVRT",# supraventricular tachycardias
    "SB",                           # sinus bradycardia   ← ADDED (was missing)
    "ST",    "STACH",               # sinus tachycardia
    "SAAWR",                        # sinus node re-entrant tachycardia / SAAWR
    "SI",    "SARRH",               # sinus irregularity / arrhythmia
    "PAC",   "SVPB",                # atrial premature complex
    "PVC",   "VPB",                 # ventricular premature complex
    "BIGU",  "TRIGU",               # bigeminy/trigeminy
    "PACE",                         # pacemaker rhythm
    "JUNCTIONAL", "JR",             # junctional rhythm
}


# ----------------------------
# Utility helpers
# ----------------------------
def run_cmd(cmd: str, cwd: Optional[str] = None):
    print(f"[cmd] {cmd}")
    p = subprocess.run(["bash", "-lc", cmd], cwd=cwd)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed with code {p.returncode}: {cmd}")


def safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)


def load_tags(ptb_tags_path: Optional[str]) -> List[str]:
    if ptb_tags_path and os.path.exists(ptb_tags_path):
        tags = np.load(ptb_tags_path, allow_pickle=True).tolist()
        if not isinstance(tags, list):
            tags = list(tags)
        return tags
    return DEFAULT_TAGS.copy()


def _safe_load_state_dict(path: str, device: torch.device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    return state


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
def delineate_with_lead_voting_chunk(
    model: torch.nn.Module,
    windows_12lead: np.ndarray,   # (Nw,12,L)
    device: torch.device,
    batch_size: int = 256,
    use_lead_conf_weights: bool = True,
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

        if use_lead_conf_weights:
            conf = probs.max(dim=1).values.mean(dim=1)
            fused_sum.index_add_(0, idx, probs * conf[:, None, None])
            weight_sum.index_add_(0, idx, conf)
        else:
            fused_sum.index_add_(0, idx, probs)
            weight_sum.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))

    fused_probs = fused_sum / (weight_sum[:, None, None] + 1e-8)
    fused = torch.argmax(fused_probs, dim=1).numpy().astype(np.int64)

    pred_segments = []
    for i in range(Nw):
        p_defrag = defragment_prediction(fused[i])
        segs = extract_non_background_segments(np.asarray(p_defrag))
        pred_segments.append(segs)

    return pred_segments


def resample_1d_to_256(x: np.ndarray, out_len: int = 256) -> np.ndarray:
    n = x.shape[0]
    if n == out_len:
        return x.astype(np.float32, copy=False)
    xp = np.linspace(0.0, 1.0, num=n, endpoint=True, dtype=np.float32)
    fp = x.astype(np.float32, copy=False)
    xq = np.linspace(0.0, 1.0, num=out_len, endpoint=True, dtype=np.float32)
    return np.interp(xq, xp, fp).astype(np.float32, copy=False)


def _sorted_segments(segments):
    return sorted(((int(c), int(s), int(e)) for (c, s, e) in segments), key=lambda x: (x[1], x[2]))


def pick_post_segment_strict(
    segments,
    anchor_end: int,
    target_id: int,
    max_post: int,
    stop_ids: Tuple[int, ...],
):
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


def pick_pre_segment_strict(
    segments,
    anchor_start: int,
    target_id: int,
    max_pre: int,
    stop_ids: Tuple[int, ...],
):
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


def iter_qrs_in_window(segments, qrs_id):
    for cls, s, e in segments:
        if int(cls) == qrs_id:
            yield int(s), int(e)


# ----------------------------
# Download + record discovery
# ----------------------------
def find_dataset_root(raw_root: str, dataset: str) -> Optional[str]:
    raw_root = os.path.abspath(raw_root)
    candidates = []

    if dataset == "georgia":
        for p in Path(raw_root).rglob("*.hea"):
            # Georgia files in Challenge set are Axxxx / E0xxxx-style, but directory name is reliable
            sp = str(p).lower()
            if "georgia" in sp:
                candidates.append(str(p.parent))
    elif dataset == "chapman":
        for p in Path(raw_root).rglob("*.hea"):
            sp = str(p).lower()
            if "ecg-arrhythmia" in sp or "wfdbrecords" in sp:
                candidates.append(str(p.parent))

    if not candidates:
        return None

    # Find common ancestor that still contains all record files.
    common = os.path.commonpath(candidates)
    return common


def ensure_downloaded(dataset: str, raw_root: str):
    root = find_dataset_root(raw_root, dataset)
    if root is not None:
        print(f"[{dataset}] found existing data under: {root}")
        return

    safe_mkdir(raw_root)

    if shutil.which("wget") is None:
        raise RuntimeError(
            "wget is required for the auto-download path in this script. "
            "Install wget or download the datasets manually first."
        )

    if dataset == "chapman":
        # Fast path: use the ZIP that PhysioNet provides.
        base_dir = os.path.join(raw_root, "physionet.org", "files", "ecg-arrhythmia", "1.0.0")
        safe_mkdir(base_dir)

        zip_path = os.path.join(base_dir, "ecg-arrhythmia-1.0.0.zip")
        url = "https://physionet.org/static/published-projects/ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip"

        if not os.path.exists(zip_path):
            cmd = f"cd {shlex_quote(base_dir)} && wget -c -O {shlex_quote(os.path.basename(zip_path))} {shlex_quote(url)}"
            run_cmd(cmd)

        # unzip only if data folder not already present
        wfdb_dir = os.path.join(base_dir, "WFDBRecords")
        if not os.path.isdir(wfdb_dir):
            if shutil.which('unzip') is None:
                raise RuntimeError("unzip is required to extract the Chapman ZIP archive.")
            cmd = f"cd {shlex_quote(base_dir)} && unzip -q -n {shlex_quote(os.path.basename(zip_path))}"
            run_cmd(cmd)

        # Also fetch the small metadata files if missing
        for extra in ["ConditionNames_SNOMED-CT.csv", "RECORDS", "SHA256SUMS.txt", "LICENSE.txt"]:
            dst = os.path.join(base_dir, extra)
            if not os.path.exists(dst):
                extra_url = f"https://physionet.org/files/ecg-arrhythmia/1.0.0/{extra}"
                cmd = f"cd {shlex_quote(base_dir)} && wget -c -N {shlex_quote(extra_url)}"
                run_cmd(cmd)

    elif dataset == "georgia":
        # Recursive is still needed, but restrict aggressively to signal files only.
        base_dir = os.path.join(raw_root, "physionet.org", "files", "challenge-2021", "1.0.3", "training", "georgia")
        safe_mkdir(base_dir)

        url = "https://physionet.org/files/challenge-2021/1.0.3/training/georgia/"

        # Download only WFDB signal/header files, avoid html clutter as much as possible.
        cmd = (
            f"cd {shlex_quote(raw_root)} && "
            f"wget -r -N -c -np "
            f"-A .hea,.mat "
            f"-R 'index.html*' "
            f"--reject-regex '.*\\?.*' "
            f"{shlex_quote(url)}"
        )
        run_cmd(cmd)

    else:
        raise ValueError(dataset)

def shlex_quote(s: str) -> str:
    import shlex
    return shlex.quote(s)


def list_record_bases(raw_root: str, dataset: str) -> List[str]:
    """
    Returns record paths without extension, suitable for wfdb.rdsamp(record_base)
    or custom .mat/.hea loading.
    """
    record_bases = []

    for hea in Path(raw_root).rglob("*.hea"):
        sp = str(hea).lower()

        if dataset == "georgia":
            if "georgia" not in sp:
                continue
        elif dataset == "chapman":
            if ("ecg-arrhythmia" not in sp) and ("wfdbrecords" not in sp):
                continue
        else:
            continue

        record_bases.append(str(hea.with_suffix("")))

    record_bases = sorted(set(record_bases))
    return record_bases


# ----------------------------
# Header parsing + label mapping
# ----------------------------
def read_header_lines(record_base: str) -> List[str]:
    hea = record_base + ".hea"
    with open(hea, "r", encoding="utf-8", errors="ignore") as f:
        return [line.rstrip("\n") for line in f]


def parse_fs_and_length_from_header(lines: List[str]) -> Tuple[int, int]:
    """
    Parse WFDB/challenge header first line robustly.

    Common forms include:
      record n_sig fs n_samples
      record n_sig fs/samps_per_frame n_samples
      record n_sig fs n_samples base_time base_date

    We only need:
      - fs
      - n_samples

    Example problematic case:
      first[2] might be "500"
      first[3] might be "500000/mV"  <-- not n_samples
    """
    first = lines[0].strip().split()
    if len(first) < 3:
        raise ValueError(f"Malformed header first line: {lines[0]!r}")

    # token 2 is usually fs or fs/samps_per_frame
    fs_token = first[2]
    fs_str = fs_token.split("/")[0]
    try:
        fs = int(float(fs_str))
    except Exception as e:
        raise ValueError(f"Could not parse sampling frequency from header line: {lines[0]!r}") from e

    # n_samples is the first integer token AFTER fs token
    # skip tokens like "500000/mV", dates, times, etc.
    n_samples = None
    for tok in first[3:]:
        # accept only plain integer tokens
        if tok.isdigit():
            n_samples = int(tok)
            break

    if n_samples is None:
        raise ValueError(f"Could not parse n_samples from header line: {lines[0]!r}")

    return fs, n_samples


def parse_dx_codes_from_header(lines: List[str]) -> List[str]:
    """
    Robustly parse diagnosis codes from header lines.

    Supports:
      #Dx: ...
      # Dx: ...
      #dx: ...
      # dx: ...
    """
    for line in lines:
        s = line.strip()
        if not s.startswith("#"):
            continue

        body = s[1:].strip()
        if ":" not in body:
            continue

        key, raw = body.split(":", 1)
        key = key.strip().lower()
        raw = raw.strip()

        if key != "dx":
            continue

        if not raw:
            return []

        return [x.strip() for x in raw.split(",") if x.strip()]

    return []


def _is_snomed_code(x: str) -> bool:
    x = x.strip()
    return x.isdigit()


def map_codes_to_superclasses(codes: List[str], tags: List[str]) -> Tuple[np.ndarray, List[str], bool]:
    """
    Map diagnosis labels into PTB-XL diagnostic superclasses.

    Changes vs. original:
    - Uses the corrected SNOMED_TO_SUPER / CHAPMAN_NAME_TO_SUPER tables.
    - Uses CHAPMAN_RHYTHM_BLOCK_NAMES (new) so Chapman "SB", "AF", etc. correctly block NORM.
    - Left axis deviation (164884008) removed from HYP — it is a form statement.
    - Low atrial rhythm (251146004) removed from CD — it is rhythm-only.
    - "STDD" → "STD" fix for Chapman ST depression.
    - "TWA" excluded from STTC (T-wave alternans ≠ T-wave abnormality).
    """
    tag_to_i = {t: i for i, t in enumerate(tags)}
    mapped = set()

    code_set = {c.strip() for c in codes if str(c).strip()}

    has_normal_signal = False
    has_rhythm_only_non_normal = False

    for code in code_set:
        code_stripped = code.strip()

        if _is_snomed_code(code_stripped):
            # --- SNOMED path (Georgia, and Chapman if SNOMED codes are present) ---
            if code_stripped in SNOMED_TO_SUPER:
                mapped.update(SNOMED_TO_SUPER[code_stripped])
            if code_stripped in NORMAL_SNOMED:
                has_normal_signal = True
            if code_stripped in RHYTHM_ONLY_SNOMED:
                has_rhythm_only_non_normal = True
        else:
            # --- Chapman textual fallback path ---
            code_u = code_stripped.upper()
            if code_u in CHAPMAN_NAME_TO_SUPER:
                mapped.update(CHAPMAN_NAME_TO_SUPER[code_u])
            if code_u in CHAPMAN_NORMAL_NAMES:
                has_normal_signal = True
            if code_u in CHAPMAN_RHYTHM_BLOCK_NAMES:   # ← uses new set
                has_rhythm_only_non_normal = True

    # Strict NORM: only if explicitly normal AND no mapped abnormal diagnostic class
    # AND no known rhythm-only abnormal signal.
    if has_normal_signal and not mapped and not has_rhythm_only_non_normal:
        mapped.add("NORM")

    y = np.zeros((len(tags),), dtype=np.uint8)
    for lab in sorted(mapped):
        if lab in tag_to_i:
            y[tag_to_i[lab]] = 1

    scored = bool(y.sum() > 0)
    mapped_labels = [tags[i] for i in range(len(tags)) if y[i] > 0]
    return y, mapped_labels, scored


# ----------------------------
# Signal I/O
# ----------------------------
def load_signal_from_record(record_base: str) -> Tuple[np.ndarray, int]:
    """
    Returns:
      sig: (T, 12) float32 in mV-ish scale as provided by file
      fs:  int
    Works for both:
      - WFDB style headers + dat
      - Challenge headers + MATLAB .mat
    """
    lines = read_header_lines(record_base)
    fs, _ = parse_fs_and_length_from_header(lines)

    mat_path = record_base + ".mat"
    dat_path = record_base + ".dat"

    if os.path.exists(mat_path):
        obj = scipy.io.loadmat(mat_path)
        # Common challenge variable name is 'val' with shape (12, T)
        if "val" in obj:
            x = obj["val"]
        else:
            candidates = [v for k, v in obj.items() if not k.startswith("__") and isinstance(v, np.ndarray)]
            if len(candidates) == 0:
                raise RuntimeError(f"No numeric array found in {mat_path}")
            x = max(candidates, key=lambda a: a.size)

        x = np.asarray(x)
        if x.ndim != 2:
            raise RuntimeError(f"Unexpected mat signal ndim for {mat_path}: {x.ndim}")

        # Challenge mat format is typically (12, T)
        if x.shape[0] == 12:
            sig = x.T
        elif x.shape[1] == 12:
            sig = x
        else:
            raise RuntimeError(f"Unexpected shape in {mat_path}: {x.shape}")

        return sig.astype(np.float32, copy=False), fs

    # Fallback: try wfdb for DAT-based records.
    import wfdb
    sig, fields = wfdb.rdsamp(record_base)
    return sig.astype(np.float32, copy=False), int(fields["fs"])


def resample_signal_if_needed(sig: np.ndarray, fs: int, target_fs: int = 500) -> np.ndarray:
    if fs == target_fs:
        return sig.astype(np.float32, copy=False)

    g = math.gcd(fs, target_fs)
    up = target_fs // g
    down = fs // g

    # Resample along time axis
    sig_rs = resample_poly(sig, up=up, down=down, axis=0)
    return sig_rs.astype(np.float32, copy=False)


# ----------------------------
# Record indexing
# ----------------------------
def build_record_table(
    dataset: str,
    raw_root: str,
    tags: List[str],
    keep_only_scored: bool = True,
) -> pd.DataFrame:
    record_bases = list_record_bases(raw_root, dataset)

    if len(record_bases) == 0:
        raise RuntimeError(f"No records found for dataset={dataset!r} under {raw_root}")

    rows = []
    for rec_idx, record_base in enumerate(tqdm(record_bases, desc=f"[{dataset}] scan headers")):
        lines = read_header_lines(record_base)
        fs, nsamp = parse_fs_and_length_from_header(lines)
        codes = parse_dx_codes_from_header(lines)
        y, mapped_labels, scored = map_codes_to_superclasses(codes, tags)

        if keep_only_scored and not scored:
            continue

        rows.append({
            "dataset": dataset,
            "record_base": record_base,
            "record_id": len(rows),  # sequential within kept subset
            "orig_record_name": os.path.basename(record_base),
            "fs": fs,
            "n_samples_raw": nsamp,
            "dx_codes": ",".join(codes),
            "mapped_labels": "|".join(mapped_labels),
            "scored_record": int(scored),
            **{f"tag_{tags[i]}": int(y[i]) for i in range(len(tags))}
        })

    df = pd.DataFrame(rows)

    if len(df) == 0:
        raise RuntimeError(f"No mappable/scored records found for dataset={dataset}")
    return df


def count_total_windows(df: pd.DataFrame) -> int:
    total = 0
    for row in tqdm(df.itertuples(index=False), desc=f"[{df.iloc[0]['dataset']}] count windows"):
        sig, fs = load_signal_from_record(row.record_base)
        sig = resample_signal_if_needed(sig, fs, TARGET_FS)
        T = sig.shape[0]
        if T < WINDOW_SIZE:
            continue
        total += 1 + (T - WINDOW_SIZE) // STRIDE
    return int(total)


# ----------------------------
# Base dataset creation
# ----------------------------
def create_base_windows_dataset(
    dataset: str,
    df: pd.DataFrame,
    out_dir: str,
    tags: List[str],
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int = 256,
):
    safe_mkdir(out_dir)
    out_prefix = os.path.join(out_dir, f"{dataset}_ecg_windows_1536_500hz_12lead")

    total_windows = count_total_windows(df)
    print(f"[{dataset}] records kept: {len(df)}")
    print(f"[{dataset}] total windows: {total_windows}")

    if total_windows <= 0:
        raise RuntimeError(f"[{dataset}] total_windows <= 0")

    maxlen = max(1, min(256, max(len(x) for x in df["mapped_labels"].tolist())))

    windows_path = f"{out_prefix}_windows.npy"
    y_labelset_path = f"{out_prefix}_y_labelset.npy"
    y_multihot_path = f"{out_prefix}_y_multihot.npy"
    ecg_id_path = f"{out_prefix}_ecg_id.npy"
    win_idx_path = f"{out_prefix}_win_idx.npy"
    pred_segments_path = f"{out_prefix}_pred_segments.npy"
    tags_path = f"{out_prefix}_tags.npy"
    meta_path = f"{out_prefix}_meta.npy"
    record_table_path = f"{out_prefix}_record_table.csv"

    np.save(tags_path, np.asarray(tags, dtype=object))
    np.save(meta_path, np.array([WINDOW_SIZE, STRIDE], dtype=np.int32))
    df.to_csv(record_table_path, index=False)

    windows_mm = open_memmap(
        windows_path, mode="w+", dtype=np.float32, shape=(total_windows, 12, WINDOW_SIZE)
    )
    y_labelset_mm = open_memmap(
        y_labelset_path, mode="w+", dtype=f"<U{maxlen}", shape=(total_windows,)
    )
    y_multihot_mm = open_memmap(
        y_multihot_path, mode="w+", dtype=np.uint8, shape=(total_windows, len(tags))
    )
    ecg_id_mm = open_memmap(
        ecg_id_path, mode="w+", dtype=np.int32, shape=(total_windows,)
    )
    win_idx_mm = open_memmap(
        win_idx_path, mode="w+", dtype=np.int16, shape=(total_windows,)
    )

    pred_segments_all = []
    k = 0

    tag_cols = [f"tag_{t}" for t in tags]

    for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"[{dataset}] write windows"):
        sig, fs = load_signal_from_record(row.record_base)
        sig = resample_signal_if_needed(sig, fs, TARGET_FS)

        if sig.ndim != 2 or sig.shape[1] != 12:
            raise RuntimeError(f"[{dataset}] expected signal (T,12), got {sig.shape} for {row.record_base}")

        T = sig.shape[0]
        if T < WINDOW_SIZE:
            continue

        labels = [tags[i] for i, c in enumerate([getattr(row, c) for c in tag_cols]) if int(c) == 1]
        labelset_str = "|".join(labels)

        mh = np.asarray([getattr(row, c) for c in tag_cols], dtype=np.uint8)

        n_wins = 1 + (T - WINDOW_SIZE) // STRIDE
        rec_windows = np.empty((n_wins, 12, WINDOW_SIZE), dtype=np.float32)

        for w in range(n_wins):
            start = w * STRIDE
            seg = sig[start:start + WINDOW_SIZE, :]      # (L,12)
            seg = seg.T.astype(np.float32, copy=False)   # (12,L)

            rec_windows[w] = seg
            windows_mm[k] = seg
            y_labelset_mm[k] = labelset_str
            y_multihot_mm[k] = mh
            ecg_id_mm[k] = int(row.record_id)
            win_idx_mm[k] = w
            k += 1

        rec_pred_segments = delineate_with_lead_voting_chunk(
            model=model,
            windows_12lead=rec_windows,
            device=device,
            batch_size=batch_size,
            use_lead_conf_weights=True,
        )
        pred_segments_all.extend(rec_pred_segments)

    if k != total_windows:
        raise RuntimeError(f"[{dataset}] Filled {k} windows, expected {total_windows}")

    del windows_mm, y_labelset_mm, y_multihot_mm, ecg_id_mm, win_idx_mm

    pred_segments_arr = np.asarray(pred_segments_all, dtype=object)
    np.save(pred_segments_path, pred_segments_arr)

    print(f"[{dataset}] base dataset saved to prefix: {out_prefix}")
    return out_prefix


# ----------------------------
# Beat refinement
# ----------------------------
def refine_base_dataset_to_beats(
    prefix: str,
    out_prefix: Optional[str] = None,
    out_len: int = 256,
    p_id: int = 3,
    qrs_id: int = 1,
    t_id: int = 2,
    max_pre: int = 250,
    max_post: int = 600,
    p_min: int = 10,
    p_max: int = 200,
    qrs_min: int = 20,
    qrs_max: int = 120,
    t_min: int = 20,
    t_max: int = 400,
    require_p: bool = False,
    require_t: bool = False,
):
    out_prefix = out_prefix or (prefix + "_v2stack")

    windows_path = f"{prefix}_windows.npy"
    pred_segments_path = f"{prefix}_pred_segments.npy"
    y_multihot_path = f"{prefix}_y_multihot.npy"
    ecg_id_path = f"{prefix}_ecg_id.npy"
    win_idx_path = f"{prefix}_win_idx.npy"
    tags_path = f"{prefix}_tags.npy"
    meta_path = f"{prefix}_meta.npy"

    for p in [windows_path, pred_segments_path, y_multihot_path, ecg_id_path, win_idx_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(p)

    pred_segments = np.load(pred_segments_path, allow_pickle=True)
    n_win = len(pred_segments)

    windows_mm = np.load(windows_path, mmap_mode="r")
    y_mm = np.load(y_multihot_path, mmap_mode="r")
    ecg_id_mm = np.load(ecg_id_path, mmap_mode="r")
    win_idx_mm = np.load(win_idx_path, mmap_mode="r")

    beats_per_win = np.zeros((n_win,), dtype=np.int32)
    total_beats = 0

    for i in tqdm(range(n_win), desc=f"[{Path(prefix).name}] count beats"):
        segs = pred_segments[i]
        if segs is None or len(segs) == 0:
            continue

        cnt = 0
        for qrs_s, qrs_e in iter_qrs_in_window(segs, qrs_id):
            if not duration_ok(qrs_s, qrs_e, qrs_min, qrs_max):
                continue

            p_seg = pick_pre_segment_strict(
                segs,
                anchor_start=qrs_s,
                target_id=p_id,
                max_pre=max_pre,
                stop_ids=(qrs_id,),
            )
            t_seg = pick_post_segment_strict(
                segs,
                anchor_end=qrs_e,
                target_id=t_id,
                max_post=max_post,
                stop_ids=(qrs_id,),
            )

            if p_seg is not None and not duration_ok(p_seg[0], p_seg[1], p_min, p_max):
                p_seg = None
            if t_seg is not None and not duration_ok(t_seg[0], t_seg[1], t_min, t_max):
                t_seg = None

            if require_p and (p_seg is None):
                continue
            if require_t and (t_seg is None):
                continue

            cnt += 1

        beats_per_win[i] = cnt
        total_beats += cnt

    if total_beats == 0:
        raise RuntimeError(f"No beats found for {prefix}")

    X_path = f"{out_prefix}_X.npy"
    yb_path = f"{out_prefix}_y.npy"
    ecg_out_path = f"{out_prefix}_ecg_id.npy"
    win_global_path = f"{out_prefix}_win_global.npy"
    beat_in_win_path = f"{out_prefix}_beat_in_win.npy"
    qrs_s_path = f"{out_prefix}_qrs_start.npy"
    qrs_e_path = f"{out_prefix}_qrs_end.npy"
    qrs_c_path = f"{out_prefix}_qrs_center.npy"
    present_mask_path = f"{out_prefix}_present_bits.npy"

    X_mm = open_memmap(X_path, mode="w+", dtype=np.float32, shape=(total_beats, 12, 6, out_len))
    yb_mm = open_memmap(yb_path, mode="w+", dtype=np.uint8, shape=(total_beats, y_mm.shape[1]))
    ecg_out_mm = open_memmap(ecg_out_path, mode="w+", dtype=np.int32, shape=(total_beats,))
    win_global_mm = open_memmap(win_global_path, mode="w+", dtype=np.int32, shape=(total_beats,))
    beat_in_win_mm = open_memmap(beat_in_win_path, mode="w+", dtype=np.int16, shape=(total_beats,))
    qrs_s_mm = open_memmap(qrs_s_path, mode="w+", dtype=np.int16, shape=(total_beats,))
    qrs_e_mm = open_memmap(qrs_e_path, mode="w+", dtype=np.int16, shape=(total_beats,))
    qrs_c_mm = open_memmap(qrs_c_path, mode="w+", dtype=np.int16, shape=(total_beats,))
    present_bits_mm = open_memmap(present_mask_path, mode="w+", dtype=np.uint8, shape=(total_beats,))

    if os.path.exists(tags_path):
        np.save(f"{out_prefix}_tags.npy", np.load(tags_path, allow_pickle=True))
    if os.path.exists(meta_path):
        np.save(f"{out_prefix}_base_meta.npy", np.load(meta_path, allow_pickle=True))

    refine_params = dict(
        out_len=out_len,
        p_id=p_id, qrs_id=qrs_id, t_id=t_id,
        max_pre=max_pre, max_post=max_post,
        p_min=p_min, p_max=p_max,
        qrs_min=qrs_min, qrs_max=qrs_max,
        t_min=t_min, t_max=t_max,
        require_p=bool(require_p),
        require_t=bool(require_t),
    )
    np.save(f"{out_prefix}_refine_params.npy", np.array([refine_params], dtype=object))

    k = 0
    for i in tqdm(range(n_win), desc=f"[{Path(prefix).name}] write beats"):
        segs = pred_segments[i]
        if segs is None or len(segs) == 0:
            continue

        window = windows_mm[i]
        y_row = y_mm[i]
        ecg_id = int(ecg_id_mm[i])

        beat_idx_local = 0
        for qrs_s, qrs_e in iter_qrs_in_window(segs, qrs_id):
            if not duration_ok(qrs_s, qrs_e, qrs_min, qrs_max):
                continue

            p_seg = pick_pre_segment_strict(
                segs,
                anchor_start=qrs_s,
                target_id=p_id,
                max_pre=max_pre,
                stop_ids=(qrs_id,),
            )
            t_seg = pick_post_segment_strict(
                segs,
                anchor_end=qrs_e,
                target_id=t_id,
                max_post=max_post,
                stop_ids=(qrs_id,),
            )

            if p_seg is not None and not duration_ok(p_seg[0], p_seg[1], p_min, p_max):
                p_seg = None
            if t_seg is not None and not duration_ok(t_seg[0], t_seg[1], t_min, t_max):
                t_seg = None

            if require_p and (p_seg is None):
                continue
            if require_t and (t_seg is None):
                continue

            sample = np.zeros((12, 6, out_len), dtype=np.float32)
            present_bits = 0

            if p_seg is not None:
                ps, pe = int(p_seg[0]), int(p_seg[1])
                if pe - ps >= 2:
                    for ld in range(12):
                        sample[ld, 0, :] = resample_1d_to_256(window[ld, ps:pe], out_len)
                    sample[:, 3, :] = 1.0
                    present_bits |= 1 << 0

            if qrs_e - qrs_s >= 2:
                for ld in range(12):
                    sample[ld, 1, :] = resample_1d_to_256(window[ld, qrs_s:qrs_e], out_len)
                sample[:, 4, :] = 1.0
                present_bits |= 1 << 1

            if t_seg is not None:
                ts, te = int(t_seg[0]), int(t_seg[1])
                if te - ts >= 2:
                    for ld in range(12):
                        sample[ld, 2, :] = resample_1d_to_256(window[ld, ts:te], out_len)
                    sample[:, 5, :] = 1.0
                    present_bits |= 1 << 2

            X_mm[k] = sample
            yb_mm[k] = y_row
            ecg_out_mm[k] = ecg_id
            win_global_mm[k] = int(i)
            beat_in_win_mm[k] = int(beat_idx_local)
            qrs_s_mm[k] = int(qrs_s)
            qrs_e_mm[k] = int(qrs_e)
            qrs_c_mm[k] = int((qrs_s + qrs_e) // 2)
            present_bits_mm[k] = np.uint8(present_bits)

            k += 1
            beat_idx_local += 1

    if k != total_beats:
        raise RuntimeError(f"Wrote {k} beats, expected {total_beats}")

    del X_mm, yb_mm, ecg_out_mm, win_global_mm, beat_in_win_mm, qrs_s_mm, qrs_e_mm, qrs_c_mm, present_bits_mm
    del windows_mm, y_mm, ecg_id_mm, win_idx_mm

    print(f"Saved refined dataset: {out_prefix}")
    return out_prefix


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="datasets_external")
    ap.add_argument("--saved-model-path", type=str, required=True)
    ap.add_argument("--ptb-tags-path", type=str, default=None,
                    help="Optional: tags.npy from your PTB pipeline to force identical label order.")
    ap.add_argument("--datasets", type=str, default="chapman,georgia",
                    help="Comma-separated subset of: chapman,georgia")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--keep-only-scored", action="store_true", default=True,
                    help="Keep only records that map to at least one PTB superclass.")
    args = ap.parse_args()

    safe_mkdir(args.raw_root)
    safe_mkdir(args.out_dir)

    tags = load_tags(args.ptb_tags_path)
    print("Using tags order:", tags)

    wanted = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    for ds in wanted:
        if ds not in {"chapman", "georgia"}:
            raise ValueError(f"Unsupported dataset: {ds}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = (device.type == "cuda")

    model = UNet_3Plus(in_channels=1, n_classes=4)
    model.load_state_dict(_safe_load_state_dict(args.saved_model_path, device))
    model.to(device)
    model.eval()

    for dataset in wanted:
        print("\n" + "=" * 80)
        print(f"PROCESS DATASET: {dataset}")
        print("=" * 80)

        ensure_downloaded(dataset, args.raw_root)

        df = build_record_table(
            dataset=dataset,
            raw_root=args.raw_root,
            tags=tags,
            keep_only_scored=args.keep_only_scored,
        )

        base_prefix = create_base_windows_dataset(
            dataset=dataset,
            df=df,
            out_dir=args.out_dir,
            tags=tags,
            model=model,
            device=device,
            batch_size=args.batch_size,
        )

        refine_base_dataset_to_beats(
            prefix=base_prefix,
            out_prefix=base_prefix + "_v2stack",
            out_len=256,
            p_id=3,
            qrs_id=1,
            t_id=2,
            max_pre=250,
            max_post=600,
            p_min=10,
            p_max=200,
            qrs_min=20,
            qrs_max=120,
            t_min=20,
            t_max=400,
            require_p=False,
            require_t=False,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
