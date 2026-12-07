"""Paths, published checkpoints, protocol constants and experiment lists for the REVIEW_1 experiments.

Everything that decides *what* is run lives here. Override paths from the CLI of run_all where offered,
or edit this file before launching.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REVIEW_ROOT = REPO_ROOT / "REVIEW_1"
# Smoke mode (REVIEW1_SMOKE=1, set by `run_all --smoke`): tiny subsets, 1 epoch x few steps, separate folders.
SMOKE = os.environ.get("REVIEW1_SMOKE") == "1"
OUT_ROOT = REVIEW_ROOT / ("outputs_smoke" if SMOKE else "outputs")  # everything meant to be read
WORK_ROOT = REVIEW_ROOT / ("work_smoke" if SMOKE else "work")       # checkpoints, derived data, job markers
# Earlier rounds' results; round 3 only reads them.
PRIOR_OUT_ROOT = REVIEW_ROOT / "outputs"
PRIOR_WORK_ROOT = REVIEW_ROOT / "work"
# Round 3 (REVIEW1_ROUND3=1, set by `python -m REVIEW_1.r3_run_all`): new outputs in REVIEW_1_round3/ (no checkpoints),
# checkpoints and caches in REVIEW_1_round3_work/. REVIEW_1/outputs and REVIEW_1/work are never written.
ROUND3 = os.environ.get("REVIEW1_ROUND3") == "1"
if ROUND3:
    OUT_ROOT = REPO_ROOT / ("REVIEW_1_round3_smoke" if SMOKE else "REVIEW_1_round3")
    WORK_ROOT = REPO_ROOT / ("REVIEW_1_round3_work_smoke" if SMOKE else "REVIEW_1_round3_work")
# Round 4 (REVIEW1_ROUND4=1, set by `python -m REVIEW_1.r4_run_all` / r4_jobs): outputs in REVIEW_1_round4/,
# checkpoints and caches in REVIEW_1_round4_work/. Earlier rounds' folders are only read.
ROUND4 = os.environ.get("REVIEW1_ROUND4") == "1"
if ROUND4:
    OUT_ROOT = REPO_ROOT / ("REVIEW_1_round4_smoke" if SMOKE else "REVIEW_1_round4")
    WORK_ROOT = REPO_ROOT / ("REVIEW_1_round4_work_smoke" if SMOKE else "REVIEW_1_round4_work")
R3_OUT_ROOT = REPO_ROOT / "REVIEW_1_round3"
R3_WORK_ROOT = REPO_ROOT / "REVIEW_1_round3_work"
# B6 timing features are read from the round-1 cache in rounds 3 and 4 (built there already; read-only)
DUR_ROOT = PRIOR_WORK_ROOT if (ROUND3 or ROUND4) else WORK_ROOT

# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
PTB_PREFIX = REPO_ROOT / "datasets" / "ptbxl_ecg_windows_1536_500hz_12lead_v2stack"   # refined beats
PTB_BASE_PREFIX = REPO_ROOT / "datasets" / "ptbxl_ecg_windows_1536_500hz_12lead"      # 1536-sample windows
DATA_ROOT = Path(os.environ.get("ECG_DATA_ROOT", REPO_ROOT / "data"))
PTBXL_DIR = Path(os.environ.get("PTBXL_DIR", DATA_ROOT / "physionet.org/files/ptb-xl/1.0.3"))
PTBXL_CSV = PTBXL_DIR / "ptbxl_database.csv"

CHAPMAN_PREFIX = REPO_ROOT / "datasets_external" / "chapman_ecg_windows_1536_500hz_12lead_v2stack"
CHAPMAN_BASE_PREFIX = REPO_ROOT / "datasets_external" / "chapman_ecg_windows_1536_500hz_12lead"
CHAPMAN_RECORD_TABLE = REPO_ROOT / "datasets_external" / "chapman_ecg_windows_1536_500hz_12lead_record_table.csv"
CHAPMAN_RAW_ROOT = Path(os.environ.get("CHAPMAN_RAW_ROOT", DATA_ROOT))
CHAPMAN_CONDITION_NAMES = (CHAPMAN_RAW_ROOT / "physionet.org/files/ecg-arrhythmia/1.0.0/ConditionNames_SNOMED-CT.csv")

ANNOTATIONS_DIR = Path(os.environ.get("ECG_ANNOTATIONS_DIR", REPO_ROOT.parent / "annotations"))
CLINICAL_NPZ = ANNOTATIONS_DIR / "clinical_validation_results.npz"
DOCTOR_CSV = ANNOTATIONS_DIR / "cardiologist_beat_annotations_wide.csv"
READER_MANIFEST = ANNOTATIONS_DIR / "reader_selection_manifest.csv"

TAGS = ["CD", "HYP", "MI", "NORM", "STTC"]

# ---------------------------------------------------------------------------------------------
# Released checkpoints (../../checkpoints/published by default; override with ECG_PUB_CKPT_ROOT)
# ---------------------------------------------------------------------------------------------
PUB_ROOT = Path(os.environ.get("ECG_PUB_CKPT_ROOT", REPO_ROOT.parent / "checkpoints" / "published"))
PUB_SUP_CKPT = PUB_ROOT / "v3-aug-diff_test_0.7322" / "best.pt"        # supervised retrieval encoder
PUB_SUP_ARGS = PUB_ROOT / "v3-aug-diff_test_0.7322" / "args.json"
PUB_CLS_CKPT = PUB_ROOT / "v3_classifier_baseline" / "best.pt"         # matched classifier
PUB_CLS_ARGS = PUB_ROOT / "v3_classifier_baseline" / "args.json"
PUB_UNSUP_CKPT = PUB_ROOT / "embedder_unsup_simclr_v2" / "best.pt"      # unsupervised encoder
PUB_ENS_ROOT = PUB_ROOT / "embedder_ensemble_supcon_best"               # <TAG>/fold9_selected.pt (epoch chosen on fold 9)

# ---------------------------------------------------------------------------------------------
# Retrieval protocol (Section 4 of the manuscript)
# ---------------------------------------------------------------------------------------------
K = 75
TAU = 0.1
WEIGHT_MODE = "softmax"
AGG = "mean"
HNSW_M = 32
EF_CONSTRUCTION = 200
EF_SEARCH = 256
MAX_REF_BEATS = 150_000
INDEX_SEED = 0          # reference subsample seed; fixed for every run so all encoders see the same case base
THR_GRID = 200

# A4 grid (same 25 settings as Section 5.1.3); neighbours come from one k=K_MAX search per query
SWEEP_K = [25, 50, 75, 100, 150]
SWEEP_TAU = [0.03, 0.05, 0.1, 0.2, 0.3]
K_MAX = max(SWEEP_K)

# C2 weighting comparison (uniform plus progressively sharper softmax)
WEIGHT_TAUS = [0.003, 0.01, 0.03, 0.1, 0.3]
FIG3_QUERY_BEAT = 23840  # global beat index of the Figure 3 query (inference_samples/manifest.csv, exact_multilabel)

# ---------------------------------------------------------------------------------------------
# New training runs
# ---------------------------------------------------------------------------------------------
SEEDS = [0, 1, 2, 3, 4]
NUM_WORKERS = 4
EVAL_BATCH = 512

# Full supervised model: hyperparameters are read from the published checkpoint (ckpt["config"], then
# args.json); entries below only fill keys that neither source provides.
SUP_FALLBACK = dict(
    epochs=30, batch_size=320, tags_per_batch=5, samples_per_tag=64, lr=2e-4, wd=1e-2, temperature=0.1,
    emb_dim=128, pos_p=2.0, min_jacc=0.10, lambda_rec=0.0, record_pair_frac=0.0, warmup_epochs=2,
    min_lr_ratio=0.05, always_include_tag="HYP", norm_cap_frac=0.35, exclude_tag="",
)
# B3 toggles the record-consistency term relative to the full model. If the full model has lambda_rec>0 the
# ablation sets it to 0 (same-record pairs kept in the sampler); if it is 0 the ablation switches it ON with:
REC_ON_LAMBDA = 0.5
REC_ON_PAIR_FRAC = 0.25

# Contrastive variants: "full" plus the B ablations. Each changes one thing relative to "full".
VARIANTS = {
    "full": dict(loss_mode="graded", input="v2stack"),
    "B1_uniform_pos": dict(loss_mode="uniform", input="v2stack"),      # equal weight for J >= min_jacc
    "B2_exact_match": dict(loss_mode="exact", input="v2stack"),        # positives only for identical label sets
    "B3_record_toggle": dict(loss_mode="graded", input="v2stack", record_toggle=True),
    "B4_no_masks": dict(loss_mode="graded", input="waves_only"),       # P/QRS/T waves without presence channels
    "B5_timing_crop": dict(loss_mode="graded", input="timing_crop"),   # native-spacing QRS-centred 12-lead crop
    "B6_durations": dict(loss_mode="graded", input="v2stack_dur"),     # structured input + measured intervals
    # G3 (round 2): encoder ablation (Tab. A.1) trained with exactly the full model's pipeline and epoch budget;
    # only the sequence module changes (architectures from run_encoder_ablations.FocusedEncoderAblation).
    "enc_conv_only": dict(loss_mode="graded", input="v2stack", arch="conv_only"),
    "enc_conv_lstm": dict(loss_mode="graded", input="v2stack", arch="conv_lstm"),
    "enc_conv_transformer": dict(loss_mode="graded", input="v2stack", arch="conv_transformer"),
}
ABLATIONS = [v for v in VARIANTS if v != "full" and "arch" not in VARIANTS[v]]     # B1-B6
# Round 3 contrastive variants: kept out of VARIANTS so the round-1/2 scheduler and aggregators are unchanged.
R3_VARIANTS = {
    "B7_timing_beat": dict(loss_mode="graded", input="timing_beat"),         # B5 crop restricted to the current beat
    "B8_timing_beat_rr": dict(loss_mode="graded", input="timing_beat_rr"),   # B7 + RR intervals (B6 aux pathway)
}
# Round 4 (X1): P/T-component ablations of the structured input. The named components' waveform AND presence
# channels are set to zero for every beat (training after augmentation, reference and query).
R4_VARIANTS = {
    "X1a_noP": dict(loss_mode="graded", input="v2stack_noP"),
    "X1b_noT": dict(loss_mode="graded", input="v2stack_noT"),
    "X1c_qrs_only": dict(loss_mode="graded", input="v2stack_qrs_only"),
}
ENC_ABLATIONS = [v for v in VARIANTS if "arch" in VARIANTS[v]]                     # G3

# G1 (round 2): superclass ensemble on several seeds. Training uses train_embedder_ensemble.py with the published
# args.json, changing only the seed (and switching off its during-training evaluation, which only picked best.pt).
# Seed 0 IS the published run (all 20 epochs per class are saved), so only the other seeds are trained.
PUB_ENS_ARGS = PUB_ENS_ROOT / "args.json"
ENS_TRAIN_SCRIPT = REPO_ROOT / "train_embedder_ensemble.py"
ENS_NEW_SEEDS = [s for s in SEEDS if s != 0]

# G4 (round 3): unsupervised SimCLR encoder on several seeds. Training uses train_embedder_unsup_simclr_eval.py with
# the published args.json, changing only the seed; the epoch is chosen on fold 9 with the seed-0 reference (see
# unsup_seeds.py). Seed 0 IS the published run (all 10 epochs saved): re-selected, not retrained.
PUB_UNSUP_ROOT = PUB_UNSUP_CKPT.parent
PUB_UNSUP_ARGS = PUB_UNSUP_ROOT / "args.json"
UNSUP_TRAIN_SCRIPT = REPO_ROOT / "train_embedder_unsup_simclr_eval.py"

# C3 (round 2): non-inferiority margins (retrieval − classifier must stay above −margin)
NONINF_MARGIN = {"auc": 0.005, "f1": 0.010}

# B5 crop around the QRS centre at 500 Hz (500 ms before, 900 ms after)
CROP_PRE = 250
CROP_POST = 450
FS = 500

# A2 probes on frozen features
PROBE_LR = 1e-3
PROBE_WD = 1e-4
PROBE_BATCH = 4096
PROBE_MAX_EPOCHS = 40
PROBE_PATIENCE = 6

# Statistics
N_BOOT = 5000
N_BOOT_INTERIM = 1000     # used while jobs are still running, so the summary refresh stays fast
BOOT_SEED = 20261119

SMOKE_RECORDS = {"train": 800, "val": 150, "test": 150, "external": 120}   # records kept per split in smoke mode
SMOKE_MAX_STEPS = 20
if SMOKE:
    SEEDS = [0]
    ENS_NEW_SEEDS = [1]
    MAX_REF_BEATS = 5000
    N_BOOT = 50
    N_BOOT_INTERIM = 20
    PROBE_MAX_EPOCHS = 2
    NUM_WORKERS = 2
