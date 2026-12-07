# Code: retrieval-based representation learning for multi-label ECG classification

All commands are run from this `code/` folder. Paths are relative to it unless stated otherwise.
Released checkpoints live in `../checkpoints/`, run configurations in `../configs/`, the reader-pilot annotations
and the Chapman label crosswalk in `../annotations/`.

## 0. Environment

Python 3.14, PyTorch 2.9.1 (CUDA 12.8 build), faiss-cpu 1.13.2. Exact versions: `../environment/VERSIONS.md`;
full lock file (`pip freeze` of the environment used to evaluate the released checkpoints):
`../environment/requirements-lock.txt`.

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r ../environment/requirements-lock.txt        # exact; or ../environment/requirements.txt (direct deps)
```

The published models were trained under Python 3.10 with numpy 2.2.6/scipy 1.15.3
(see the header of `../environment/requirements.txt`); evaluation of those checkpoints used
the environment above. A CUDA GPU (12 GB is enough) is needed for training and strongly recommended for evaluation.

### Paths (environment variables)

| variable | default | meaning |
|---|---|---|
| `ECG_DATA_ROOT` | `code/data` | folder in which the PhysioNet downloads were made (contains `physionet.org/files/...`) |
| `PTBXL_DIR` | `$ECG_DATA_ROOT/physionet.org/files/ptb-xl/1.0.3` | PTB-XL root |
| `CHAPMAN_RAW_ROOT` | `$ECG_DATA_ROOT` | raw-root given to `preprocess_external_chapman_georgia.py` |
| `ECG_UNET_CKPT` | `../checkpoints/delineator/unet_segmentation_model_acc-89.39.pt` | U-Net delineator |
| `ECG_ANNOTATIONS_DIR` | `../annotations` | reader-pilot files |
| `ECG_PUB_CKPT_ROOT` | `../checkpoints/published` | released checkpoints read by `REVIEW_1/` |
| `PTBXL_ZIP_DIR` | `$ECG_DATA_ROOT` | optional: folder with the PhysioNet `ptbxl.zip`, used by `xresnet-prep` only if `records100/` is missing |

Derived beat arrays are written to `code/datasets/` (PTB-XL, ≈23 GB) and `code/datasets_external/` (Chapman).

## 1. Download the data (PhysioNet, open access)

```bash
export ECG_DATA_ROOT=$PWD/data && mkdir -p "$ECG_DATA_ROOT" && cd "$ECG_DATA_ROOT"
# PTB-XL 1.0.3 (≈3 GB)
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
# Chapman–Shaoxing / Ningbo "ecg-arrhythmia" 1.0.0 is downloaded automatically by step 4
# (https://physionet.org/static/published-projects/ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip)
cd -
```

## 2. PTB-XL: windowing + U-Net delineation (`prepare_dataset.py`)

Cuts every 500 Hz record into non-overlapping 1536-sample 12-lead windows, runs the U-Net 3+ delineator
(`segmentation/`, weights `../checkpoints/delineator/unet_segmentation_model_acc-89.39.pt`) and stores the
per-sample P/QRS/T predictions, labels (PTB-XL diagnostic superclasses) and record ids.

```bash
python prepare_dataset.py            # -> datasets/ptbxl_ecg_windows_1536_500hz_12lead_*.npy
```

## 3. Beat extraction (`refine_into_samplewise_dataset.py`)

QRS-anchored beats with P / QRS / T segments resampled to 256 samples each, plus presence masks
(6 channels × 12 leads × 256). The published arrays used the defaults
(`p_id=3, qrs_id=1, t_id=2, max_pre=250, max_post=600, p 10–200, QRS 20–120, T 20–400 samples, P and T optional`).

```bash
python refine_into_samplewise_dataset.py --prefix datasets/ptbxl_ecg_windows_1536_500hz_12lead
#  -> datasets/ptbxl_ecg_windows_1536_500hz_12lead_v2stack_{X,y,ecg_id,tags,present_bits,...}.npy
```

Expected: 21 799 records, 249 661 beats (train folds 1–8: 199 409, fold 9: 25 054, fold 10: 25 198).

## 4. Chapman (external test set)

```bash
python preprocess_external_chapman_georgia.py --raw-root "$ECG_DATA_ROOT" --out-dir datasets_external \
    --saved-model-path ../checkpoints/delineator/unet_segmentation_model_acc-89.39.pt \
    --ptb-tags-path datasets/ptbxl_ecg_windows_1536_500hz_12lead_tags.npy --datasets chapman
```

The SNOMED-CT → superclass crosswalk applied by this script is documented in `../annotations/chapman_mapping/`.
Expected: 25 123 mapped records, 24 895 with ≥1 beat, 564 156 beats.

## 5. Training (published configurations)

The exact arguments of every published run are in `../configs/published/<run>/args.json`
(keys map 1:1 to the `--kebab-case` flags; `<DATA_ROOT>` stands for `$ECG_DATA_ROOT`). Shared arguments:

```bash
D="--refined-prefix datasets/ptbxl_ecg_windows_1536_500hz_12lead_v2stack \
   --ptbxl-database-csv $ECG_DATA_ROOT/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv"
M="--model v3 --emb-dim 128 --conv-widths 128,192,256 --lstm-hidden 192 --lstm-layers 2 --p-drop 0.15"
```

| model (manuscript) | command | released checkpoint |
|---|---|---|
| supervised retrieval (graded multi-label SupCon) | `python train_embedder_supcon.py $D $M --out-dir runs/sup --epochs 30 --batch-size 320 --tags-per-batch 5 --samples-per-tag 64 --lr 2e-4 --wd 0.01 --temperature 0.1 --pos-p 2.0 --min-jacc 0.1 --lambda-rec 0 --record-pair-frac 0 --warmup-epochs 2 --min-lr-ratio 0.05 --always-include-tag HYP --norm-cap-frac 0.35 --num-workers 2 --seed 0 --eval-every 1 --eval-max-train-beats 150000 --eval-score-key val_f1_macro` | `published/v3-aug-diff_test_0.7322` |
| matched classifier | `python train_v3_classifier_baseline.py $D --out-dir runs/cls --epochs 10 --batch-size 1024 --lr 2e-4 --wd 0.01 --model-widths 128,192,256 --lstm-hidden 192 --lstm-layers 2 --p-drop 0.15 --tags-per-batch 3 --samples-per-tag 32 --always-include-tag HYP --norm-cap-frac 0.35 --warmup-epochs 2 --min-lr-ratio 0.05 --agg mean --num-workers 2 --seed 0 --copy-x` | `published/v3_classifier_baseline` |
| unsupervised (SimCLR) | `python train_embedder_unsup_simclr_eval.py $D $M --out-dir runs/unsup --epochs 10 --batch-size 256 --lr 2e-4 --wd 0.01 --temperature 0.1 --proj-hidden-dim 256 --proj-dim 128 --warmup-epochs 2 --min-lr-ratio 0.05 --num-workers 2 --seed 0` (+ the `eval_*` keys of args.json) | `published/embedder_unsup_simclr_v2` |
| superclass ensemble (one encoder per class) | `for T in CD HYP MI NORM STTC; do python train_embedder_ensemble.py $D $M --out-dir runs/ens --target-class $T --epochs 20 --batch-size 512 --pos-frac 0.5 --lr 2e-4 --wd 0.01 --temperature 0.1 --lambda-rec 0 --record-pair-frac 0.25 --warmup-epochs 2 --min-lr-ratio 0.05 --num-workers 0 --seed 0 --eval-every 1 --eval-max-train-beats 150000 --eval-score-key val_f1; done` | `published/embedder_ensemble_supcon_best/<TAG>/fold9_selected.pt` |

Notes. Every released checkpoint was selected on fold 9 (validation); fold 10 is used only for testing. For the supervised
and unsupervised encoders and the matched classifier this is the training-time `best.pt` (selection key `val_f1_macro` /
`val_f1_macro_valid`, i.e. fold-9 macro F1). For the ensemble, the epoch of each
class encoder is the one with the highest fold-9 F1 among the 20 saved epochs (`../checkpoints/published/embedder_ensemble_supcon_best/selection.csv`);
the `eval_score_key` recorded in the original run's `args.json` governed only that run's own `best.pt`, which is not used.
Training with `--eval-score-key val_f1` applies the fold-9 rule directly.

## 6. Retrieval and evaluation

Embedding, HNSW indexing, kNN voting (k = 75, τ = 0.1), record aggregation, fold-9 threshold selection and metrics
are done by the evaluation scripts:

* Supervised encoder:
  `python eval_faiss_hnsw.py $D --checkpoints ../checkpoints/published/v3-aug-diff_test_0.7322/best.pt --arch v3 --out-dir runs/eval_sup --k 75 --softmax-temp 0.1 --weight-mode softmax --agg mean`
* Unsupervised encoder and ensemble: `eval_faiss_hnsw_unsup.py`, and
  `eval_faiss_hnsw_ensemble.py --ckpt-root ../checkpoints/published/embedder_ensemble_supcon_best --ckpt-name fold9_selected.pt`.
* Chapman protocols P1/P2: `eval_external_two_protocols.py`.
* Neighbourhood coherence: `retrieval_coherence_test.py` (example in its docstring).
* Reader pilot: `clinical_validation.py` (needs `../annotations/`).

Beat embeddings are computed by these scripts from the checkpoints (eval mode, fixed beat order); they are not
shipped (see `../embeddings/README.md`).

## 7. Statistics and additional analyses (`REVIEW_1/`)

The package `REVIEW_1/` contains the code behind the statistical comparisons and the additional models of the
revision. It reuses the data arrays built in steps 2–3 and writes checkpoints to `REVIEW_1/work/runs/<run>/` and
fold-10 predictions (`predictions/*.npz`: record scores, labels, fold-9 thresholds) to `REVIEW_1/outputs/runs/<run>/`.

```bash
python -m REVIEW_1.run_revision timing-window --seed 0            # contrastive model on the timing-preserving window
python -m REVIEW_1.run_revision structured --seed 0               # contrastive model on the structured P/QRS/T input
python -m REVIEW_1.run_revision classifier --seed 0 [--input timing_crop]   # matched classifier, published recipe
python -m REVIEW_1.run_revision xresnet-prep                      # PTB-XL 100 Hz records -> cache
python -m REVIEW_1.run_revision xresnet --seed 0                  # xresnet1d101, PTB-XL benchmark protocol, three readouts
python -m REVIEW_1.run_revision compare --a structured_s0 structured_s1 --b cls_v2stack_s0 cls_v2stack_s1 \
       --ro-a knn --ro-b head                                     # paired patient-level bootstrap (5000), seed-averaged
python -m REVIEW_1.run_revision delong --a A.npz --b B.npz        # per-class paired DeLong test
```

| module | content |
|---|---|
| `stats.py` | paired patient-level bootstrap (all records of a patient resampled together, identical resamples for every method, seed-averaged within each replicate), weighted AUROC/F1, DeLong (paired), stratified bootstrap |
| `inputs.py` | input representations: structured P/QRS/T tensor, the timing-preserving window (`timing_crop`: 12 × 2 × 700, a native-spacing 500 Hz window around the QRS plus an in-window mask, no P/T delineation), P/T component ablations, presence-channel ablation |
| `train.py`, `losses.py`, `models.py` | contrastive (graded multi-label SupCon) and classifier training with the published configurations |
| `evaluate.py`, `common.py` | embedding, HNSW kNN readout (k = 75, τ = 0.1, 150 000-beat reference), record aggregation, fold-9 thresholds, metrics, frozen-feature probes |
| `r4_xresnet.py` | xresnet1d101 (Strodthoff et al. 2021) re-implemented in PyTorch with the benchmark protocol; readouts: own head, kNN over pooled features with training records as references, linear head |
| `config.py` | paths (environment variables below) and protocol constants |
| `run_revision.py` | command-line entry point (above) |

`xresnet-prep` reads `records100/` from `$PTBXL_DIR` (part of the PhysioNet download). Set `REVIEW1_SMOKE=1` for a quick
run on small subsets (one short epoch) to check the installation.

## File map

| file | role |
|---|---|
| `prepare_dataset.py` | PTB-XL windowing + U-Net delineation |
| `segmentation/` | U-Net 3+ delineator (model definition, layers, post-processing) |
| `refine_into_samplewise_dataset.py` | beat extraction / P-QRS-T stacking |
| `preprocess_external_chapman_georgia.py` | Chapman download, label crosswalk, windowing, delineation, beats |
| `utils/embedding_model.py`, `utils/augmentations.py` | encoder (`ECGConvBiLSTMEmbedderV3`) and two-view augmentation |
| `train_embedder_supcon.py` | supervised graded multi-label contrastive training |
| `train_v3_classifier_baseline.py` | matched end-to-end classifier |
| `train_embedder_ensemble.py` | per-superclass contrastive encoders |
| `train_embedder_unsup_simclr_eval.py` | unsupervised SimCLR encoder |
| `eval_faiss_hnsw*.py` | HNSW retrieval, kNN voting, record aggregation, fold-9 thresholds, metrics |
| `eval_external_two_protocols.py` | Chapman protocols P1/P2 |
| `retrieval_coherence_test.py` | neighbourhood coherence |
| `clinical_validation.py`, `plot_ptbxl_testset_fullsignals.py` | reader pilot: selection/plots and evaluation |
| `run_encoder_ablations.py` | encoder-architecture ablation |
| `REVIEW_1/` | statistics (bootstrap, DeLong), timing-preserving window, xresnet1d101, additional training/evaluation; see section 7 |
