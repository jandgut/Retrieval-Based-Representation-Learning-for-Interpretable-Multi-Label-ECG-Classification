# Reproducibility package — Retrieval-Based Representation Learning for Interpretable Multi-Label ECG Classification

Anonymised for review. The package contains:

- the code of the published pipeline, including the statistical comparisons (patient-level bootstrap, DeLong), the timing-preserving window and the xresnet1d101 benchmark model;
- the four published models and the delineator;
- their training configurations;
- the cardiologist beat annotations of the reader pilot;
- the Chapman label crosswalk.

Raw ECG data are not redistributed (see *Data availability*).

## Contents (≈380 MB)

| folder | size | what |
|---|---|---|
| `code/` | 0.8 MB | Preprocessing (windowing, U-Net delineation, beat extraction), training, HNSW retrieval, evaluation, Chapman protocols, coherence analysis, reader-pilot evaluation, and in `code/REVIEW_1/` the statistics (paired patient-level bootstrap, DeLong), the timing-preserving window and xresnet1d101. Step-by-step guide: `code/README.md` |
| `checkpoints/published/` | 340 MB | The four published models: supervised retrieval encoder, matched classifier, unsupervised SimCLR encoder and five-class superclass ensemble (one encoder per class, epoch chosen on fold 9; `selection.csv`), each with its `args.json` |
| `checkpoints/delineator/` | 35 MB | U-Net 3+ P/QRS/T delineator used to build the beat datasets |
| `checkpoints/MANIFEST.csv` | | Role, size and SHA-256 of every file in `checkpoints/` |
| `configs/` | 40 KB | `published/<run>/args.json`, the exact training arguments |
| `annotations/` | 156 KB | 1269 cardiologist beat annotations (100 PTB-XL fold-10 records), the reader-selection manifest, the reader-pilot arrays and the Chapman SNOMED-CT → superclass crosswalk. See `annotations/README.md` |
| `embeddings/` | — | Empty; the embeddings are computed by the evaluation scripts (see `embeddings/README.md`) |
| `LICENSE` | | GNU General Public License v3.0 |
| `environment/` | 16 KB | `requirements-lock.txt` (`pip freeze`), `requirements.txt` and `VERSIONS.md` (Python 3.14.4, torch 2.9.1, CUDA 12.8) |

Checkpoints contain weights only: `{"model_state": ..., "model_kwargs": ...}` for the encoders (`model_kwargs` = the architecture settings the evaluation scripts need to rebuild the network), `{"model_state": ...}` for the matched classifier (architecture in its `args.json`), and a plain state dict for the delineator. No optimiser state or training metadata is included.

- Load them with `torch.load(path, weights_only=True)`, or through the evaluation scripts in `code/`.
- They store no paths; in the `args.json` files the absolute data path is replaced by `<DATA_ROOT>/…`.

## How to reproduce

1. Create the environment: `pip install -r environment/requirements-lock.txt` (Python 3.14; details in `environment/VERSIONS.md`).
2. Download PTB-XL 1.0.3 from PhysioNet and set `ECG_DATA_ROOT` (`code/README.md`, step 1).
3. Build the beat datasets in `code/` (steps 2–3):
   - `python prepare_dataset.py`
   - `python refine_into_samplewise_dataset.py --prefix datasets/ptbxl_ecg_windows_1536_500hz_12lead`
   
   For the external evaluation, also run `preprocess_external_chapman_georgia.py` (step 4); it downloads Chapman.
4. Evaluate the released checkpoints with the scripts listed in `code/README.md`, step 6; the statistical comparisons and additional models are in step 7.
5. Optionally, retrain any model with the commands in `code/README.md` (step 5) and the arguments in `configs/`.

## Data availability

* PTB-XL 1.0.3 — https://physionet.org/content/ptb-xl/1.0.3/ (CC BY 4.0).
* Chapman–Shaoxing / Ningbo 12-lead ECG database ("ecg-arrhythmia" 1.0.0) — https://physionet.org/content/ecg-arrhythmia/1.0.0/ (CC BY 4.0).

Both datasets are public. The multi-GB raw signals and the derived beat arrays (≈23 GB for PTB-XL) are therefore not included; the code rebuilds them. The cardiologist annotations refer to PTB-XL records by `ecg_id` only.

## Not included

* Per-epoch checkpoints. Only the selected checkpoint of every published model is shipped (all selected on fold 9).
* Beat embeddings. They are computed by the evaluation scripts; see `embeddings/README.md`.

## Licence

The code, model weights and annotations are released under the GNU General Public License v3.0 (`LICENSE`).
