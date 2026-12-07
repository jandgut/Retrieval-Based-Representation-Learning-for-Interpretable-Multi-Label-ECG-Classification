# Annotations

## Cardiologist beat annotations (reader pilot, Table 4 / Appendix)

One cardiologist labelled every beat of 100 PTB-XL fold-10 records (10-s, 12-lead plots, beats in temporal order)
with PTB-XL diagnostic superclasses. Reader identity and sheet metadata are not included.

`cardiologist_beat_annotations.csv` — one row per annotated beat (1269 rows, 100 records):

| column | meaning |
|---|---|
| `ecg_id` | PTB-XL `ecg_id` as entered in the annotation sheet (used by the analysis code and by `clinical_validation_results.npz`) |
| `ecg_id_shown` | PTB-XL `ecg_id` of the record that was plotted for the reader (from `reader_selection_manifest.csv`); equals `ecg_id` except for one record, see note |
| `beat_index` | 1-based position of the beat within the record, in temporal order |
| `label` | label as given by the reader: superclasses joined by ` + ` (e.g. `HYP + STTC`), or `ventricular arrhythmia` / `supraventricular arrhythmia` (free text, translated to English) |
| `CD`, `HYP`, `MI`, `NORM`, `STTC` | multi-hot superclass labels parsed from `label` |
| `arrhythmia` | 1 if the beat was marked as an arrhythmic beat instead of a superclass (19 beats; excluded from beat-level metrics) |
| `used_in_beat_level_analysis` | 1 if the beat was paired with an automatically extracted beat (the first min(annotated, extracted) beats of each record; 1264 beats) |

Counts: 100 records, 1269 beat annotations (1250 with superclass labels, 19 arrhythmia), 6–25 beats per record
(median 12).

`cardiologist_beat_annotations_wide.csv` — the same labels in the layout read by `clinical_validation.py`
(one row per record: `ecg_id`, then beats 1…25).

`reader_selection_manifest.csv` — the 100 fold-10 records and the bucket each was drawn from (10 per single
superclass + 50 random multi-label; `plot_ptbxl_testset_fullsignals.py`, seed 0) with the PTB-XL reference labels.

`clinical_validation_results.npz` — arrays behind the reader-pilot numbers (record/beat scores of the published
supervised model, fold-9 thresholds, doctor and PTB-XL multi-hot labels per record and per beat, ecg ids).

**Note (record 20369).** The sheet row for the `only_HYP` record 20369 was entered as `10369` (13 beats, all HYP).
10369 is not in the selection manifest (it is a fold-2 NORM record), whereas 20369 is the plotted record. The
published analysis (and the shipped npz) used id 10369 as entered, i.e. the reader's labels for this record were
compared with model scores of record 10369 (10 beats paired). `ecg_id_shown` gives the corrected id.

## Chapman → PTB-XL superclass crosswalk (`chapman_mapping/`)

`crosswalk.csv` (every SNOMED-CT code with its role and record counts), `counts.csv` (records per superclass at each
stage) and `mapping_rules.md` (rules as implemented in `code/preprocess_external_chapman_georgia.py`).
