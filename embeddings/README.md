# Embeddings (not shipped)

Beat embeddings are fully determined by a released checkpoint and the derived beat arrays, and take several GB
(PTB-XL: 249 661 beats × 128 float32 ≈ 128 MB per encoder; Chapman: 564 156 beats ≈ 289 MB per encoder; the
five-class ensemble needs five of each). They are therefore not distributed. The evaluation scripts in `../code/`
(`eval_faiss_hnsw*.py`, `eval_external_two_protocols.py`) compute them from the checkpoints in eval mode with a
fixed beat order before indexing (see `../code/README.md`, step 6).

Split membership for PTB-XL follows `strat_fold` in `ptbxl_database.csv` (folds 1–8 train/reference, 9 validation,
10 test); the 150 000-beat retrieval reference is `numpy.random.default_rng(0).choice(train_beats, 150000,
replace=False)`, sorted.
