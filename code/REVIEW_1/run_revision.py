"""Entry point for the analyses added in the revision. Run from `code/`:

  python -m REVIEW_1.run_revision timing-window --seed 0        # contrastive model on the timing-preserving window
  python -m REVIEW_1.run_revision structured --seed 0           # contrastive model on the structured P/QRS/T input
  python -m REVIEW_1.run_revision classifier --seed 0 [--input timing_crop]   # matched classifier (published recipe)
  python -m REVIEW_1.run_revision xresnet-prep                  # PTB-XL 100 Hz records -> cache (needs records100/)
  python -m REVIEW_1.run_revision xresnet --seed 0              # xresnet1d101 (PTB-XL benchmark protocol) + readouts
  python -m REVIEW_1.run_revision compare --a RUN_A_s0 RUN_A_s1 --b RUN_B_s0 RUN_B_s1 \
         [--ro-a knn] [--ro-b head] [--n-boot 5000]             # paired patient-level bootstrap on fold 10
  python -m REVIEW_1.run_revision delong --a PRED_A.npz --b PRED_B.npz   # per-class paired DeLong on fold 10

Training/evaluation outputs go to REVIEW_1/work/runs/<run>/ (checkpoints) and REVIEW_1/outputs/runs/<run>/
(predictions/*.npz with fold-10 record scores, labels and fold-9 thresholds; metrics.json).
Every run uses folds 1-8 for training, fold 9 for checkpoint and threshold selection and fold 10 for testing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from REVIEW_1 import config as C  # noqa: E402
from REVIEW_1.common import LOG, get_device, load_predictions, ptb, setup_logging  # noqa: E402

RUNS_OUT = C.OUT_ROOT / "runs"
RUNS_WORK = C.WORK_ROOT / "runs"


def _contrastive(variant: str, seed: int, run: str) -> None:
    from REVIEW_1.evaluate import eval_encoder
    from REVIEW_1.inputs import get_spec
    from REVIEW_1.models import load_run_checkpoint
    from REVIEW_1.train import train_contrastive
    device = get_device()
    best = train_contrastive(RUNS_WORK / run, variant, seed)
    m, ck = load_run_checkpoint(best, device)
    eval_encoder(run, m, get_spec(ck["input"]), RUNS_OUT / run, device, probes=False, seed=seed)


def _classifier(seed: int, input_name: str) -> None:
    from REVIEW_1.evaluate import eval_classifier
    from REVIEW_1.inputs import get_spec
    from REVIEW_1.models import load_run_checkpoint
    from REVIEW_1.train import train_classifier
    device = get_device()
    run = f"cls_{input_name}_s{seed}"
    best = train_classifier(RUNS_WORK / run, seed, input_name=input_name)
    m, ck = load_run_checkpoint(best, device)
    eval_classifier(run, m, RUNS_OUT / run, device, seed=seed, spec=get_spec(ck["input"]))


def _preds(run_dirs, readout):
    out = {}
    for i, d in enumerate(run_dirs):
        p = Path(d)
        f = p if p.suffix == ".npz" else (p / "predictions" / f"{readout}.npz" if (p / "predictions").exists()
                                          else RUNS_OUT / d / "predictions" / f"{readout}.npz")
        out[i] = load_predictions(f)
    return out


def _compare(a, b, ro_a, ro_b, n_boot) -> None:
    from REVIEW_1.stats import paired_bootstrap
    methods = {"A": _preds(a, ro_a), "B": _preds(b, ro_b)}
    rec_ids = np.asarray(methods["A"][0]["test_rec_ids"])
    per_m, cmp_df = paired_bootstrap(methods, [("A", "B")], ptb().patients(rec_ids), rec_ids, n_boot, C.BOOT_SEED)
    pd.set_option("display.width", 200)
    print(per_m[["method", "n_seeds", "auc_mean", "auc_sd_seeds", "auc_ci_lo", "auc_ci_hi", "f1_mean", "f1_ci_lo", "f1_ci_hi"]])
    r = cmp_df.iloc[0]
    for met in ("auc", "f1"):
        print(f"A − B {met}: {r[f'd_{met}']:+.4f} (95% CI {r[f'd_{met}_ci_lo']:+.4f} to {r[f'd_{met}_ci_hi']:+.4f}); "
              f"seeds > 0: {int(r[f'd_{met}_seeds_positive'])}/{int(r['n_seeds'])}")


def _delong(a, b) -> None:
    from REVIEW_1.stats import delong_paired
    pa, pb = load_predictions(Path(a)), load_predictions(Path(b))
    ids = np.asarray(pa["test_rec_ids"])
    pos = {int(r): i for i, r in enumerate(np.asarray(pb["test_rec_ids"]))}
    sel = np.asarray([pos[int(r)] for r in ids])
    y = np.asarray(pa["test_rec_y"])
    sa, sb = np.asarray(pa["test_rec_scores"]), np.asarray(pb["test_rec_scores"])[sel]
    for k, t in enumerate(pa["tags"]):
        d, z, p = delong_paired(y[:, k], sa[:, k], sb[:, k])
        print(f"{t}: ΔAUROC {d:+.4f}  z {z:+.2f}  p {p:.3g}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["timing-window", "structured", "classifier", "xresnet-prep", "xresnet", "compare", "delong"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input", default="v2stack", choices=["v2stack", "timing_crop"])
    ap.add_argument("--a", nargs="+")
    ap.add_argument("--b", nargs="+")
    ap.add_argument("--ro-a", default="knn")
    ap.add_argument("--ro-b", default="knn")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    a = ap.parse_args()
    setup_logging(C.OUT_ROOT / "logs" / f"run_revision_{a.cmd}.log")
    if a.cmd == "timing-window":
        _contrastive("B5_timing_crop", a.seed, f"timing_window_s{a.seed}")
    elif a.cmd == "structured":
        _contrastive("full", a.seed, f"structured_s{a.seed}")
    elif a.cmd == "classifier":
        _classifier(a.seed, a.input)
    elif a.cmd == "xresnet-prep":
        from REVIEW_1.r4_xresnet import prepare_data
        prepare_data()
    elif a.cmd == "xresnet":
        from REVIEW_1.r4_xresnet import train_and_eval
        run = f"xresnet1d101_s{a.seed}"
        train_and_eval(a.seed, RUNS_WORK / run, RUNS_OUT / run, get_device())
    elif a.cmd == "compare":
        _compare(a.a, a.b, a.ro_a, a.ro_b, a.n_boot)
    elif a.cmd == "delong":
        _delong(a.a[0], a.b[0])
    LOG.info("done: %s", a.cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
