#!/usr/bin/env python3
import os
import ast
import re
import textwrap
import argparse
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import wfdb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------
TARGET_ONLY_CLASSES = ["NORM", "STTC", "HYP", "CD", "MI"]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEFT_COL_LEADS = [0, 1, 2, 3, 4, 5]
RIGHT_COL_LEADS = [6, 7, 8, 9, 10, 11]


# ---------------------------------------------------------
# PTB-XL metadata helpers
# ---------------------------------------------------------
def load_ptbxl_metadata(ptb_path: str) -> pd.DataFrame:
    y = pd.read_csv(os.path.join(ptb_path, "ptbxl_database.csv"), index_col="ecg_id")
    y["scp_codes"] = y["scp_codes"].apply(ast.literal_eval)
    return y


def load_diag_agg(ptb_path: str) -> pd.DataFrame:
    agg = pd.read_csv(os.path.join(ptb_path, "scp_statements.csv"), index_col=0)
    return agg[agg["diagnostic"] == 1]


def add_diagnostic_superclass(y: pd.DataFrame, agg_df: pd.DataFrame) -> pd.DataFrame:
    def aggregate_diagnostic(scp_codes: dict) -> List[str]:
        classes = []
        for code in scp_codes.keys():
            if code in agg_df.index:
                classes.append(agg_df.loc[code, "diagnostic_class"])
        return sorted(set(classes))

    y = y.copy()
    y["diagnostic_superclass"] = y["scp_codes"].apply(aggregate_diagnostic)
    return y


def get_test_split_df(ptb_path: str) -> pd.DataFrame:
    y = load_ptbxl_metadata(ptb_path)
    agg_df = load_diag_agg(ptb_path)
    y = add_diagnostic_superclass(y, agg_df)

    y = y.reset_index()
    y["diagnostic_superclass"] = y["diagnostic_superclass"].apply(
        lambda x: x if isinstance(x, list) else []
    )

    test_df = y[y["strat_fold"] == 10].copy()
    test_df = test_df.sort_values("ecg_id").reset_index(drop=True)
    return test_df


# ---------------------------------------------------------
# Selection helpers
# ---------------------------------------------------------
def label_names(labels: List[str]) -> str:
    return ", ".join(labels) if labels else "none"


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_")


def is_only_class(labels: List[str], cls: str) -> bool:
    return len(labels) == 1 and labels[0] == cls


def is_multilabel(labels: List[str]) -> bool:
    return len(labels) >= 2


def parse_ids_file(path: str) -> List[int]:
    text = Path(path).read_text(encoding="utf-8")
    toks = re.split(r"[\s,;]+", text.strip())
    ids = []
    for t in toks:
        if not t:
            continue
        ids.append(int(t))
    return ids


def select_records_structured(
    test_df: pd.DataFrame,
    rng: np.random.Generator,
    n_only_per_class: int = 10,
    n_multilabel: int = 50,
) -> pd.DataFrame:
    rows = []
    used_ids = set()

    for cls in TARGET_ONLY_CLASSES:
        cand = test_df[
            test_df["diagnostic_superclass"].apply(lambda x: is_only_class(x, cls))
        ].copy()

        if len(cand) < n_only_per_class:
            raise RuntimeError(
                f"Not enough test-split signals for only-{cls}. "
                f"Needed {n_only_per_class}, found {len(cand)}."
            )

        cand_ids = cand["ecg_id"].to_numpy(dtype=np.int64)
        selected_ids = rng.choice(cand_ids, size=n_only_per_class, replace=False)
        selected_ids = np.sort(selected_ids.astype(np.int64))

        bucket = f"only_{cls}"
        sel = cand[cand["ecg_id"].isin(selected_ids)].copy()
        sel["bucket"] = bucket
        sel = sel.sort_values("ecg_id")
        rows.append(sel)

        used_ids.update(map(int, selected_ids))

    multi_cand = test_df[
        test_df["diagnostic_superclass"].apply(is_multilabel)
    ].copy()

    multi_cand = multi_cand[~multi_cand["ecg_id"].isin(list(used_ids))].copy()

    if len(multi_cand) < n_multilabel:
        raise RuntimeError(
            f"Not enough eligible multi-label test-split signals. "
            f"Needed {n_multilabel}, found {len(multi_cand)}."
        )

    multi_ids = multi_cand["ecg_id"].to_numpy(dtype=np.int64)
    selected_multi_ids = rng.choice(multi_ids, size=n_multilabel, replace=False)
    selected_multi_ids = np.sort(selected_multi_ids.astype(np.int64))

    multi_sel = multi_cand[multi_cand["ecg_id"].isin(selected_multi_ids)].copy()
    multi_sel["bucket"] = "multilabel_random"
    multi_sel = multi_sel.sort_values("ecg_id")
    rows.append(multi_sel)

    out = pd.concat(rows, axis=0, ignore_index=True)

    bucket_order = [f"only_{c}" for c in TARGET_ONLY_CLASSES] + ["multilabel_random"]
    out["bucket"] = pd.Categorical(out["bucket"], categories=bucket_order, ordered=True)
    out = out.sort_values(["bucket", "ecg_id"]).reset_index(drop=True)

    return out


def select_records_by_exact_ids(test_df: pd.DataFrame, ecg_ids: List[int]) -> pd.DataFrame:
    ecg_ids = [int(x) for x in ecg_ids]
    have = set(test_df["ecg_id"].astype(int).tolist())

    missing = [eid for eid in ecg_ids if eid not in have]
    if missing:
        raise RuntimeError(
            f"The following ecg_id values are not present in the PTB-XL test split: {missing}"
        )

    order_map = {int(eid): i for i, eid in enumerate(ecg_ids)}
    sel = test_df[test_df["ecg_id"].isin(ecg_ids)].copy()
    sel["bucket"] = "provided_ids"
    sel["order_idx"] = sel["ecg_id"].map(order_map)
    sel = sel.sort_values("order_idx").drop(columns=["order_idx"]).reset_index(drop=True)
    return sel


# ---------------------------------------------------------
# ECG plotting helpers
# ---------------------------------------------------------
def draw_ecg_paper(ax, width_mm, height_mm, major_step_mm=5.0, dot_step_mm=1.0):
    bg = "#fffdfd"
    major = "#d98989"
    dots = "#d98989"

    ax.set_facecolor(bg)

    for x in np.arange(0, width_mm + 1e-6, major_step_mm):
        ax.plot([x, x], [0, height_mm], color=major, lw=0.9, alpha=0.85, zorder=0)
    for y in np.arange(0, height_mm + 1e-6, major_step_mm):
        ax.plot([0, width_mm], [y, y], color=major, lw=0.9, alpha=0.85, zorder=0)

    xs = np.arange(0, width_mm + 1e-6, dot_step_mm)
    ys = np.arange(0, height_mm + 1e-6, dot_step_mm)
    X, Y = np.meshgrid(xs, ys)

    mask = ((np.mod(X, major_step_mm) != 0) & (np.mod(Y, major_step_mm) != 0))

    ax.scatter(
        X[mask],
        Y[mask],
        s=2.0,
        c=dots,
        alpha=0.45,
        linewidths=0,
        zorder=0,
    )


def draw_calibration_pulse(
    ax,
    x0_mm: float,
    y0_mm: float,
    height_mm: float = 10.0,
    width_mm: float = 5.0,
    foot_mm: float = 2.0,
    lw: float = 1.0,
):
    x = [
        x0_mm,
        x0_mm + foot_mm,
        x0_mm + foot_mm,
        x0_mm + foot_mm + width_mm,
        x0_mm + foot_mm + width_mm,
        x0_mm + 2 * foot_mm + width_mm,
    ]
    y = [
        y0_mm,
        y0_mm,
        y0_mm + height_mm,
        y0_mm + height_mm,
        y0_mm,
        y0_mm,
    ]
    ax.plot(
        x,
        y,
        color="black",
        lw=lw,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        zorder=3,
    )


def _panel_physical_size_mm(
    n_samples: int,
    fs: float,
    paper_speed_mm_s: float,
    row_spacing_mm: float,
    column_gap_mm: float,
    left_margin_mm: float,
    right_margin_mm: float,
    top_margin_mm: float,
    bottom_margin_mm: float,
    cal_foot_mm: float,
    cal_width_mm: float,
    gap_after_cal_mm: float,
) -> Tuple[float, float, float]:
    signal_width_mm = (n_samples / fs) * paper_speed_mm_s
    cal_total_width_mm = 2 * cal_foot_mm + cal_width_mm
    column_width_mm = cal_total_width_mm + gap_after_cal_mm + signal_width_mm
    total_width_mm = left_margin_mm + column_width_mm + column_gap_mm + column_width_mm + right_margin_mm
    total_height_mm = top_margin_mm + 5 * row_spacing_mm + bottom_margin_mm
    return total_width_mm, total_height_mm, signal_width_mm


def _wrapped_title_lines(lines: List[str], width: int = 80) -> str:
    out = []
    for line in lines:
        wrapped = textwrap.wrap(str(line), width=width)
        if not wrapped:
            out.append("")
        else:
            out.extend(wrapped)
    return "\n".join(out)


def plot_full_signal_2x6(
    ax,
    sig12: np.ndarray,            # (12, T)
    title_lines: List[str],
    fs: int = 500,
    unit_to_mv: float = 1.0,
    paper_speed_mm_s: float = 25.0,
    gain_mm_mV: float = 10.0,
    row_spacing_mm: float = 25.0,
    column_gap_mm: float = 10.0,
):
    sig12_mv = np.asarray(sig12, dtype=np.float32) * float(unit_to_mv)

    if sig12_mv.ndim != 2 or sig12_mv.shape[0] != 12:
        raise ValueError(f"Expected signal shape (12, T), got {sig12_mv.shape}")

    n_samples = sig12_mv.shape[1]

    left_margin_mm = 5.0
    right_margin_mm = 5.0
    top_margin_mm = 15.0
    bottom_margin_mm = 15.0

    cal_foot_mm = 2.0
    cal_width_mm = 5.0
    gap_after_cal_mm = 2.0

    total_width_mm, total_height_mm, signal_width_mm = _panel_physical_size_mm(
        n_samples=n_samples,
        fs=float(fs),
        paper_speed_mm_s=float(paper_speed_mm_s),
        row_spacing_mm=float(row_spacing_mm),
        column_gap_mm=float(column_gap_mm),
        left_margin_mm=left_margin_mm,
        right_margin_mm=right_margin_mm,
        top_margin_mm=top_margin_mm,
        bottom_margin_mm=bottom_margin_mm,
        cal_foot_mm=cal_foot_mm,
        cal_width_mm=cal_width_mm,
        gap_after_cal_mm=gap_after_cal_mm,
    )

    draw_ecg_paper(ax, total_width_mm, total_height_mm)

    cal_total_width_mm = 2 * cal_foot_mm + cal_width_mm
    column_width_mm = cal_total_width_mm + gap_after_cal_mm + signal_width_mm

    baselines_y = total_height_mm - top_margin_mm - np.arange(6, dtype=np.float32) * row_spacing_mm
    col_x = [
        left_margin_mm,
        left_margin_mm + column_width_mm + column_gap_mm,
    ]

    t_mm = (np.arange(n_samples, dtype=np.float32) / float(fs)) * float(paper_speed_mm_s)

    def draw_lead(lead_idx: int, x_col_start_mm: float, y_base_mm: float):
        draw_calibration_pulse(
            ax=ax,
            x0_mm=x_col_start_mm,
            y0_mm=y_base_mm,
            height_mm=10.0,
            width_mm=5.0,
            foot_mm=2.0,
            lw=1.0,
        )

        x_sig0_mm = x_col_start_mm + cal_total_width_mm + gap_after_cal_mm
        y_mm = y_base_mm + sig12_mv[lead_idx] * float(gain_mm_mV)

        ax.plot(
            x_sig0_mm + t_mm,
            y_mm,
            color="black",
            lw=0.95,
            alpha=0.98,
            zorder=4,
        )

        ax.text(
            x_sig0_mm + 1.0,
            y_base_mm + 6.5,
            LEAD_NAMES[lead_idx],
            ha="left",
            va="center",
            fontsize=7.5,
            color="black",
            zorder=5,
        )

    for row in range(6):
        draw_lead(LEFT_COL_LEADS[row], col_x[0], baselines_y[row])
        draw_lead(RIGHT_COL_LEADS[row], col_x[1], baselines_y[row])

    ax.set_xlim(0, total_width_mm)
    ax.set_ylim(0, total_height_mm)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("#666666")

    ax.set_title(_wrapped_title_lines(title_lines, width=90), fontsize=8.0, pad=6)


def save_single_signal_figure(
    sig12: np.ndarray,
    ecg_id: int,
    reference_labels: List[str],
    out_path: Path,
    fs: int = 500,
    unit_to_mv: float = 1.0,
    paper_speed_mm_s: float = 25.0,
    gain_mm_mV: float = 10.0,
    row_spacing_mm: float = 25.0,
    column_gap_mm: float = 10.0,
    figure_dpi: int = 180,
):
    n_samples = sig12.shape[1]

    panel_width_mm, panel_height_mm, _ = _panel_physical_size_mm(
        n_samples=n_samples,
        fs=float(fs),
        paper_speed_mm_s=float(paper_speed_mm_s),
        row_spacing_mm=float(row_spacing_mm),
        column_gap_mm=float(column_gap_mm),
        left_margin_mm=5.0,
        right_margin_mm=5.0,
        top_margin_mm=15.0,
        bottom_margin_mm=15.0,
        cal_foot_mm=2.0,
        cal_width_mm=5.0,
        gap_after_cal_mm=2.0,
    )

    fig_w = (panel_width_mm / 25.4)
    fig_h = (panel_height_mm / 25.4)

    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), constrained_layout=True, dpi=figure_dpi)

    title_lines = [
        f"Signal ID: {ecg_id}",
        f"Reference annotation: {label_names(reference_labels)}",
    ]

    plot_full_signal_2x6(
        ax=ax,
        sig12=sig12,
        title_lines=title_lines,
        fs=fs,
        unit_to_mv=unit_to_mv,
        paper_speed_mm_s=paper_speed_mm_s,
        gain_mm_mV=gain_mm_mV,
        row_spacing_mm=row_spacing_mm,
        column_gap_mm=column_gap_mm,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", dpi=figure_dpi)
    plt.close(fig)


# ---------------------------------------------------------
# Signal loading
# ---------------------------------------------------------
def load_ptbxl_signal(ptb_path: str, filename_hr: str) -> Tuple[np.ndarray, Dict]:
    rec_path = os.path.join(ptb_path, filename_hr)
    sig, meta = wfdb.rdsamp(rec_path)   # (T, 12), physical units by default
    sig = np.asarray(sig, dtype=np.float32).T  # (12, T)
    return sig, meta


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptb-path", type=str, required=True,
                    help="Path to PTB-XL root, containing ptbxl_database.csv and records500/")
    ap.add_argument("--out-dir", type=str, default="ptbxl_testset_fullsignal_plots")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--n-only-per-class", type=int, default=10,
                    help="How many signals to sample for each of: NORM, STTC, HYP, CD, MI.")
    ap.add_argument("--n-multilabel", type=int, default=50,
                    help="How many additional random multi-label signals to sample.")

    ap.add_argument("--fs", type=int, default=500,
                    help="Sampling frequency used for physical ECG plotting.")
    ap.add_argument("--unit-to-mv", type=float, default=1.0,
                    help="Multiply raw signal by this factor before plotting. PTB-XL physical signals are in mV, so keep 1.0.")
    ap.add_argument("--paper-speed-mm-s", type=float, default=25.0,
                    help="ECG paper speed in mm/s.")
    ap.add_argument("--gain-mm-mv", type=float, default=10.0,
                    help="ECG gain in mm/mV.")
    ap.add_argument("--row-spacing-mm", type=float, default=25.0,
                    help="Baseline spacing between ECG rows in mm.")
    ap.add_argument("--column-gap-mm", type=float, default=10.0,
                    help="Gap between the two ECG columns in mm.")
    ap.add_argument("--figure-dpi", type=int, default=180,
                    help="PNG export DPI.")

    ap.add_argument("--ecg-ids", type=int, nargs="*", default=None,
                    help="Optional explicit PTB-XL ecg_id values to replot exactly.")
    ap.add_argument("--ecg-ids-file", type=str, default=None,
                    help="Optional path to text file with ecg_id values to replot exactly.")
    ap.add_argument("--skip-existing", action="store_true")

    args = ap.parse_args()

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
    })

    rng = np.random.default_rng(args.seed)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print("Loading PTB-XL metadata...")
    test_df = get_test_split_df(args.ptb_path)
    print(f"Test split records: {len(test_df)}")

    exact_ids = []
    if args.ecg_ids is not None and len(args.ecg_ids) > 0:
        exact_ids.extend([int(x) for x in args.ecg_ids])
    if args.ecg_ids_file:
        exact_ids.extend(parse_ids_file(args.ecg_ids_file))

    if len(exact_ids) > 0:
        print(f"Selecting exact IDs ({len(exact_ids)} records)...")
        selected_df = select_records_by_exact_ids(test_df, exact_ids)
    else:
        print("Selecting structured sample from the PTB-XL test split...")
        selected_df = select_records_structured(
            test_df=test_df,
            rng=rng,
            n_only_per_class=args.n_only_per_class,
            n_multilabel=args.n_multilabel,
        )

    selected_df = selected_df.copy()
    selected_df["reference_annotation"] = selected_df["diagnostic_superclass"].apply(label_names)

    print(f"Total selected records: {len(selected_df)}")

    manifest_rows = []

    for row in selected_df.itertuples(index=False):
        ecg_id = int(row.ecg_id)
        filename_hr = str(row.filename_hr)
        labels = list(row.diagnostic_superclass)
        bucket = str(row.bucket)

        bucket_dir = out_root / safe_name(bucket)
        out_path = bucket_dir / f"ecg_{ecg_id:05d}.png"

        if args.skip_existing and out_path.exists():
            print(f"[skip] {ecg_id} already exists")
        else:
            sig12, meta = load_ptbxl_signal(args.ptb_path, filename_hr)

            units = meta.get("units", None)
            if units is not None:
                if not all(str(u) == "mV" for u in units):
                    print(f"[warn] ecg_id={ecg_id} has non-mV units reported: {units}")

            save_single_signal_figure(
                sig12=sig12,
                ecg_id=ecg_id,
                reference_labels=labels,
                out_path=out_path,
                fs=args.fs,
                unit_to_mv=args.unit_to_mv,
                paper_speed_mm_s=args.paper_speed_mm_s,
                gain_mm_mV=args.gain_mm_mv,
                row_spacing_mm=args.row_spacing_mm,
                column_gap_mm=args.column_gap_mm,
                figure_dpi=args.figure_dpi,
            )

        manifest_rows.append({
            "ecg_id": ecg_id,
            "bucket": bucket,
            "reference_annotation": label_names(labels),
            "n_reference_labels": len(labels),
            "filename_hr": filename_hr,
            "strat_fold": int(row.strat_fold),
            "out_path": str(out_path),
        })

    manifest_df = pd.DataFrame(manifest_rows)

    manifest_path = out_root / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    ids_path = out_root / "selected_ecg_ids.txt"
    with open(ids_path, "w", encoding="utf-8") as f:
        for ecg_id in manifest_df["ecg_id"].astype(int).tolist():
            f.write(f"{ecg_id}\n")

    counts_path = out_root / "bucket_counts.csv"
    manifest_df.groupby("bucket").size().rename("count").reset_index().to_csv(counts_path, index=False)

    print("Done.")
    print(f"Plots saved under: {out_root.resolve()}")
    print(f"Manifest saved to: {manifest_path.resolve()}")
    print(f"Selected ecg_id list saved to: {ids_path.resolve()}")
    print(f"Bucket counts saved to: {counts_path.resolve()}")


if __name__ == "__main__":
    main()
