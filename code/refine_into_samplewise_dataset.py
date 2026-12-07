#!/usr/bin/env python3
import os
import argparse
import numpy as np
from tqdm import tqdm
from numpy.lib.format import open_memmap


def resample_1d_to_256(x: np.ndarray, out_len: int = 256) -> np.ndarray:
    """
    Linear resampling to out_len. Works for any len>=2.
    """
    n = x.shape[0]
    if n == out_len:
        return x.astype(np.float32, copy=False)
    xp = np.linspace(0.0, 1.0, num=n, endpoint=True, dtype=np.float32)
    fp = x.astype(np.float32, copy=False)
    xq = np.linspace(0.0, 1.0, num=out_len, endpoint=True, dtype=np.float32)
    return np.interp(xq, xp, fp).astype(np.float32, copy=False)


def _sorted_segments(segments):
    # Ensure deterministic scan order: by start then end
    return sorted(((int(c), int(s), int(e)) for (c, s, e) in segments), key=lambda x: (x[1], x[2]))


def pick_post_segment_strict(
    segments,
    anchor_end: int,
    target_id: int,
    max_post: int,
    stop_ids: tuple[int, ...],
):
    """
    Scan forward from anchor_end.
    Return the FIRST target segment encountered (start>=anchor_end, within max_post),
    but STOP and return None if a segment of a stop_id is encountered first.

    This prevents hijacking a target (e.g., T) that belongs to the next complex when
    the current complex is missing that target.
    """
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
    stop_ids: tuple[int, ...],
):
    """
    Scan backward from anchor_start.
    Return the FIRST target segment encountered (end<=anchor_start, within max_pre),
    but STOP and return None if a segment of a stop_id is encountered first.
    """
    segs = _sorted_segments(segments)

    # scan backwards by end time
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


def main():
    ap = argparse.ArgumentParser(
        description="Refine PTB-XL window dataset into Version-2 wave-stacked beat dataset (P/QRS/T -> 256) + masks."
    )
    ap.add_argument("--prefix", type=str, required=True,
                    help="Base prefix (same as OUT_PREFIX in your script), e.g. datasets/ptbxl_ecg_windows_1536_500hz_12lead")
    ap.add_argument("--out-prefix", type=str, default=None,
                    help="Output prefix for refined dataset. Default: <prefix>_v2stack")
    ap.add_argument("--out-len", type=int, default=256, help="Resampled length per wave.")
    ap.add_argument("--p-id", type=int, default=3, help="Segmentation class id for P wave.")
    ap.add_argument("--qrs-id", type=int, default=1, help="Segmentation class id for QRS complex.")
    ap.add_argument("--t-id", type=int, default=2, help="Segmentation class id for T wave.")

    # Association windows (in samples at 500Hz)
    ap.add_argument("--max-pre", type=int, default=250, help="Max samples between P end and QRS start.")
    ap.add_argument("--max-post", type=int, default=600, help="Max samples between QRS end and T start.")

    # Duration filters (in samples at 500Hz)
    ap.add_argument("--p-min", type=int, default=10)
    ap.add_argument("--p-max", type=int, default=200)
    ap.add_argument("--qrs-min", type=int, default=20)
    ap.add_argument("--qrs-max", type=int, default=120)
    ap.add_argument("--t-min", type=int, default=20)
    ap.add_argument("--t-max", type=int, default=400)

    ap.add_argument("--require-qrs", action="store_true", default=True,
                    help="Always true: sample is anchored at each QRS (kept).")
    ap.add_argument("--require-t", action="store_true", default=False,
                    help="If set, discard beats missing T.")
    ap.add_argument("--require-p", action="store_true", default=False,
                    help="If set, discard beats missing P.")

    args = ap.parse_args()

    prefix = args.prefix
    out_prefix = args.out_prefix or (prefix + "_v2stack")

    # Input paths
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

    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)

    print("Loading segment list (object array)...")
    pred_segments = np.load(pred_segments_path, allow_pickle=True)
    n_win = len(pred_segments)
    print(f"Windows: {n_win}")

    # Memmaps for big arrays
    print("Opening memmaps...")
    windows_mm = np.load(windows_path, mmap_mode="r")       # (Nwin,12,1536)
    y_mm = np.load(y_multihot_path, mmap_mode="r")          # (Nwin,5)
    ecg_id_mm = np.load(ecg_id_path, mmap_mode="r")         # (Nwin,)
    win_idx_mm = np.load(win_idx_path, mmap_mode="r")       # (Nwin,)

    # ---------- PASS 1: count beats ----------
    print("Pass 1/2: counting usable QRS-anchored beats...")
    beats_per_win = np.zeros((n_win,), dtype=np.int32)

    total_beats = 0
    for i in tqdm(range(n_win), desc="Count"):
        segs = pred_segments[i]
        if segs is None or len(segs) == 0:
            continue

        cnt = 0
        for qrs_s, qrs_e in iter_qrs_in_window(segs, args.qrs_id):
            if not duration_ok(qrs_s, qrs_e, args.qrs_min, args.qrs_max):
                continue

            p_seg = pick_pre_segment_strict(
                segs,
                anchor_start=qrs_s,
                target_id=args.p_id,
                max_pre=args.max_pre,
                stop_ids=(args.qrs_id,),
            )

            t_seg = pick_post_segment_strict(
                segs,
                anchor_end=qrs_e,
                target_id=args.t_id,
                max_post=args.max_post,
                stop_ids=(args.qrs_id,),
            )

            if p_seg is not None and not duration_ok(p_seg[0], p_seg[1], args.p_min, args.p_max):
                p_seg = None
            if t_seg is not None and not duration_ok(t_seg[0], t_seg[1], args.t_min, args.t_max):
                t_seg = None

            if args.require_p and (p_seg is None):
                continue
            if args.require_t and (t_seg is None):
                continue

            cnt += 1

        beats_per_win[i] = cnt
        total_beats += cnt

    if total_beats == 0:
        raise RuntimeError("No beats found. Check your class IDs, duration thresholds, or segmentation output.")

    print(f"Total beats (samples) to write: {total_beats}")

    # Prefix output paths
    X_path = f"{out_prefix}_X.npy"
    yb_path = f"{out_prefix}_y.npy"
    ecg_out_path = f"{out_prefix}_ecg_id.npy"
    win_global_path = f"{out_prefix}_win_global.npy"
    beat_in_win_path = f"{out_prefix}_beat_in_win.npy"
    qrs_s_path = f"{out_prefix}_qrs_start.npy"
    qrs_e_path = f"{out_prefix}_qrs_end.npy"
    qrs_c_path = f"{out_prefix}_qrs_center.npy"
    present_mask_path = f"{out_prefix}_present_bits.npy"   # bit0=P, bit1=QRS, bit2=T

    # ---------- Allocate outputs ----------
    print("Allocating output memmaps...")
    X_mm = open_memmap(X_path, mode="w+", dtype=np.float32,
                       shape=(total_beats, 12, 6, args.out_len))
    yb_mm = open_memmap(yb_path, mode="w+", dtype=np.uint8,
                        shape=(total_beats, y_mm.shape[1]))
    ecg_out_mm = open_memmap(ecg_out_path, mode="w+", dtype=np.int32,
                             shape=(total_beats,))
    win_global_mm = open_memmap(win_global_path, mode="w+", dtype=np.int32,
                                shape=(total_beats,))
    beat_in_win_mm = open_memmap(beat_in_win_path, mode="w+", dtype=np.int16,
                                 shape=(total_beats,))
    qrs_s_mm = open_memmap(qrs_s_path, mode="w+", dtype=np.int16, shape=(total_beats,))
    qrs_e_mm = open_memmap(qrs_e_path, mode="w+", dtype=np.int16, shape=(total_beats,))
    qrs_c_mm = open_memmap(qrs_c_path, mode="w+", dtype=np.int16, shape=(total_beats,))
    present_bits_mm = open_memmap(present_mask_path, mode="w+", dtype=np.uint8, shape=(total_beats,))

    # Save tags/meta copy for convenience
    if os.path.exists(tags_path):
        tags = np.load(tags_path, allow_pickle=True)
        np.save(f"{out_prefix}_tags.npy", tags)
    if os.path.exists(meta_path):
        meta = np.load(meta_path, allow_pickle=True)
        np.save(f"{out_prefix}_base_meta.npy", meta)

    # Save refinement parameters
    refine_params = dict(
        out_len=args.out_len,
        p_id=args.p_id, qrs_id=args.qrs_id, t_id=args.t_id,
        max_pre=args.max_pre, max_post=args.max_post,
        p_min=args.p_min, p_max=args.p_max,
        qrs_min=args.qrs_min, qrs_max=args.qrs_max,
        t_min=args.t_min, t_max=args.t_max,
        require_p=bool(args.require_p),
        require_t=bool(args.require_t),
    )
    np.save(f"{out_prefix}_refine_params.npy", np.array([refine_params], dtype=object))

    # ---------- PASS 2: extract + write ----------
    print("Pass 2/2: extracting waves, resampling, stacking + writing...")
    k = 0
    for i in tqdm(range(n_win), desc="Write"):
        segs = pred_segments[i]
        if segs is None or len(segs) == 0:
            continue

        window = windows_mm[i]  # (12,1536) float32
        y_row = y_mm[i]         # (5,)
        ecg_id = int(ecg_id_mm[i])

        beat_idx_local = 0
        for qrs_s, qrs_e in iter_qrs_in_window(segs, args.qrs_id):
            if not duration_ok(qrs_s, qrs_e, args.qrs_min, args.qrs_max):
                continue

            p_seg = pick_pre_segment_strict(
                segs,
                anchor_start=qrs_s,
                target_id=args.p_id,
                max_pre=args.max_pre,
                stop_ids=(args.qrs_id,),
            )

            t_seg = pick_post_segment_strict(
                segs,
                anchor_end=qrs_e,
                target_id=args.t_id,
                max_post=args.max_post,
                stop_ids=(args.qrs_id,),
            )

            if p_seg is not None and not duration_ok(p_seg[0], p_seg[1], args.p_min, args.p_max):
                p_seg = None
            if t_seg is not None and not duration_ok(t_seg[0], t_seg[1], args.t_min, args.t_max):
                t_seg = None

            if args.require_p and (p_seg is None):
                continue
            if args.require_t and (t_seg is None):
                continue

            # Build stacked tensor: (12, 6, 256)
            sample = np.zeros((12, 6, args.out_len), dtype=np.float32)

            # Always QRS present here
            present_bits = 0
            # P
            if p_seg is not None:
                ps, pe = int(p_seg[0]), int(p_seg[1])
                if pe - ps >= 2:
                    for ld in range(12):
                        sample[ld, 0, :] = resample_1d_to_256(window[ld, ps:pe], args.out_len)
                    sample[:, 3, :] = 1.0
                    present_bits |= 1 << 0

            # QRS
            if qrs_e - qrs_s >= 2:
                for ld in range(12):
                    sample[ld, 1, :] = resample_1d_to_256(window[ld, qrs_s:qrs_e], args.out_len)
                sample[:, 4, :] = 1.0
                present_bits |= 1 << 1

            # T
            if t_seg is not None:
                ts, te = int(t_seg[0]), int(t_seg[1])
                if te - ts >= 2:
                    for ld in range(12):
                        sample[ld, 2, :] = resample_1d_to_256(window[ld, ts:te], args.out_len)
                    sample[:, 5, :] = 1.0
                    present_bits |= 1 << 2

            # Write outputs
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
        raise RuntimeError(f"Wrote {k} beats, expected {total_beats}. (Threshold logic mismatch between passes?)")

    # Flush memmaps
    del X_mm, yb_mm, ecg_out_mm, win_global_mm, beat_in_win_mm, qrs_s_mm, qrs_e_mm, qrs_c_mm, present_bits_mm
    del windows_mm, y_mm, ecg_id_mm, win_idx_mm

    print("Done.")
    print("Saved refined dataset:")
    print(" ", X_path, "   (Nbeats,12,6,256)")
    print(" ", yb_path, "  (Nbeats,5)")
    print(" ", ecg_out_path)
    print(" ", win_global_path)
    print(" ", beat_in_win_path)
    print(" ", qrs_s_path, qrs_e_path, qrs_c_path)
    print(" ", present_mask_path, "  (bit0=P bit1=QRS bit2=T)")
    print(" ", f"{out_prefix}_refine_params.npy")
    if os.path.exists(tags_path):
        print(" ", f"{out_prefix}_tags.npy")


if __name__ == "__main__":
    main()
