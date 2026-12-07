import os
import ast
import pickle
import numpy as np
import pandas as pd
import wfdb

from tqdm import tqdm
import torch
from torch.utils.data import TensorDataset, DataLoader

from segmentation.models import UNet_3Plus
from segmentation.postprocessing import defragment_prediction
from segmentation.constants import CLASS_MAPPING  # noqa: F401

_HERE = os.path.dirname(os.path.abspath(__file__))
# ECG_DATA_ROOT: folder holding the PhysioNet download (physionet.org/files/ptb-xl/1.0.3); default <code>/data
DATA_ROOT = os.environ.get("ECG_DATA_ROOT", os.path.join(_HERE, "data"))
PTB_PATH = os.environ.get("PTBXL_DIR", os.path.join(DATA_ROOT, "physionet.org/files/ptb-xl/1.0.3"))
SAVED_MODEL_PATH = os.environ.get("ECG_UNET_CKPT", os.path.join(_HERE, "..", "checkpoints", "delineator", "unet_segmentation_model_acc-89.39.pt"))

WINDOW_SIZE = 1536
STRIDE = 1536
BATCH_SIZE = 256  # with 12GB VRAM this is usually safe; increase if you want

OUT_DIR = "datasets"
OUT_PREFIX = os.path.join(OUT_DIR, "ptbxl_ecg_windows_1536_500hz_12lead")


def load_ptbxl_metadata(ptb_path: str) -> pd.DataFrame:
    y = pd.read_csv(os.path.join(ptb_path, "ptbxl_database.csv"), index_col="ecg_id")
    y["scp_codes"] = y["scp_codes"].apply(ast.literal_eval)
    return y


def load_diag_agg(ptb_path: str) -> pd.DataFrame:
    agg = pd.read_csv(os.path.join(ptb_path, "scp_statements.csv"), index_col=0)
    return agg[agg["diagnostic"] == 1]


def add_diagnostic_superclass(y: pd.DataFrame, agg_df: pd.DataFrame) -> pd.DataFrame:
    def aggregate_diagnostic(scp_codes: dict) -> list[str]:
        classes = []
        for code in scp_codes.keys():
            if code in agg_df.index:
                classes.append(agg_df.loc[code, "diagnostic_class"])
        return sorted(set(classes))

    y = y.copy()
    y["diagnostic_superclass"] = y["scp_codes"].apply(aggregate_diagnostic)
    return y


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
    windows_12lead: np.ndarray,   # (Nw,12,L) float32
    device: torch.device,
    batch_size: int = 256,
    use_lead_conf_weights: bool = True,
):
    """
    Streaming / chunked lead-voting: does NOT store all logits.
    Returns: list[list[tuple(class_id,start,end)]] of length Nw
    """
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

    # CPU accumulators (small because Nw is just this chunk/record)
    fused_sum = torch.zeros((Nw, n_classes, L), dtype=torch.float32)
    weight_sum = torch.zeros((Nw,), dtype=torch.float32)

    base = 0
    for (x,) in loader:
        b = x.shape[0]
        x = x.to(device, non_blocking=True)

        logits = model(x)                              # (b,C,L)
        probs = torch.softmax(logits, dim=1).cpu()     # (b,C,L)

        idx = torch.arange(base, base + b) // n_leads  # (b,)
        base += b

        if use_lead_conf_weights:
            conf = probs.max(dim=1).values.mean(dim=1)  # (b,)
            fused_sum.index_add_(0, idx, probs * conf[:, None, None])
            weight_sum.index_add_(0, idx, conf)
        else:
            fused_sum.index_add_(0, idx, probs)
            weight_sum.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))

    fused_probs = fused_sum / (weight_sum[:, None, None] + 1e-8)       # (Nw,C,L)
    fused = torch.argmax(fused_probs, dim=1).numpy().astype(np.int64)  # (Nw,L)

    pred_segments = []
    for i in range(Nw):
        p_defrag = defragment_prediction(fused[i])
        segs = extract_non_background_segments(np.asarray(p_defrag))
        pred_segments.append(segs)

    return pred_segments


def _safe_load_state_dict(path: str, device: torch.device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    return state


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading metadata...")
    Y = load_ptbxl_metadata(PTB_PATH)
    agg_df = load_diag_agg(PTB_PATH)
    Y = add_diagnostic_superclass(Y, agg_df)
    Y_rows = Y.reset_index()

    # Tags / multihot mapping (no signals loaded)
    tags = sorted({t for lst in Y["diagnostic_superclass"].dropna() for t in lst})
    tag_to_i = {t: i for i, t in enumerate(tags)}
    n_tags = len(tags)

    # Determine number of windows per record from one file (PTB-XL HR is typically 5000 samples)
    print("Probing one signal to get length...")
    probe_rel = Y_rows.loc[0, "filename_hr"]
    probe_sig, _ = wfdb.rdsamp(os.path.join(PTB_PATH, probe_rel))
    T = probe_sig.shape[0]
    if T < WINDOW_SIZE:
        raise ValueError(f"Signal length T={T} < WINDOW_SIZE={WINDOW_SIZE}")

    n_wins_per_record = 1 + (T - WINDOW_SIZE) // STRIDE
    n_records = len(Y_rows)
    total_windows = n_records * n_wins_per_record

    # Fixed-length unicode for y_labelset (memmap-friendly)
    # compute max joined label length (cap to something reasonable)
    maxlen = 1
    for lst in Y_rows["diagnostic_superclass"]:
        lst = lst or []
        s = "|".join(lst) if lst else ""
        if len(s) > maxlen:
            maxlen = len(s)
    maxlen = min(maxlen, 256)  # safety cap
    y_dtype = f"<U{maxlen}"

    print(f"Records: {n_records}")
    print(f"Signal length (probe): {T}")
    print(f"Windows/record: {n_wins_per_record}")
    print(f"Total windows: {total_windows}")
    print(f"Tags ({n_tags}): {tags}")

    # Create output .npy files as memmaps (so we never hold everything in RAM)
    from numpy.lib.format import open_memmap

    windows_path = f"{OUT_PREFIX}_windows.npy"
    y_labelset_path = f"{OUT_PREFIX}_y_labelset.npy"
    y_multihot_path = f"{OUT_PREFIX}_y_multihot.npy"
    ecg_id_path = f"{OUT_PREFIX}_ecg_id.npy"
    win_idx_path = f"{OUT_PREFIX}_win_idx.npy"

    print("Allocating memmaps on disk...")
    windows_mm = open_memmap(
        windows_path, mode="w+", dtype=np.float32, shape=(total_windows, 12, WINDOW_SIZE)
    )
    y_labelset_mm = open_memmap(
        y_labelset_path, mode="w+", dtype=y_dtype, shape=(total_windows,)
    )
    y_multihot_mm = open_memmap(
        y_multihot_path, mode="w+", dtype=np.uint8, shape=(total_windows, n_tags)
    )
    ecg_id_mm = open_memmap(
        ecg_id_path, mode="w+", dtype=np.int32, shape=(total_windows,)
    )
    win_idx_mm = open_memmap(
        win_idx_path, mode="w+", dtype=np.int16, shape=(total_windows,)
    )

    # Save small metadata arrays normally
    np.save(f"{OUT_PREFIX}_tags.npy", np.asarray(tags, dtype=str))
    np.save(f"{OUT_PREFIX}_meta.npy", np.array([WINDOW_SIZE, STRIDE], dtype=np.int32))

    # Model
    print("Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = (device.type == "cuda")

    model = UNet_3Plus(in_channels=1, n_classes=4)
    model.load_state_dict(_safe_load_state_dict(SAVED_MODEL_PATH, device))
    model.to(device)
    model.eval()

    # Stream records: read -> window -> write -> delineate per-record
    print("Streaming records: writing windows + labels + delineation per record...")
    pred_segments_all = []  # object lists are small enough for RAM (~65k entries)

    k = 0
    for i in tqdm(range(n_records), desc="Records"):
        row = Y_rows.loc[i]
        rel_path = row["filename_hr"]
        sig, _ = wfdb.rdsamp(os.path.join(PTB_PATH, rel_path))  # (T,12)

        # Sanity: handle occasional odd lengths
        if sig.shape[0] < WINDOW_SIZE:
            # Skip this record entirely (rare); keep alignment by writing empty windows? Here we just raise.
            raise ValueError(f"Record ecg_id={row['ecg_id']} has T={sig.shape[0]} < WINDOW_SIZE={WINDOW_SIZE}")

        # Labels for this record
        labels = row["diagnostic_superclass"] or []
        labelset_str = "|".join(labels) if labels else ""

        mh = np.zeros((n_tags,), dtype=np.uint8)
        for t in labels:
            if t in tag_to_i:
                mh[tag_to_i[t]] = 1

        # Prepare record window buffer for inference (small)
        rec_windows = np.empty((n_wins_per_record, 12, WINDOW_SIZE), dtype=np.float32)

        for w in range(n_wins_per_record):
            start = w * STRIDE
            seg = sig[start:start + WINDOW_SIZE, :]        # (L,12)
            seg = np.transpose(seg, (1, 0))                # (12,L)
            seg = seg.astype(np.float32, copy=False)

            rec_windows[w] = seg

            windows_mm[k] = seg
            y_labelset_mm[k] = labelset_str
            y_multihot_mm[k] = mh
            ecg_id_mm[k] = int(row["ecg_id"])
            win_idx_mm[k] = w
            k += 1

        # Delineation for this record's windows (lead-voting)
        rec_pred_segments = delineate_with_lead_voting_chunk(
            model=model,
            windows_12lead=rec_windows,
            device=device,
            batch_size=BATCH_SIZE,
            use_lead_conf_weights=True,
        )
        pred_segments_all.extend(rec_pred_segments)

    if k != total_windows:
        raise RuntimeError(f"Filled {k} windows, expected {total_windows} (check T/stride/window assumptions).")

    # Ensure memmaps are flushed
    del windows_mm, y_labelset_mm, y_multihot_mm, ecg_id_mm, win_idx_mm

    # Save pred_segments
    pred_segments_arr = np.asarray(pred_segments_all, dtype=object)
    np.save(f"{OUT_PREFIX}_pred_segments.npy", pred_segments_arr)

    print("Done.")
    print("Saved:")
    print(" ", windows_path)
    print(" ", y_labelset_path)
    print(" ", y_multihot_path)
    print(" ", ecg_id_path)
    print(" ", win_idx_path)
    print(" ", f"{OUT_PREFIX}_tags.npy")
    print(" ", f"{OUT_PREFIX}_meta.npy")
    print(" ", f"{OUT_PREFIX}_pred_segments.npy")
