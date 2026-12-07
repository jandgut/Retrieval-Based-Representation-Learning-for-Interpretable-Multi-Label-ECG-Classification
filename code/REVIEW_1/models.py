"""Model builders and checkpoint loading for published and new runs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from REVIEW_1 import config as C
from REVIEW_1.inputs import InputSpec, get_spec
from utils.embedding_model import ECGConvBiLSTMEmbedderV3
from train_v3_classifier_baseline import ECGV3Classifier


def safe_load(path: Path, device="cpu") -> Any:
    try:
        return torch.load(str(path), map_location=device)
    except Exception:
        return torch.load(str(path), map_location=device, weights_only=False)


def _state(ck: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ck, dict) and "model_state" in ck:
        return ck["model_state"]
    if isinstance(ck, dict) and "state_dict" in ck:
        return ck["state_dict"]
    return ck


def _read_json(path: Path) -> Dict:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


# ---------------------------------------------------------------------------------------------
# Encoder with measured timing features (B6)
# ---------------------------------------------------------------------------------------------
class V3WithAux(ECGConvBiLSTMEmbedderV3):
    """V3 trunk unchanged; a small MLP embeds the timing features, which are concatenated with the
    attention-pooled representation before the projection head."""

    def __init__(self, aux_dim: int, aux_hidden: int = 64, **kw):
        super().__init__(**kw)
        self.aux_dim = int(aux_dim)
        self.aux_mlp = nn.Sequential(nn.Linear(self.aux_dim, aux_hidden), nn.SiLU(), nn.Linear(aux_hidden, aux_hidden))
        self.proj = nn.Sequential(
            nn.Linear(self.seq_dim + aux_hidden, self.proj_hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(self.dropout) if self.dropout > 0 else nn.Identity(),
            nn.Linear(self.proj_hidden, self.embedding_dim),
        )

    def forward(self, x: torch.Tensor, aux: torch.Tensor):
        if x.ndim == 4:
            B, Ld, Ch, T = x.shape
            x = x.reshape(B, Ld * Ch, T)
        h = self.stem(x)
        h = self.conv_enc(h)
        h = h.transpose(1, 2).contiguous()
        h = self.to_lstm(h)
        feat_seq, _ = self.bilstm(h)
        feat_seq = self.transformer(feat_seq)
        pooled = self.pool(feat_seq)
        emb = self.proj(torch.cat([pooled, self.aux_mlp(aux.to(pooled.dtype))], dim=1))
        return F.normalize(emb, p=2, dim=1), feat_seq


def build_encoder(spec: InputSpec, model_kwargs: Dict) -> nn.Module:
    kw = dict(model_kwargs)
    kw["in_ch_per_lead"] = spec.in_ch_per_lead
    kw["seq_len"] = spec.seq_len
    kw["in_leads"] = 12
    if "conv_widths" in kw:
        kw["conv_widths"] = tuple(int(v) for v in kw["conv_widths"])
    arch = kw.pop("arch", None)
    if arch:  # G3 encoder ablation: same trunk/pool/projection, different sequence module
        import inspect
        from run_encoder_ablations import FocusedEncoderAblation
        ok = set(inspect.signature(FocusedEncoderAblation.__init__).parameters) - {"self", "variant"}
        return FocusedEncoderAblation(variant=arch, **{k: v for k, v in kw.items() if k in ok})
    if spec.aux_dim:
        return V3WithAux(aux_dim=spec.aux_dim, **kw)
    return ECGConvBiLSTMEmbedderV3(**kw)


def _parse_widths(s) -> Tuple[int, ...]:
    if isinstance(s, (list, tuple)):
        return tuple(int(v) for v in s)
    return tuple(int(v) for v in str(s).split(",") if v.strip())


def build_classifier(a: Dict) -> ECGV3Classifier:
    """Input geometry follows a["input"] (default v2stack: 6 channels per lead x 256, as in the published run)."""
    spec = get_spec(a.get("input", "v2stack"))
    return ECGV3Classifier(
        num_classes=len(C.TAGS), in_leads=12, in_ch_per_lead=int(a.get("in_ch_per_lead", spec.in_ch_per_lead)),
        seq_len=spec.seq_len,
        conv_widths=_parse_widths(a.get("model_widths", "128,192,256")), lstm_hidden=int(a.get("lstm_hidden", 192)),
        lstm_layers=int(a.get("lstm_layers", 2)), p_drop=float(a.get("p_drop", 0.15)), norm=a.get("norm", "group"),
        act=a.get("act", "silu"), se_ratio=float(a.get("se_ratio", 0.25)), kernel_size=int(a.get("kernel_size", 9)),
        tf_layers=int(a.get("tf_layers", 2)), tf_heads=int(a.get("tf_heads", 4)), tf_ff_mult=float(a.get("tf_ff_mult", 4.0)),
        pool_heads=int(a.get("pool_heads", 4)), cls_hidden=int(a.get("cls_hidden", 512)))


# ---------------------------------------------------------------------------------------------
# Published checkpoints
# ---------------------------------------------------------------------------------------------
def load_published_encoder(path: Path, device) -> nn.Module:
    ck = safe_load(path, device)
    mk = ck.get("model_kwargs", {}) if isinstance(ck, dict) else {}
    kw = dict(in_leads=12, in_ch_per_lead=6, seq_len=256, emb_dim=128, conv_widths=(128, 192, 256),
              lstm_hidden=192, lstm_layers=2, p_drop=0.15)
    kw.update(mk)
    kw["conv_widths"] = _parse_widths(kw["conv_widths"])
    m = ECGConvBiLSTMEmbedderV3(**kw)
    m.load_state_dict(_state(ck), strict=True)
    return m.to(device).eval()


def published_classifier_args() -> Dict:
    a = _read_json(C.PUB_CLS_ARGS)
    if C.PUB_CLS_CKPT.exists():
        ck = safe_load(C.PUB_CLS_CKPT, "cpu")
        if isinstance(ck, dict) and isinstance(ck.get("args"), dict):
            a = {**a, **ck["args"]}
    return a


def load_published_classifier(device) -> nn.Module:
    ck = safe_load(C.PUB_CLS_CKPT, device)
    m = build_classifier(published_classifier_args())
    m.load_state_dict(_state(ck), strict=True)
    return m.to(device).eval()


def published_supervised_config() -> Tuple[Dict, Dict]:
    """(training hyperparameters, model_kwargs) of the published supervised model.
    Priority: ckpt["config"] > args.json > config.SUP_FALLBACK."""
    cfg = dict(C.SUP_FALLBACK)
    args = _read_json(C.PUB_SUP_ARGS)
    model_kwargs: Dict = {}
    for k in cfg:
        if k in args:
            cfg[k] = args[k]
    if C.PUB_SUP_CKPT.exists():
        ck = safe_load(C.PUB_SUP_CKPT, "cpu")
        if isinstance(ck, dict):
            for k, v in (ck.get("config") or {}).items():
                if k in cfg:
                    cfg[k] = v
            model_kwargs = dict(ck.get("model_kwargs") or {})
    if not model_kwargs:
        model_kwargs = dict(in_leads=12, in_ch_per_lead=6, seq_len=256, emb_dim=int(cfg["emb_dim"]),
                            conv_widths=_parse_widths(args.get("conv_widths", "128,192,256")),
                            lstm_hidden=int(args.get("lstm_hidden", 192)), lstm_layers=int(args.get("lstm_layers", 2)),
                            p_drop=float(args.get("p_drop", 0.15)))
    cfg["exclude_tag"] = cfg.get("exclude_tag") or ""
    return cfg, model_kwargs


# ---------------------------------------------------------------------------------------------
# New runs
# ---------------------------------------------------------------------------------------------
def save_run_checkpoint(path: Path, model: nn.Module, meta: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model_state": model.state_dict(), **meta}, str(tmp))
    tmp.replace(path)


def load_run_checkpoint(path: Path, device) -> Tuple[nn.Module, Dict]:
    ck = safe_load(path, device)
    if ck["kind"] == "classifier":
        m = build_classifier(ck["classifier_args"])
    else:
        m = build_encoder(get_spec(ck["input"]), ck["model_kwargs"])
    m.load_state_dict(ck["model_state"], strict=True)
    return m.to(device).eval(), ck
