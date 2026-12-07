# embedding_model.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock1D(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 7, stride: int = 1, p_drop: float = 0.1):
        super().__init__()
        pad = k // 2
        self.conv = nn.Conv1d(cin, cout, kernel_size=k, stride=stride, padding=pad, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p_drop)

    def forward(self, x):
        # x: (B,C,L)
        return self.drop(self.act(self.bn(self.conv(x))))


class ResidualBlock1D(nn.Module):
    def __init__(self, c: int, k: int = 5, p_drop: float = 0.1):
        super().__init__()
        pad = k // 2
        self.conv1 = nn.Conv1d(c, c, kernel_size=k, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c)
        self.conv2 = nn.Conv1d(c, c, kernel_size=k, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p_drop)

    def forward(self, x):
        y = self.conv1(x)
        y = self.act(self.bn1(y))
        y = self.drop(y)
        y = self.conv2(y)
        y = self.bn2(y)
        y = self.act(x + y)
        return self.drop(y)


class AttnPool1D(nn.Module):
    """
    Attention pooling over time dimension.
    Input: (B,T,F) -> output (B,F)
    """
    def __init__(self, feat_dim: int):
        super().__init__()
        self.score = nn.Linear(feat_dim, 1)

    def forward(self, x):
        # x: (B,T,F)
        w = self.score(x).squeeze(-1)          # (B,T)
        w = torch.softmax(w, dim=1)            # (B,T)
        out = torch.einsum("bt,btf->bf", w, x) # (B,F)
        return out


class ConvBiLSTMEmbedder(nn.Module):
    """
    Input: (B, 12, 6, 256) or (B, C, 256) if flattened already.
    Strategy:
      - flatten lead*channels => Conv1D feature extractor
      - BiLSTM over time
      - attention pooling
      - projection head -> embedding
      - L2 normalize
    """
    def __init__(
        self,
        in_leads: int = 12,
        in_ch_per_lead: int = 6,
        seq_len: int = 256,
        conv_widths=(128, 192, 256),
        lstm_hidden: int = 192,
        lstm_layers: int = 1,
        emb_dim: int = 128,
        p_drop: float = 0.1,
    ):
        super().__init__()
        self.in_leads = in_leads
        self.in_ch_per_lead = in_ch_per_lead
        self.seq_len = seq_len

        cin = in_leads * in_ch_per_lead

        layers = []
        c_prev = cin
        # conv stem + downsampling
        for i, c in enumerate(conv_widths):
            stride = 2 if i < 2 else 1  # downsample twice: 256->128->64
            layers.append(ConvBlock1D(c_prev, c, k=9 if i == 0 else 7, stride=stride, p_drop=p_drop))
            layers.append(ResidualBlock1D(c, k=5, p_drop=p_drop))
            c_prev = c
        self.conv = nn.Sequential(*layers)

        # BiLSTM expects (B,T,F)
        self.lstm = nn.LSTM(
            input_size=c_prev,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0 if lstm_layers == 1 else p_drop,
        )

        self.pool = AttnPool1D(feat_dim=2 * lstm_hidden)

        self.proj = nn.Sequential(
            nn.Linear(2 * lstm_hidden, 2 * lstm_hidden),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(2 * lstm_hidden, emb_dim),
        )

    def forward(self, x):
        """
        x:
          - (B,12,6,256) -> flattened to (B,72,256)
          - or already (B,C,256)
        returns:
          - emb: (B,emb_dim) L2 normalized
          - feat: (B,2*lstm_hidden) pooled features (pre-proj)
        """
        if x.ndim == 4:
            b, l, c, t = x.shape
            assert l == self.in_leads and c == self.in_ch_per_lead, f"Expected (B,{self.in_leads},{self.in_ch_per_lead},T)"
            x = x.reshape(b, l * c, t)  # (B,72,256)
        elif x.ndim == 3:
            pass
        else:
            raise ValueError(f"Unexpected input shape: {x.shape}")

        z = self.conv(x)                 # (B,F,T')
        z = z.transpose(1, 2)            # (B,T',F)

        z, _ = self.lstm(z)              # (B,T',2H)
        pooled = self.pool(z)            # (B,2H)

        emb = self.proj(pooled)          # (B,emb_dim)
        emb = F.normalize(emb, p=2, dim=1)
        return emb, pooled

class ConvBiLSTMEmbedderV2(nn.Module):
    """
    Input: (B,12,6,256)
    Channels: [P,QRS,T, maskP,maskQRS,maskT]
    - Gate waveforms by masks
    - Encode waveforms with Conv+BiLSTM
    - Encode mask summary with small MLP
    - Concatenate -> projection -> L2 emb
    """
    def __init__(
        self,
        in_leads=12,
        seq_len=256,
        conv_widths=(128, 192, 256),
        lstm_hidden=192,
        lstm_layers=2,         # <-- slightly deeper helps
        emb_dim=128,
        p_drop=0.15,
        mask_mlp_dim=64,
    ):
        super().__init__()
        self.in_leads = in_leads
        self.seq_len = seq_len

        wave_ch_per_lead = 3
        mask_ch_per_lead = 3

        self.wave_cin = in_leads * wave_ch_per_lead

        layers = []
        c_prev = self.wave_cin
        for i, c in enumerate(conv_widths):
            stride = 2 if i < 2 else 1
            layers.append(ConvBlock1D(c_prev, c, k=9 if i == 0 else 7, stride=stride, p_drop=p_drop))
            layers.append(ResidualBlock1D(c, k=5, p_drop=p_drop))
            c_prev = c
        self.conv = nn.Sequential(*layers)

        self.pre_lstm_ln = nn.LayerNorm(c_prev)

        self.lstm = nn.LSTM(
            input_size=c_prev,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0 if lstm_layers == 1 else p_drop,
        )

        self.pool = AttnPool1D(feat_dim=2 * lstm_hidden)

        # mask encoder: summarize masks over time per lead+mask channel
        self.mask_mlp = nn.Sequential(
            nn.Linear(in_leads * mask_ch_per_lead, mask_mlp_dim),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(mask_mlp_dim, mask_mlp_dim),
            nn.GELU(),
        )

        self.proj = nn.Sequential(
            nn.Linear(2 * lstm_hidden + mask_mlp_dim, 2 * lstm_hidden),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(2 * lstm_hidden, emb_dim),
        )

    def forward(self, x):
        # x: (B,12,6,256)
        b, l, c, t = x.shape
        assert l == self.in_leads and c == 6

        waves = x[:, :, 0:3, :]   # (B,12,3,T)
        masks = x[:, :, 3:6, :]   # (B,12,3,T)

        # gate waveforms (if missing wave => mask ~0 => waveform suppressed)
        waves = waves * masks

        # conv expects (B,C,T)
        waves = waves.reshape(b, l * 3, t)  # (B,36,T)

        z = self.conv(waves)        # (B,F,T')
        z = z.transpose(1, 2)       # (B,T',F)
        z = self.pre_lstm_ln(z)     # stabilize LSTM

        z, _ = self.lstm(z)         # (B,T',2H)
        pooled = self.pool(z)       # (B,2H)

        # mask summary: mean over time => (B,12,3)
        mask_sum = masks.mean(dim=-1).reshape(b, l * 3)  # (B,36)
        mask_feat = self.mask_mlp(mask_sum)              # (B,mask_mlp_dim)

        feat = torch.cat([pooled, mask_feat], dim=1)
        emb = self.proj(feat)
        emb = F.normalize(emb, p=2, dim=1)
        return emb, feat

# V3

def _norm_1d(num_channels: int, kind: str = "group", num_groups: int = 8) -> nn.Module:
    kind = kind.lower()
    if kind == "batch":
        return nn.BatchNorm1d(num_channels)
    if kind == "instance":
        return nn.InstanceNorm1d(num_channels, affine=True)
    g = min(num_groups, num_channels)
    while num_channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, num_channels)


class ConvAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 7,
        s: int = 1,
        p: Optional[int] = None,
        norm: str = "group",
        act: str = "silu",
        dropout: float = 0.0,
        bias: bool = False,
        groups: int = 1,
        dilation: int = 1,
    ):
        super().__init__()
        if p is None:
            # same padding for dilation
            p = (k // 2) * dilation
        self.conv = nn.Conv1d(
            in_ch, out_ch,
            kernel_size=k, stride=s, padding=p,
            bias=bias, groups=groups, dilation=dilation
        )
        self.norm = _norm_1d(out_ch, kind=norm)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        a = act.lower()
        if a == "relu":
            self.act = nn.ReLU(inplace=True)
        elif a == "gelu":
            self.act = nn.GELU()
        else:
            self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        return x


class ResBlock1D(nn.Module):
    def __init__(self, ch: int, norm: str = "group", act: str = "silu", dropout: float = 0.0, k: int = 7):
        super().__init__()
        self.c1 = ConvAct(ch, ch, k=k, s=1, norm=norm, act=act, dropout=dropout)
        self.c2 = ConvAct(ch, ch, k=k, s=1, norm=norm, act=act, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.c2(self.c1(x))


class ResBlockDown(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 2,
        norm: str = "group",
        act: str = "silu",
        dropout: float = 0.0,
        k: int = 7,
    ):
        super().__init__()
        self.c1 = ConvAct(in_ch, out_ch, k=k, s=stride, norm=norm, act=act, dropout=dropout)
        self.c2 = ConvAct(out_ch, out_ch, k=k, s=1, norm=norm, act=act, dropout=dropout)

        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(x)
        h = self.c2(h)
        return h + self.skip(x)


class AttnPool1D(nn.Module):
    """
    Attention pooling over time:
      weights = softmax(v^T tanh(Wx))
      pooled = sum_t weights_t * x_t
    Input: (B, T, C)
    Output: (B, C)
    """
    def __init__(self, dim: int, attn_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.tanh(self.proj(x))          # (B,T,A)
        a = self.v(a).squeeze(-1)             # (B,T)
        w = torch.softmax(a, dim=1)           # (B,T)
        w = self.drop(w)
        return (x * w.unsqueeze(-1)).sum(dim=1)  # (B,C)


@dataclass
class MetricOutput:
    embedding: torch.Tensor
    feat_seq: torch.Tensor


# =========================
# V3 building blocks
# =========================
class SE1D(nn.Module):
    """Squeeze-Excite for (B,C,T)."""
    def __init__(self, ch: int, se_ratio: float = 0.25):
        super().__init__()
        hidden = max(8, int(round(ch * se_ratio)))
        self.fc1 = nn.Linear(ch, hidden)
        self.fc2 = nn.Linear(hidden, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,C,T)
        s = x.mean(dim=2)           # (B,C)
        s = F.silu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s.unsqueeze(-1)


class InceptionStem1D(nn.Module):
    """
    Multi-scale stem: parallel convs with different kernel sizes, then 1x1 fuse.
    Good for ECG where relevant patterns exist at multiple temporal scales.
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        ks: Tuple[int, int, int] = (5, 9, 15),
        norm: str = "group",
        act: str = "silu",
        dropout: float = 0.0,
    ):
        super().__init__()
        b = out_ch // 3
        c1 = b
        c2 = b
        c3 = out_ch - (c1 + c2)

        self.p1 = ConvAct(in_ch, c1, k=ks[0], s=1, norm=norm, act=act, dropout=dropout)
        self.p2 = ConvAct(in_ch, c2, k=ks[1], s=1, norm=norm, act=act, dropout=dropout)
        self.p3 = ConvAct(in_ch, c3, k=ks[2], s=1, norm=norm, act=act, dropout=dropout)
        self.fuse = ConvAct(out_ch, out_ch, k=1, s=1, p=0, norm=norm, act=act, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.p1(x), self.p2(x), self.p3(x)], dim=1)
        return self.fuse(h)


class ResBlock1D_SE(nn.Module):
    """Residual block with depthwise-separable conv + SE."""
    def __init__(
        self,
        ch: int,
        k: int = 7,
        norm: str = "group",
        act: str = "silu",
        dropout: float = 0.0,
        se_ratio: float = 0.25,
    ):
        super().__init__()
        # depthwise
        self.dw1 = ConvAct(ch, ch, k=k, s=1, norm=norm, act=act, dropout=dropout, groups=ch)
        self.pw1 = ConvAct(ch, ch, k=1, s=1, p=0, norm=norm, act=act, dropout=dropout)

        self.dw2 = ConvAct(ch, ch, k=k, s=1, norm=norm, act=act, dropout=dropout, groups=ch)
        self.pw2 = ConvAct(ch, ch, k=1, s=1, p=0, norm=norm, act=act, dropout=dropout)

        self.se = SE1D(ch, se_ratio=se_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw1(self.dw1(x))
        h = self.pw2(self.dw2(h))
        h = self.se(h)
        return x + h


class ResBlockDilated_SE(nn.Module):
    """Dilated residual block + SE for larger receptive field."""
    def __init__(
        self,
        ch: int,
        k: int = 7,
        dilation: int = 2,
        norm: str = "group",
        act: str = "silu",
        dropout: float = 0.0,
        se_ratio: float = 0.25,
    ):
        super().__init__()
        self.c1 = ConvAct(ch, ch, k=k, s=1, norm=norm, act=act, dropout=dropout, dilation=dilation)
        self.c2 = ConvAct(ch, ch, k=k, s=1, norm=norm, act=act, dropout=dropout, dilation=dilation)
        self.se = SE1D(ch, se_ratio=se_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c2(self.c1(x))
        h = self.se(h)
        return x + h


class MHAttnPool1D(nn.Module):
    """
    Multi-head attention pooling:
      Uses a learned query per head to attend over time, then concatenates heads.
    Input: (B,T,C)
    Output: (B,C)
    """
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Parameter(torch.randn(num_heads, self.head_dim))  # (H, Dh)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,T,C)
        B, T, C = x.shape
        k = self.k(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B,H,T,Dh)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B,H,T,Dh)

        q = self.q.unsqueeze(0).unsqueeze(2)  # (1,H,1,Dh)
        attn = (q * k).sum(dim=-1) / (self.head_dim ** 0.5)  # (B,H,T)
        w = torch.softmax(attn, dim=-1)
        w = self.drop(w)

        pooled = (w.unsqueeze(-1) * v).sum(dim=2)  # (B,H,Dh)
        pooled = pooled.reshape(B, C)              # (B,C)
        return self.out(pooled)


# =========================
# V3 model
# =========================
class ECGConvBiLSTMEmbedderV3(nn.Module):
    """
    V3 (signature-compatible with your v2 scripts):

    Accepts kwargs used by ConvBiLSTMEmbedderV2:
      - in_leads, seq_len, emb_dim, conv_widths, p_drop, lstm_hidden, lstm_layers
    while keeping the V3 architecture:
      - Inception stem + SE residual blocks + dilated context + BiLSTM
      - optional Transformer encoder
      - MH attention pooling
      - projection -> L2 normalized embedding

    Input supported:
      - (B, in_leads, in_ch_per_lead, seq_len)  e.g. (B,12,6,256)
      - (B, C, L) if you explicitly feed it like that (C must match in_channels)
    """

    def __init__(
        self,
        # ---- v2-compatible args ----
        in_leads: int = 12,
        in_ch_per_lead: int = 6,   # your data has 6 channels per lead
        seq_len: int = 256,
        emb_dim: int = 128,
        conv_widths: Tuple[int, ...] = (128, 192, 256),
        lstm_hidden: int = 192,
        lstm_layers: int = 2,
        p_drop: float = 0.15,

        # ---- optional overrides for V3 (you can ignore these and just use v2 knobs) ----
        norm: str = "group",
        act: str = "silu",
        se_ratio: float = 0.25,
        kernel_size: int = 9,
        use_transformer: bool = True,
        tf_layers: int = 2,
        tf_heads: int = 4,
        tf_ff_mult: float = 4.0,
        pool_heads: int = 4,
        proj_hidden: int = 512,

        # allow explicit override if you ever want (not needed for your current pipeline)
        channel_mults: Optional[List[int]] = None,
        base_channels: Optional[int] = None,
        num_down: Optional[int] = None,
    ):
        super().__init__()

        self.in_leads = int(in_leads)
        self.in_ch_per_lead = int(in_ch_per_lead)
        self.seq_len = int(seq_len)

        # V3 expects conv1d input channels; your data is (leads * channels_per_lead)
        self.in_channels = self.in_leads * self.in_ch_per_lead

        # Map v2 naming -> v3 naming
        self.embedding_dim = int(emb_dim)
        self.dropout = float(p_drop)
        self.lstm_hidden = int(lstm_hidden)
        self.lstm_layers = int(lstm_layers)
        self.lstm_dropout = float(p_drop)  # consistent with v2 intent

        self.norm = str(norm)
        self.act = str(act)
        self.se_ratio = float(se_ratio)
        self.kernel_size = int(kernel_size)

        self.use_transformer = bool(use_transformer)
        self.tf_layers = int(tf_layers)
        self.tf_heads = int(tf_heads)
        self.tf_ff_mult = float(tf_ff_mult)
        self.pool_heads = int(pool_heads)
        self.proj_hidden = int(proj_hidden)

        # ---- derive base_channels / channel_mults / num_down from conv_widths ----
        conv_widths = tuple(int(x) for x in conv_widths)
        if len(conv_widths) == 0:
            raise ValueError("conv_widths must be non-empty")

        if base_channels is None:
            base_channels = conv_widths[0]
        self.base_channels = int(base_channels)

        if num_down is None:
            num_down = len(conv_widths)
        self.num_down = int(num_down)

        if channel_mults is None:
            # convert absolute widths -> multipliers relative to base_channels
            # e.g. base=128, widths=(128,192,256) => mults=(1,2,2) or (1,1,2) depending.
            # We round to nearest int >=1.
            cm = []
            for w in conv_widths[: self.num_down]:
                m = int(round(float(w) / float(self.base_channels)))
                cm.append(max(1, m))
            channel_mults = cm

        # ensure length
        if len(channel_mults) < self.num_down:
            channel_mults = list(channel_mults) + [channel_mults[-1]] * (self.num_down - len(channel_mults))
        channel_mults = list(channel_mults[: self.num_down])
        self.channel_mults = channel_mults

        # --- Multi-scale stem (your "nice" part stays) ---
        self.stem = InceptionStem1D(
            in_ch=self.in_channels,
            out_ch=self.base_channels,
            ks=(5, 9, 15),
            norm=self.norm,
            act=self.act,
            dropout=self.dropout,
        )

        # --- Downsampling trunk with SE + dilation context (kept exactly) ---
        blocks: List[nn.Module] = []
        in_ch = self.base_channels
        for i in range(self.num_down):
            out_ch = self.base_channels * self.channel_mults[i]
            blocks.append(
                ResBlockDown(
                    in_ch, out_ch,
                    stride=2,
                    norm=self.norm,
                    act=self.act,
                    dropout=self.dropout,
                    k=self.kernel_size,
                )
            )
            blocks.append(
                ResBlock1D_SE(
                    out_ch,
                    k=self.kernel_size,
                    norm=self.norm,
                    act=self.act,
                    dropout=self.dropout,
                    se_ratio=self.se_ratio,
                )
            )

            # dilation context blocks
            dil = 2 if i >= 1 else 1
            if dil > 1:
                blocks.append(
                    ResBlockDilated_SE(
                        out_ch,
                        k=self.kernel_size,
                        dilation=dil,
                        norm=self.norm,
                        act=self.act,
                        dropout=self.dropout,
                        se_ratio=self.se_ratio,
                    )
                )

            in_ch = out_ch

        self.conv_enc = nn.Sequential(*blocks)
        self.conv_out_ch = in_ch

        # --- BiLSTM ---
        self.to_lstm = nn.Linear(self.conv_out_ch, self.conv_out_ch)

        self.bilstm = nn.LSTM(
            input_size=self.conv_out_ch,
            hidden_size=self.lstm_hidden,
            num_layers=self.lstm_layers,
            dropout=self.lstm_dropout if self.lstm_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.seq_dim = 2 * self.lstm_hidden

        # --- Optional Transformer ---
        if self.use_transformer:
            ff_dim = int(round(self.seq_dim * self.tf_ff_mult))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=self.seq_dim,
                nhead=self.tf_heads,
                dim_feedforward=ff_dim,
                dropout=self.dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=self.tf_layers)
        else:
            self.transformer = nn.Identity()

        # --- Pooling + projection (kept "nice") ---
        self.pool = MHAttnPool1D(self.seq_dim, num_heads=self.pool_heads, dropout=self.dropout)

        self.proj = nn.Sequential(
            nn.Linear(self.seq_dim, self.proj_hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(self.dropout) if self.dropout > 0 else nn.Identity(),
            nn.Linear(self.proj_hidden, self.embedding_dim),
        )

    def get_model_kwargs(self) -> Dict[str, Any]:
        # Return in the same "v2-style" keys so your eval rebuild works naturally.
        return {
            "in_leads": self.in_leads,
            "in_ch_per_lead": self.in_ch_per_lead,
            "seq_len": self.seq_len,
            "emb_dim": self.embedding_dim,
            "conv_widths": tuple(int(self.base_channels * m) for m in self.channel_mults),
            "lstm_hidden": self.lstm_hidden,
            "lstm_layers": self.lstm_layers,
            "p_drop": self.dropout,

            # v3 extras (optional)
            "norm": self.norm,
            "act": self.act,
            "se_ratio": self.se_ratio,
            "kernel_size": self.kernel_size,
            "use_transformer": self.use_transformer,
            "tf_layers": self.tf_layers,
            "tf_heads": self.tf_heads,
            "tf_ff_mult": self.tf_ff_mult,
            "pool_heads": self.pool_heads,
            "proj_hidden": self.proj_hidden,
        }

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Support both:
        #  (B,12,6,256) -> reshape to (B,72,256)
        #  (B,C,L) already
        if x.ndim == 4:
            B, Ld, Ch, T = x.shape
            if (Ld != self.in_leads) or (Ch != self.in_ch_per_lead) or (T != self.seq_len):
                raise ValueError(f"Expected (B,{self.in_leads},{self.in_ch_per_lead},{self.seq_len}) got {tuple(x.shape)}")
            x = x.reshape(B, Ld * Ch, T)
        elif x.ndim == 3:
            # assume (B,C,L)
            if x.shape[1] != self.in_channels:
                raise ValueError(f"Expected x.shape[1]=={self.in_channels} channels, got {x.shape[1]}")
        else:
            raise ValueError(f"Expected x.ndim in {{3,4}}, got {x.ndim}")

        h = self.stem(x)          # (B,C,L)
        h = self.conv_enc(h)      # (B,C,T')

        h = h.transpose(1, 2).contiguous()   # (B,T',C)
        h = self.to_lstm(h)

        feat_seq, _ = self.bilstm(h)         # (B,T',seq_dim)
        feat_seq = self.transformer(feat_seq)

        pooled = self.pool(feat_seq)         # (B,seq_dim)
        emb = self.proj(pooled)              # (B,D)
        emb = F.normalize(emb, p=2, dim=1)
        return feat_seq, emb

    def forward(self, x: torch.Tensor):
        feat_seq, emb = self.encode(x)
        # match your other embedder outputs: (z, feat_seq)
        return emb, feat_seq
