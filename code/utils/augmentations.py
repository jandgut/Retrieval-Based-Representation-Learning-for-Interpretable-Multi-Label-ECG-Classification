import torch
import math
from dataclasses import dataclass


@dataclass
class AugConfig:
    amp_min: float = 0.9
    amp_max: float = 1.1
    noise_std: float = 0.0075
    shift_max: int = 8
    baseline_amp: float = 0.02
    baseline_freq_min: float = 0.5
    baseline_freq_max: float = 2.0

    # wave dropout probabilities
    p_drop_wave: float = 0.00          # drop P (and PR if present)
    t_drop_wave: float = 0.00          # drop T (and ST if present)

    # lead dropout
    p_drop_lead: float = 0.0
    max_leads_drop: int = 2


class ECGTwoViewAugment:
    """
    Input x: (12, C, 256) float32

    Supported layouts:

    A) With masks (waves + masks):
      - C=6  : waves=[P,QRS,T], masks=[mP,mQRS,mT]
      - C=10 : waves=[P,PR,QRS,ST,T], masks=[mP,mPR,mQRS,mST,mT]
      Convention: first half are waves, second half are masks.

    B) Without masks (waves only):
      - C=3  : waves=[P,QRS,T]
      - C=5  : waves=[P,PR,QRS,ST,T]

    Dropout consistency:
      - Drop P => also drop PR (if present)
      - Drop T => also drop ST (if present)
    """
    def __init__(self, cfg: AugConfig):
        self.cfg = cfg

    def _rand_uniform(self, a, b, device):
        return (b - a) * torch.rand((), device=device) + a

    def _roll(self, x, shift):
        if shift == 0:
            return x
        return torch.roll(x, shifts=int(shift), dims=-1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3 and x.shape[0] == 12 and x.shape[2] == 256, f"got {x.shape}"
        C = int(x.shape[1])

        # Determine layout
        if C in (6, 10):
            has_masks = True
            n_w = C // 2
        elif C in (3, 5):
            has_masks = False
            n_w = C
        else:
            raise AssertionError(f"Expected C in (3,5,6,10), got {C}")

        device = x.device
        y = x.clone()

        if has_masks:
            waves = y[:, 0:n_w, :]           # (12,n_w,256)
            masks = y[:, n_w:2 * n_w, :]     # (12,n_w,256)
            waves = waves * masks            # keep consistency
        else:
            waves = y[:, 0:n_w, :]
            masks = None

        # 1) random amplitude scaling
        scale = self._rand_uniform(self.cfg.amp_min, self.cfg.amp_max, device)
        waves = waves * scale

        # 2) baseline wander
        if self.cfg.baseline_amp > 0:
            t = torch.linspace(0, 1, waves.shape[-1], device=device)
            freq = self._rand_uniform(self.cfg.baseline_freq_min, self.cfg.baseline_freq_max, device)
            phase = self._rand_uniform(0.0, 2 * math.pi, device)
            baseline = self.cfg.baseline_amp * torch.sin(2 * math.pi * freq * t + phase)  # (256,)
            waves = waves + baseline[None, None, :]

        # 3) gaussian noise
        if self.cfg.noise_std > 0:
            waves = waves + self.cfg.noise_std * torch.randn_like(waves)

        # 4) time shift (waves and masks together)
        if self.cfg.shift_max > 0:
            shift = int(torch.randint(-self.cfg.shift_max, self.cfg.shift_max + 1, (1,), device=device).item())
            waves = self._roll(waves, shift)
            if has_masks:
                masks = self._roll(masks, shift)

        # Channel indices by wave layout
        # n_w == 3: [P,QRS,T]
        # n_w == 5: [P,PR,QRS,ST,T]
        if n_w == 3:
            IDX_P, IDX_QRS, IDX_T = 0, 1, 2
            IDX_PR, IDX_ST = None, None
        else:
            IDX_P, IDX_PR, IDX_QRS, IDX_ST, IDX_T = 0, 1, 2, 3, 4

        def _zero_wave_and_mask(idx: int):
            waves[:, idx, :] = 0.0
            if has_masks:
                masks[:, idx, :] = 0.0

        # 5) wave dropout with dependency rules:
        # Drop P => also drop PR (if present)
        if torch.rand((), device=device).item() < self.cfg.p_drop_wave:
            _zero_wave_and_mask(IDX_P)
            if IDX_PR is not None:
                _zero_wave_and_mask(IDX_PR)

        # Drop T => also drop ST (if present)
        if torch.rand((), device=device).item() < self.cfg.t_drop_wave:
            _zero_wave_and_mask(IDX_T)
            if IDX_ST is not None:
                _zero_wave_and_mask(IDX_ST)

        # 6) lead dropout
        if torch.rand((), device=device).item() < self.cfg.p_drop_lead:
            n_drop = int(torch.randint(1, self.cfg.max_leads_drop + 1, (1,), device=device).item())
            drop_leads = torch.randperm(12, device=device)[:n_drop]
            waves[drop_leads, :, :] = 0.0
            if has_masks:
                masks[drop_leads, :, :] = 0.0

        # Write back
        if has_masks:
            y[:, 0:n_w, :] = waves
            y[:, n_w:2 * n_w, :] = masks
        else:
            y[:, 0:n_w, :] = waves

        return y
