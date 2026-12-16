"""PID (Placeholder Idling Decay) identity regularization loss for Phase 2 training.

Enforces w_t -> 1 and k_t -> 0 on idle/background-noise time slices so RWKV-7
learns an approximate identity state update S_t ~= S_{t-1} even if subtle
background noise leaks past the front-end silence gate.
"""

from __future__ import annotations

import numpy as np


def compute_pid_regularization_numpy(
    w_decay: np.ndarray,
    k_write: np.ndarray,
    idle_mask: np.ndarray,
    lambda_w: float = 1.0,
    lambda_k: float = 0.5,
) -> float:
    """Reference NumPy implementation of L_PID for unit tests & diagnostics.

    Args:
        w_decay: Decay gate values in (0, 1], shape [..., T, C].
        k_write: Key write vectors, shape [..., T, C].
        idle_mask: Boolean or {0,1} mask marking idle/noise steps, shape [..., T].
    """
    mask = idle_mask.astype(np.float64)[..., None]
    denom = float(np.sum(mask)) * float(w_decay.shape[-1])
    if denom <= 0.0:
        return 0.0
    loss_w = float(np.sum(mask * np.square(1.0 - w_decay.astype(np.float64))))
    loss_k = float(np.sum(mask * np.square(k_write.astype(np.float64))))
    return (lambda_w * loss_w + lambda_k * loss_k) / denom


def compute_pid_regularization_torch(
    w_decay: object,
    k_write: object,
    idle_mask: object,
    lambda_w: float = 1.0,
    lambda_k: float = 0.5,
) -> object:
    """PyTorch differentiable L_PID loss for Stage 2.3 fine-tuning (lazy torch import)."""
    import torch

    mask = idle_mask.to(dtype=w_decay.dtype).unsqueeze(-1)  # type: ignore[attr-defined]
    denom = mask.sum() * w_decay.shape[-1]  # type: ignore[attr-defined]
    if float(denom.item()) <= 0.0:
        return torch.zeros((), device=w_decay.device, dtype=w_decay.dtype)  # type: ignore[attr-defined]
    loss_w = (mask * (1.0 - w_decay).pow(2)).sum()  # type: ignore[operator]
    loss_k = (mask * k_write.pow(2)).sum()  # type: ignore[attr-defined]
    return (lambda_w * loss_w + lambda_k * loss_k) / denom
