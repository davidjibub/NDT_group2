from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def masked_mae_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    mask = mask.to(device=pred.device, dtype=pred.dtype)
    return (torch.abs(pred - target) * mask).sum() / mask.sum().clamp_min(eps)


class SSIM3DLoss(nn.Module):
    def __init__(
        self,
        window_size: int = 3,
        data_range: float = 2.0,
        k1: float = 0.01,
        k2: float = 0.03,
    ) -> None:
        super().__init__()
        if window_size < 1 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer.")
        self.window_size = window_size
        self.data_range = float(data_range)
        self.k1 = float(k1)
        self.k2 = float(k2)
        window = torch.ones(1, 1, window_size, window_size, window_size)
        window = window / float(window.numel())
        self.register_buffer("window", window)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return ssim3d_loss(
            pred,
            target,
            window=self.window,
            data_range=self.data_range,
            k1=self.k1,
            k2=self.k2,
        )


def ssim3d_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    window: torch.Tensor | None = None,
    window_size: int = 3,
    data_range: float = 2.0,
    k1: float = 0.01,
    k2: float = 0.03,
) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"pred and target shape mismatch: {pred.shape} vs {target.shape}")
    if pred.ndim != 5:
        raise ValueError(f"Expected [B, C, D, H, W], got {pred.shape}")

    channels = pred.shape[1]
    if window is None:
        window = torch.ones(
            1,
            1,
            window_size,
            window_size,
            window_size,
            device=pred.device,
            dtype=pred.dtype,
        )
        window = window / float(window.numel())
    else:
        window = window.to(device=pred.device, dtype=pred.dtype)
        window_size = int(window.shape[-1])

    weight = window.expand(channels, 1, window_size, window_size, window_size)
    padding = window_size // 2
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    mu_pred = F.conv3d(pred, weight, padding=padding, groups=channels)
    mu_target = F.conv3d(target, weight, padding=padding, groups=channels)
    mu_pred_sq = mu_pred.square()
    mu_target_sq = mu_target.square()
    mu_pred_target = mu_pred * mu_target

    sigma_pred_sq = F.conv3d(pred * pred, weight, padding=padding, groups=channels) - mu_pred_sq
    sigma_target_sq = F.conv3d(target * target, weight, padding=padding, groups=channels) - mu_target_sq
    sigma_pred_target = F.conv3d(pred * target, weight, padding=padding, groups=channels) - mu_pred_target

    numerator = (2.0 * mu_pred_target + c1) * (2.0 * sigma_pred_target + c2)
    denominator = (mu_pred_sq + mu_target_sq + c1) * (sigma_pred_sq + sigma_target_sq + c2)
    ssim_map = numerator / denominator.clamp_min(torch.finfo(pred.dtype).eps)
    return 1.0 - ssim_map.mean()


def paper_inpainting_loss(
    pred_full: torch.Tensor,
    target: torch.Tensor,
    healthy_mask: torch.Tensor,
    lambda_mae: float = 1.0,
    lambda_ssim: float = 1.0,
    ssim_loss_fn: nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    mae = masked_mae_loss(pred_full, target, healthy_mask)
    if ssim_loss_fn is None:
        ssim = ssim3d_loss(pred_full, target)
    else:
        ssim = ssim_loss_fn(pred_full, target)
    total = float(lambda_mae) * mae + float(lambda_ssim) * ssim
    return total, {"mae_healthy": mae.detach(), "ssim_loss": ssim.detach()}
