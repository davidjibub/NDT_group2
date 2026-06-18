from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
from torchmetrics.image import StructuralSimilarityIndexMeasure


def percentile_clip(
    input_array: np.ndarray,
    reference_array: np.ndarray | None = None,
    p_min: float = 0.5,
    p_max: float = 99.5,
    strictly_positive: bool = True,
) -> np.ndarray:
    if reference_array is None:
        reference_array = input_array

    reference_array = np.asarray(reference_array)
    input_array = np.asarray(input_array)
    valid_ref = reference_array[np.isfinite(reference_array)]
    if valid_ref.size == 0:
        raise ValueError("Reference array has no finite values.")

    v_min, v_max = np.percentile(valid_ref, [p_min, p_max])
    if strictly_positive and v_min < 0:
        v_min = 0.0
    if v_max <= v_min:
        v_max = v_min + 1e-8

    output = np.clip(input_array, v_min, v_max)
    return ((output - v_min) / (v_max - v_min)).astype(np.float32)


@dataclass
class HealthyMaskMetricComputer:
    device: torch.device

    def __post_init__(self) -> None:
        self.ssim_metric = StructuralSimilarityIndexMeasure(
            data_range=1.0,
            return_full_image=True,
        ).to(self.device)

    def compute(
        self,
        gt_image: np.ndarray,
        prediction: np.ndarray,
        healthy_mask: np.ndarray,
    ) -> Dict[str, float]:
        if gt_image.shape != prediction.shape or gt_image.shape != healthy_mask.shape:
            raise ValueError(
                f"Shape mismatch: gt={gt_image.shape}, pred={prediction.shape}, "
                f"mask={healthy_mask.shape}"
            )

        mask = healthy_mask.astype(bool)
        if int(mask.sum()) == 0:
            raise ValueError("Healthy mask is empty.")

        gt_infill = gt_image * mask
        pred_infill = prediction * mask
        reference = gt_image[~mask]
        if reference.size == 0:
            reference = gt_image

        gt_norm = percentile_clip(gt_infill, reference_array=reference)
        pred_norm = percentile_clip(pred_infill, reference_array=reference)

        gt_tensor = torch.as_tensor(gt_norm, dtype=torch.float32, device=self.device)[None, None]
        pred_tensor = torch.as_tensor(pred_norm, dtype=torch.float32, device=self.device)[None, None]
        mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=self.device)[None, None]

        with torch.no_grad():
            ssim_result = self.ssim_metric(preds=pred_tensor, target=gt_tensor)
            if isinstance(ssim_result, tuple):
                _, ssim_full_image = ssim_result
                ssim_value = ssim_full_image[mask_tensor].mean()
            else:
                ssim_value = ssim_result

            gt_masked = gt_tensor[mask_tensor]
            pred_masked = pred_tensor[mask_tensor]
            mse_value = torch.mean((pred_masked - gt_masked).square())
            mse_float = float(mse_value.detach().cpu())
            psnr_float = float("inf") if mse_float == 0 else float(10.0 * math.log10(1.0 / mse_float))

        return {
            "ssim": float(ssim_value.detach().cpu()),
            "psnr": psnr_float,
            "mse": mse_float,
        }
