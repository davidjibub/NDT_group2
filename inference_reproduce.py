from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from brats_inpainting_dataloader import (
    SampleRef,
    build_sample_arrays,
    compose_pred_full,
)
from paper_unet3d import PaperUNet3D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paper-faithful inpainting inference.")
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="outputs/inference")
    parser.add_argument("--healthy-mask-id", default="healthy")
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def crop_slices(
    shape: tuple[int, int, int],
    crop_size: tuple[int, int, int],
) -> tuple[slice, slice, slice]:
    slices = []
    for current, target in zip(shape, crop_size, strict=True):
        start = (current - target) // 2
        slices.append(slice(start, start + target))
    return tuple(slices)  # type: ignore[return-value]


def healthy_mask_path(case_dir: Path, case_id: str, healthy_mask_id: str) -> Path:
    if healthy_mask_id == "healthy":
        return case_dir / f"{case_id}-mask-healthy.nii.gz"
    if healthy_mask_id.startswith("healthy-v"):
        suffix = healthy_mask_id.removeprefix("healthy-")
        return case_dir / f"{case_id}-mask-healthy-{suffix}.nii.gz"
    raise ValueError(f"Unsupported healthy_mask_id: {healthy_mask_id}")


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device)
    except TypeError:
        return torch.load(path, map_location=device)


def infer_base_channels(checkpoint: dict, fallback: int = 32) -> int:
    args = checkpoint.get("args") or {}
    return int(args.get("base_channels") or fallback)


def main() -> None:
    args = parse_args()
    case_dir = Path(args.case_dir)
    case_id = case_dir.name
    checkpoint_path = Path(args.checkpoint)
    device = torch.device(args.device)
    crop_size = (208, 208, 144)

    sample = SampleRef(
        case_id=case_id,
        case_dir=case_dir,
        healthy_mask_path=healthy_mask_path(case_dir, case_id, args.healthy_mask_id),
        healthy_mask_id=args.healthy_mask_id,
        unhealthy_mask_path=case_dir / f"{case_id}-mask-unhealthy.nii.gz",
    )
    arrays = build_sample_arrays(sample, crop_size=crop_size, void_value=-1.0)
    x = torch.from_numpy(arrays["x"]).unsqueeze(0).to(device)
    target = torch.from_numpy(arrays["target"]).unsqueeze(0).to(device)
    healthy_mask = torch.from_numpy(arrays["healthy_mask"]).unsqueeze(0).to(device)
    union_mask = torch.from_numpy(arrays["union_mask"]).unsqueeze(0).to(device)

    checkpoint = load_checkpoint(checkpoint_path, device)
    base_channels = args.base_channels or infer_base_channels(checkpoint)
    model = PaperUNet3D(base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        pred_raw = model(x)
        pred_full = compose_pred_full(pred_raw, x, union_mask)

    abs_error = torch.abs(pred_full - target)
    healthy = healthy_mask.to(dtype=abs_error.dtype)
    mae_healthy = (abs_error * healthy).sum() / healthy.sum().clamp_min(1.0)

    pred_crop_norm = pred_full[0, 0].detach().cpu().numpy().astype(np.float32)
    pred_crop_norm = np.clip(pred_crop_norm, -1.0, 1.0)

    t1n_path = case_dir / f"{case_id}-t1n.nii.gz"
    t1n_img = nib.load(str(t1n_path))
    t1n_raw = np.asarray(t1n_img.get_fdata(dtype=np.float32))
    max_intensity = float(np.max(t1n_raw))
    pred_crop_raw = ((pred_crop_norm + 1.0) * 0.5 * max_intensity).astype(np.float32)

    stitched = t1n_raw.copy()
    slices = crop_slices(t1n_raw.shape, crop_size)
    union_crop = arrays["union_mask"][0].astype(bool)
    crop_region = stitched[slices]
    crop_region[union_crop] = pred_crop_raw[union_crop]
    stitched[slices] = crop_region

    output_dir = Path(args.output_dir) / case_id
    output_dir.mkdir(parents=True, exist_ok=True)
    header = t1n_img.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(
        nib.Nifti1Image(stitched.astype(np.float32), t1n_img.affine, header),
        str(output_dir / f"{case_id}-t1n-inference.nii.gz"),
    )
    nib.save(
        nib.Nifti1Image(pred_crop_raw, t1n_img.affine, header),
        str(output_dir / f"{case_id}-pred-crop-raw.nii.gz"),
    )

    summary = {
        "case_id": case_id,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "base_channels": base_channels,
        "healthy_mask_id": args.healthy_mask_id,
        "max_intensity": max_intensity,
        "mae_healthy_norm": float(mae_healthy.detach().cpu()),
        "pred_crop_norm_min": float(pred_crop_norm.min()),
        "pred_crop_norm_max": float(pred_crop_norm.max()),
        "output_inference": str(output_dir / f"{case_id}-t1n-inference.nii.gz"),
        "output_pred_crop": str(output_dir / f"{case_id}-pred-crop-raw.nii.gz"),
    }
    (output_dir / "inference_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
