from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from brats_inpainting_dataloader import SampleRef, build_sample_arrays, compose_pred_full  # noqa: E402
from metrics_common import HealthyMaskMetricComputer  # noqa: E402
from paper_unet3d import PaperUNet3D  # noqa: E402


DEFAULT_DATASET_ROOT = PROJECT_ROOT / "BraTS_1000_200_51"
DEFAULT_RUN_DIR = PROJECT_ROOT / "server_results" / "reproduce_2511_20202"
DEFAULT_RESULTS_DIR = DEFAULT_RUN_DIR / "results"
DEFAULT_CROP_SIZE = (208, 208, 144)


@dataclass(frozen=True)
class CheckpointInfo:
    epoch: int
    path: Path
    name: str


@dataclass(frozen=True)
class CaseInfo:
    split: str
    case_id: str
    case_dir: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate every-10-epoch PaperUNet3D checkpoints on BraTS val/test healthy masks."
    )
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--checkpoint-epochs", default="10,20,30,40,50,60")
    parser.add_argument("--limit-cases", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--metrics-device", default="cpu")
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast for faster model inference.")
    parser.add_argument("--disable-tf32", action="store_true", help="Disable TF32 matmul/cuDNN on CUDA.")
    parser.add_argument("--disable-cudnn-benchmark", action="store_true", help="Disable cuDNN benchmark.")
    parser.add_argument("--skip-representatives", action="store_true", help="Only write CSV metrics; do not save best/median/worst NIfTI files.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def parse_epoch_list(text: str) -> set[int]:
    epochs = set()
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        epochs.add(int(item))
    if not epochs:
        raise ValueError("--checkpoint-epochs did not contain any epochs.")
    return epochs


def checkpoint_epoch(path: Path) -> int:
    match = re.search(r"epoch_(\d+)\.pt$", path.name)
    if match is None:
        raise ValueError(f"Cannot parse epoch from checkpoint name: {path.name}")
    return int(match.group(1))


def discover_checkpoints(run_dir: Path, epochs: set[int]) -> list[CheckpointInfo]:
    checkpoint_dir = run_dir / "checkpoints"
    checkpoints = []
    for path in sorted(checkpoint_dir.glob("epoch_*.pt"), key=checkpoint_epoch):
        epoch = checkpoint_epoch(path)
        if epoch in epochs:
            checkpoints.append(CheckpointInfo(epoch=epoch, path=path, name=path.name))
    missing = sorted(epochs - {item.epoch for item in checkpoints})
    if missing:
        raise FileNotFoundError(f"Missing checkpoint epochs under {checkpoint_dir}: {missing}")
    return checkpoints


def read_split_case_ids(dataset_root: Path, split: str) -> list[str]:
    split_file = dataset_root / "split" / f"{split}_ids.txt"
    if split_file.is_file():
        case_ids = [
            line.strip()
            for line in split_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        split_dir = dataset_root / split
        case_ids = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
    return case_ids


def discover_cases(dataset_root: Path, split: str, limit_cases: int | None) -> list[CaseInfo]:
    split_dir = dataset_root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    cases = [CaseInfo(split=split, case_id=case_id, case_dir=split_dir / case_id) for case_id in read_split_case_ids(dataset_root, split)]
    if limit_cases is not None:
        cases = cases[:limit_cases]
    return cases


def crop_slices(shape: tuple[int, int, int], crop_size: tuple[int, int, int]) -> tuple[slice, slice, slice]:
    slices = []
    for current, target in zip(shape, crop_size, strict=True):
        if current < target:
            raise ValueError(f"Cannot crop shape {shape} to {crop_size}.")
        start = (current - target) // 2
        slices.append(slice(start, start + target))
    return tuple(slices)  # type: ignore[return-value]


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def infer_base_channels(checkpoint: dict, fallback: int = 32) -> int:
    args = checkpoint.get("args") or {}
    return int(args.get("base_channels") or fallback)


def load_model(checkpoint_info: CheckpointInfo, device: torch.device, base_channels: int | None) -> PaperUNet3D:
    checkpoint = load_checkpoint(checkpoint_info.path, device)
    channels = base_channels or infer_base_channels(checkpoint)
    model = PaperUNet3D(base_channels=channels).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def sample_ref(case: CaseInfo) -> SampleRef:
    return SampleRef(
        case_id=case.case_id,
        case_dir=case.case_dir,
        healthy_mask_path=case.case_dir / f"{case.case_id}-mask-healthy.nii.gz",
        healthy_mask_id="healthy",
        unhealthy_mask_path=case.case_dir / f"{case.case_id}-mask-unhealthy.nii.gz",
    )


def run_case_inference(
    model: PaperUNet3D,
    case: CaseInfo,
    device: torch.device,
    use_amp: bool,
    crop_size: tuple[int, int, int] = DEFAULT_CROP_SIZE,
) -> tuple[np.ndarray, nib.Nifti1Image]:
    arrays = build_sample_arrays(sample_ref(case), crop_size=crop_size, void_value=-1.0)
    x = torch.from_numpy(np.asarray(arrays["x"], dtype=np.float32)).unsqueeze(0).to(device)
    union_mask = torch.from_numpy(np.asarray(arrays["union_mask"], dtype=np.float32)).unsqueeze(0).to(device)

    amp_enabled = use_amp and device.type == "cuda"
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=amp_enabled):
        pred_raw = model(x)
        pred_full = compose_pred_full(pred_raw, x, union_mask)

    pred_crop_norm = pred_full[0, 0].detach().cpu().numpy().astype(np.float32)
    pred_crop_norm = np.clip(pred_crop_norm, -1.0, 1.0)

    t1n_path = case.case_dir / f"{case.case_id}-t1n.nii.gz"
    t1n_img = nib.load(str(t1n_path))
    t1n_raw = np.asarray(t1n_img.get_fdata(dtype=np.float32))
    max_intensity = float(np.max(t1n_raw))
    pred_crop_raw = ((pred_crop_norm + 1.0) * 0.5 * max_intensity).astype(np.float32)

    stitched = t1n_raw.copy()
    slices = crop_slices(t1n_raw.shape, crop_size)
    union_crop = np.asarray(arrays["union_mask"], dtype=bool)[0]
    crop_region = stitched[slices]
    crop_region[union_crop] = pred_crop_raw[union_crop]
    stitched[slices] = crop_region
    return stitched.astype(np.float32), t1n_img


def load_metric_arrays(case: CaseInfo, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gt_path = case.case_dir / f"{case.case_id}-t1n.nii.gz"
    mask_path = case.case_dir / f"{case.case_id}-mask-healthy.nii.gz"
    gt = np.asarray(nib.load(str(gt_path)).get_fdata(dtype=np.float32))
    mask = np.asarray(nib.load(str(mask_path)).get_fdata(dtype=np.float32))
    return gt, prediction, mask


def per_case_fieldnames() -> list[str]:
    return [
        "split",
        "checkpoint",
        "epoch",
        "case_id",
        "gt_path",
        "prediction_path",
        "mask_path",
        "ssim",
        "psnr",
        "mse",
        "inference_seconds",
    ]


def read_existing_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_all_rows(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=per_case_fieldnames())
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in per_case_fieldnames()})


def row_key(row: dict[str, object]) -> tuple[str, int, str]:
    return (str(row["split"]), int(row["epoch"]), str(row["case_id"]))


def prediction_placeholder(output_dir: Path, checkpoint: CheckpointInfo, split: str, case_id: str) -> str:
    return str(output_dir / f"epoch_{checkpoint.epoch:04d}" / split / "inference" / f"<representative>_{case_id}-t1n-inference.nii.gz")


def summarize(rows: Sequence[dict[str, object]], output_path: Path) -> list[dict[str, object]]:
    groups: dict[tuple[int, str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (int(row["epoch"]), str(row["checkpoint"]), str(row["split"]))
        groups.setdefault(key, []).append(row)

    summary_rows = []
    for (epoch, checkpoint, split), group in sorted(groups.items()):
        out: dict[str, object] = {
            "epoch": epoch,
            "checkpoint": checkpoint,
            "split": split,
            "count": len(group),
        }
        for metric in ("ssim", "psnr", "mse"):
            values = np.asarray([float(row[metric]) for row in group], dtype=np.float64)
            out[f"{metric}_mean"] = float(np.mean(values)) if values.size else None
            out[f"{metric}_median"] = float(np.median(values)) if values.size else None
            out[f"{metric}_std"] = float(np.std(values)) if values.size else None
            out[f"{metric}_min"] = float(np.min(values)) if values.size else None
            out[f"{metric}_max"] = float(np.max(values)) if values.size else None
        summary_rows.append(out)

    fieldnames = [
        "epoch",
        "checkpoint",
        "split",
        "count",
        "ssim_mean",
        "ssim_median",
        "ssim_std",
        "ssim_min",
        "ssim_max",
        "psnr_mean",
        "psnr_median",
        "psnr_std",
        "psnr_min",
        "psnr_max",
        "mse_mean",
        "mse_median",
        "mse_std",
        "mse_min",
        "mse_max",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    return summary_rows


def representative_rows(rows: Sequence[dict[str, object]], epoch: int, split: str) -> list[tuple[str, dict[str, object]]]:
    group = [row for row in rows if int(row["epoch"]) == epoch and str(row["split"]) == split]
    if not group:
        return []
    ordered = sorted(group, key=lambda row: float(row["ssim"]))
    return [
        ("worst", ordered[0]),
        ("median", ordered[len(ordered) // 2]),
        ("best", ordered[-1]),
    ]


def save_representatives(
    rows: Sequence[dict[str, object]],
    checkpoints: Sequence[CheckpointInfo],
    cases_by_split: dict[str, list[CaseInfo]],
    output_dir: Path,
    device: torch.device,
    base_channels: int | None,
    use_amp: bool,
) -> None:
    case_lookup = {
        (case.split, case.case_id): case
        for cases in cases_by_split.values()
        for case in cases
    }
    for checkpoint in checkpoints:
        model = load_model(checkpoint, device, base_channels)
        for split in cases_by_split:
            inference_dir = output_dir / f"epoch_{checkpoint.epoch:04d}" / split / "inference"
            inference_dir.mkdir(parents=True, exist_ok=True)
            reps = representative_rows(rows, checkpoint.epoch, split)
            expected_files = {
                inference_dir / f"{role}_{row['case_id']}-t1n-inference.nii.gz"
                for role, row in reps
            }
            for role, row in reps:
                case = case_lookup[(split, str(row["case_id"]))]
                prediction, reference_img = run_case_inference(model, case, device, use_amp=use_amp)
                output_path = inference_dir / f"{role}_{case.case_id}-t1n-inference.nii.gz"
                header = reference_img.header.copy()
                header.set_data_dtype(np.float32)
                nib.save(
                    nib.Nifti1Image(prediction.astype(np.float32), reference_img.affine, header),
                    str(output_path),
                )
            for old_file in inference_dir.glob("*.nii.gz"):
                if old_file in expected_files:
                    continue
                try:
                    os.chmod(old_file, 0o666)
                    old_file.unlink()
                except PermissionError as exc:
                    raise PermissionError(f"Could not remove old representative file: {old_file}") from exc
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def write_config(args: argparse.Namespace, checkpoints: Sequence[CheckpointInfo], cases_by_split: dict[str, list[CaseInfo]]) -> None:
    output_dir = Path(args.output_dir)
    config = {
        "dataset_root": str(Path(args.dataset_root)),
        "run_dir": str(Path(args.run_dir)),
        "output_dir": str(output_dir),
        "splits": args.splits,
        "checkpoint_epochs": [checkpoint.epoch for checkpoint in checkpoints],
        "checkpoints": [str(checkpoint.path) for checkpoint in checkpoints],
        "limit_cases": args.limit_cases,
        "device": args.device,
        "metrics_device": args.metrics_device,
        "amp": bool(args.amp),
        "tf32": not bool(args.disable_tf32),
        "cudnn_benchmark": not bool(args.disable_cudnn_benchmark),
        "healthy_mask": "<case_id>-mask-healthy.nii.gz",
        "gt": "<case_id>-t1n.nii.gz",
        "representatives": "best/median/worst by SSIM",
        "skip_representatives": bool(args.skip_representatives),
        "case_counts": {split: len(cases) for split, cases in cases_by_split.items()},
    }
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "analysis_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def evaluate(
    checkpoints: Sequence[CheckpointInfo],
    cases_by_split: dict[str, list[CaseInfo]],
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    output_dir = Path(args.output_dir)
    metrics_dir = output_dir / "metrics"
    per_case_csv = metrics_dir / "metrics_per_case.csv"
    existing_rows = read_existing_rows(per_case_csv) if args.resume else []
    all_rows: list[dict[str, object]] = [dict(row) for row in existing_rows]
    existing_keys = {row_key(row) for row in all_rows}

    device = torch.device(args.device)
    metrics_device = torch.device(args.metrics_device)
    metric_computer = HealthyMaskMetricComputer(device=metrics_device)

    total = sum(len(cases) for cases in cases_by_split.values()) * len(checkpoints)
    completed = 0
    for checkpoint in checkpoints:
        model = load_model(checkpoint, device, args.base_channels)
        for split, cases in cases_by_split.items():
            progress = tqdm(cases, desc=f"epoch {checkpoint.epoch:04d} {split}", dynamic_ncols=True)
            for case in progress:
                key = (split, checkpoint.epoch, case.case_id)
                if key in existing_keys:
                    completed += 1
                    continue
                start = time.perf_counter()
                prediction, _reference_img = run_case_inference(model, case, device, use_amp=bool(args.amp))
                elapsed = time.perf_counter() - start
                gt, pred, healthy_mask = load_metric_arrays(case, prediction)
                metrics = metric_computer.compute(gt_image=gt, prediction=pred, healthy_mask=healthy_mask)
                row = {
                    "split": split,
                    "checkpoint": checkpoint.name,
                    "epoch": checkpoint.epoch,
                    "case_id": case.case_id,
                    "gt_path": str(case.case_dir / f"{case.case_id}-t1n.nii.gz"),
                    "prediction_path": prediction_placeholder(output_dir, checkpoint, split, case.case_id),
                    "mask_path": str(case.case_dir / f"{case.case_id}-mask-healthy.nii.gz"),
                    "ssim": metrics["ssim"],
                    "psnr": metrics["psnr"],
                    "mse": metrics["mse"],
                    "inference_seconds": elapsed,
                }
                all_rows.append(row)
                existing_keys.add(key)
                completed += 1
                write_all_rows(per_case_csv, all_rows)
                progress.set_postfix(ssim=f"{metrics['ssim']:.4f}", psnr=f"{metrics['psnr']:.2f}")
                del prediction, gt, pred, healthy_mask, metrics
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"Evaluated rows: {len(all_rows)} / expected up to {total}")
    return all_rows


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = not bool(args.disable_tf32)
        torch.backends.cudnn.allow_tf32 = not bool(args.disable_tf32)
        torch.backends.cudnn.benchmark = not bool(args.disable_cudnn_benchmark)
    dataset_root = Path(args.dataset_root)
    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = discover_checkpoints(run_dir, parse_epoch_list(args.checkpoint_epochs))
    cases_by_split = {
        split: discover_cases(dataset_root, split, args.limit_cases)
        for split in args.splits
    }
    write_config(args, checkpoints, cases_by_split)
    rows = evaluate(checkpoints, cases_by_split, args)
    summarize(rows, output_dir / "metrics" / "metrics_summary_by_checkpoint_split.csv")
    if not args.skip_representatives:
        save_representatives(
            rows=rows,
            checkpoints=checkpoints,
            cases_by_split=cases_by_split,
            output_dir=output_dir,
            device=torch.device(args.device),
            base_channels=args.base_channels,
            use_amp=bool(args.amp),
        )
    print(f"Per-case metrics: {output_dir / 'metrics' / 'metrics_per_case.csv'}")
    print(f"Summary metrics: {output_dir / 'metrics' / 'metrics_summary_by_checkpoint_split.csv'}")
    if args.skip_representatives:
        print("Representative NIfTI saving skipped.")
    else:
        print(f"Representative NIfTI files saved under: {output_dir}\\epoch_XXXX\\<split>\\inference")


if __name__ == "__main__":
    main()
