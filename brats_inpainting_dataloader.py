from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from paper_unet3d import PaperUNet3D


SplitName = Literal["train", "val", "test"]
MissingVariantPolicy = Literal["available", "strict", "complete_only"]
CacheFormat = Literal["auto", "case", "sample"]

DEFAULT_HEALTHY_VARIANTS = (
    "healthy",
    "healthy-v01",
    "healthy-v02",
    "healthy-v03",
    "healthy-v04",
)
DEFAULT_EVAL_HEALTHY_VARIANTS = ("healthy",)


@dataclass(frozen=True)
class PaperTrainingConfig:
    optimizer: str = "Adam"
    learning_rate: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    max_epochs: int = 500
    loss: str = "MAE + SSIM"
    lambda_mae: float = 1.0
    lambda_ssim: float = 1.0
    dropout_p: float = 0.2
    crop_size: tuple[int, int, int] = (208, 208, 144)
    input_channels: int = 2
    output_channels: int = 1
    void_value: float = -1.0


@dataclass(frozen=True)
class SampleRef:
    case_id: str
    case_dir: Path
    healthy_mask_path: Path
    healthy_mask_id: str
    unhealthy_mask_path: Path


def safe_mask_id(mask_id: str) -> str:
    return mask_id.replace("/", "_").replace("\\", "_")


def sample_cache_dir(cache_root: str | Path, split: SplitName, sample: SampleRef) -> Path:
    return Path(cache_root) / split / sample.case_id / safe_mask_id(sample.healthy_mask_id)


def case_cache_dir(cache_root: str | Path, split: SplitName, sample: SampleRef) -> Path:
    return Path(cache_root) / split / sample.case_id


@dataclass(frozen=True)
class VariantAudit:
    split: SplitName
    case_count: int
    sample_count: int
    complete_case_count: int
    missing_by_case: dict[str, tuple[str, ...]]
    variant_counts: dict[str, int]

    def print_report(self, max_cases: int = 50) -> None:
        print(f"[{self.split}] cases: {self.case_count}")
        print(f"[{self.split}] samples: {self.sample_count}")
        print(f"[{self.split}] complete cases: {self.complete_case_count}/{self.case_count}")
        print(f"[{self.split}] variant counts: {self.variant_counts}")
        if not self.missing_by_case:
            return

        print(f"[{self.split}] cases missing expected healthy variants:")
        for idx, (case_id, missing) in enumerate(self.missing_by_case.items()):
            if idx >= max_cases:
                remaining = len(self.missing_by_case) - max_cases
                print(f"  ... {remaining} more cases omitted")
                break
            print(f"  {case_id}: missing {', '.join(missing)}")


def healthy_variant_to_filename(case_id: str, variant: str) -> str:
    if variant == "healthy":
        return f"{case_id}-mask-healthy.nii.gz"
    if variant.startswith("healthy-v"):
        suffix = variant.removeprefix("healthy-")
        return f"{case_id}-mask-healthy-{suffix}.nii.gz"
    raise ValueError(f"Unsupported healthy mask variant: {variant}")


def center_crop_3d(volume: np.ndarray, crop_size: tuple[int, int, int]) -> np.ndarray:
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {volume.shape}.")

    slices = []
    for current_size, target_size in zip(volume.shape, crop_size, strict=True):
        if current_size < target_size:
            raise ValueError(
                f"Cannot crop shape {volume.shape} to {crop_size}; "
                f"dimension {current_size} is smaller than {target_size}."
            )
        start = (current_size - target_size) // 2
        slices.append(slice(start, start + target_size))

    return volume[tuple(slices)]


def normalize_mri_to_minus_one_one(
    volume: np.ndarray,
    max_intensity: float,
) -> np.ndarray:
    if max_intensity <= 0:
        return np.zeros_like(volume, dtype=np.float32)

    volume = volume.astype(np.float32) / float(max_intensity)
    volume = np.clip(volume, 0.0, 1.0)
    return volume * 2.0 - 1.0


def load_nifti_array(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {path}")
    return np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32))


def build_sample_arrays(
    sample: SampleRef,
    crop_size: tuple[int, int, int] = (208, 208, 144),
    void_value: float = -1.0,
) -> dict[str, np.ndarray | str | float]:
    t1n_path = sample.case_dir / f"{sample.case_id}-t1n.nii.gz"

    t1n_raw = load_nifti_array(t1n_path)
    max_intensity = float(np.max(t1n_raw))
    t1n = center_crop_3d(t1n_raw, crop_size)
    healthy_mask = center_crop_3d(load_nifti_array(sample.healthy_mask_path), crop_size)
    unhealthy_mask = center_crop_3d(load_nifti_array(sample.unhealthy_mask_path), crop_size)

    target = normalize_mri_to_minus_one_one(t1n, max_intensity)
    healthy_mask = healthy_mask > 0
    unhealthy_mask = unhealthy_mask > 0
    healthy_mask = healthy_mask & (~unhealthy_mask)
    union_mask = healthy_mask | unhealthy_mask

    t1n_voided = target.copy()
    t1n_voided[union_mask] = float(void_value)

    x = np.stack((t1n_voided, union_mask.astype(np.float32)), axis=0)
    return {
        "x": np.ascontiguousarray(x.astype(np.float32, copy=False)),
        "target": np.ascontiguousarray(target[None, ...].astype(np.float32, copy=False)),
        "healthy_mask": np.ascontiguousarray(healthy_mask.astype(np.uint8)[None, ...]),
        "unhealthy_mask": np.ascontiguousarray(unhealthy_mask.astype(np.uint8)[None, ...]),
        "union_mask": np.ascontiguousarray(union_mask.astype(np.uint8)[None, ...]),
        "case_id": sample.case_id,
        "healthy_mask_id": sample.healthy_mask_id,
        "max_intensity": max_intensity,
    }


def tensor_sample_from_arrays(
    arrays: dict[str, np.ndarray | str | float],
    case_id: str,
    healthy_mask_id: str,
) -> dict[str, torch.Tensor | str]:
    x = np.asarray(arrays["x"], dtype=np.float32)
    return {
        "x": torch.from_numpy(x),
        "image": torch.from_numpy(x),
        "target": torch.from_numpy(np.asarray(arrays["target"], dtype=np.float32)),
        "healthy_mask": torch.from_numpy(np.asarray(arrays["healthy_mask"], dtype=np.float32)),
        "unhealthy_mask": torch.from_numpy(np.asarray(arrays["unhealthy_mask"], dtype=np.float32)),
        "union_mask": torch.from_numpy(np.asarray(arrays["union_mask"], dtype=np.float32)),
        "case_id": case_id,
        "healthy_mask_id": healthy_mask_id,
    }


def build_sample_from_cached_case(
    target: np.ndarray,
    unhealthy_mask: np.ndarray,
    healthy_mask: np.ndarray,
    void_value: float = -1.0,
) -> dict[str, np.ndarray]:
    target = np.asarray(target, dtype=np.float32)
    if target.ndim == 3:
        target = target[None, ...]
    healthy_mask = np.asarray(healthy_mask) > 0
    unhealthy_mask = np.asarray(unhealthy_mask) > 0
    if healthy_mask.ndim == 3:
        healthy_mask = healthy_mask[None, ...]
    if unhealthy_mask.ndim == 3:
        unhealthy_mask = unhealthy_mask[None, ...]

    healthy_mask = healthy_mask & (~unhealthy_mask)
    union_mask = healthy_mask | unhealthy_mask
    t1n_voided = target[0].copy()
    t1n_voided[union_mask[0]] = float(void_value)
    x = np.stack((t1n_voided, union_mask[0].astype(np.float32)), axis=0)
    return {
        "x": np.ascontiguousarray(x.astype(np.float32, copy=False)),
        "target": np.ascontiguousarray(target.astype(np.float32, copy=False)),
        "healthy_mask": np.ascontiguousarray(healthy_mask.astype(np.uint8)),
        "unhealthy_mask": np.ascontiguousarray(unhealthy_mask.astype(np.uint8)),
        "union_mask": np.ascontiguousarray(union_mask.astype(np.uint8)),
    }


def write_sample_cache(
    sample: SampleRef,
    cache_root: str | Path,
    split: SplitName,
    crop_size: tuple[int, int, int] = (208, 208, 144),
    void_value: float = -1.0,
    overwrite: bool = False,
) -> Path:
    output_dir = sample_cache_dir(cache_root, split, sample)
    marker = output_dir / "meta.json"
    if marker.is_file() and not overwrite:
        return output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = build_sample_arrays(sample, crop_size=crop_size, void_value=void_value)
    for key in ("x", "target", "healthy_mask", "unhealthy_mask", "union_mask"):
        np.save(output_dir / f"{key}.npy", arrays[key])

    meta = {
        "case_id": sample.case_id,
        "healthy_mask_id": sample.healthy_mask_id,
        "healthy_mask_path": str(sample.healthy_mask_path),
        "unhealthy_mask_path": str(sample.unhealthy_mask_path),
        "crop_size": list(crop_size),
        "void_value": float(void_value),
        "max_intensity": float(arrays["max_intensity"]),
        "cache_stage": "after_dynamic_union_mask_and_t1n_voided",
    }
    marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return output_dir


def write_case_cache(
    sample: SampleRef,
    cache_root: str | Path,
    split: SplitName,
    crop_size: tuple[int, int, int] = (208, 208, 144),
    void_value: float = -1.0,
    overwrite: bool = False,
) -> Path:
    output_dir = case_cache_dir(cache_root, split, sample)
    healthy_dir = output_dir / "healthy_masks"
    target_path = output_dir / "t1n_norm_crop.npy"
    unhealthy_path = output_dir / "unhealthy_mask.npy"
    healthy_path = healthy_dir / f"{safe_mask_id(sample.healthy_mask_id)}.npy"
    marker = output_dir / "meta.json"

    if (
        marker.is_file()
        and target_path.is_file()
        and unhealthy_path.is_file()
        and healthy_path.is_file()
        and not overwrite
    ):
        return output_dir

    arrays = build_sample_arrays(sample, crop_size=crop_size, void_value=void_value)
    output_dir.mkdir(parents=True, exist_ok=True)
    healthy_dir.mkdir(parents=True, exist_ok=True)

    if overwrite or not target_path.is_file():
        np.save(target_path, arrays["target"])
    if overwrite or not unhealthy_path.is_file():
        np.save(unhealthy_path, arrays["unhealthy_mask"].astype(np.uint8, copy=False))
    np.save(healthy_path, arrays["healthy_mask"].astype(np.uint8, copy=False))

    meta = {
        "case_id": sample.case_id,
        "cache_format": "case",
        "cache_stage": "case_level_after_normalization_and_mask_cleaning",
        "crop_size": list(crop_size),
        "void_value": float(void_value),
        "target_path": target_path.name,
        "unhealthy_mask_path": unhealthy_path.name,
        "healthy_mask_dir": healthy_dir.name,
        "mask_dtype": "uint8",
        "target_dtype": "float32",
        "healthy_variants": sorted(
            path.stem for path in healthy_dir.glob("*.npy")
        ),
        "max_intensity_source": "full_t1n_before_crop",
        "max_intensity": float(arrays["max_intensity"]),
    }
    marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return output_dir


def read_case_cache(
    sample: SampleRef,
    cache_root: str | Path,
    split: SplitName,
    void_value: float = -1.0,
) -> dict[str, torch.Tensor | str] | None:
    cache_dir = case_cache_dir(cache_root, split, sample)
    target_path = cache_dir / "t1n_norm_crop.npy"
    unhealthy_path = cache_dir / "unhealthy_mask.npy"
    healthy_path = cache_dir / "healthy_masks" / f"{safe_mask_id(sample.healthy_mask_id)}.npy"
    if not (target_path.is_file() and unhealthy_path.is_file() and healthy_path.is_file()):
        return None

    arrays = build_sample_from_cached_case(
        target=np.load(target_path),
        unhealthy_mask=np.load(unhealthy_path),
        healthy_mask=np.load(healthy_path),
        void_value=void_value,
    )
    return tensor_sample_from_arrays(arrays, sample.case_id, sample.healthy_mask_id)


def read_sample_cache(
    sample: SampleRef,
    cache_root: str | Path,
    split: SplitName,
) -> dict[str, torch.Tensor | str] | None:
    cache_dir = sample_cache_dir(cache_root, split, sample)
    required = [cache_dir / f"{key}.npy" for key in ("x", "target", "healthy_mask", "unhealthy_mask", "union_mask")]
    if not all(path.is_file() for path in required):
        return None

    arrays = {path.stem: np.load(path) for path in required}
    return tensor_sample_from_arrays(arrays, sample.case_id, sample.healthy_mask_id)


def read_split_case_ids(dataset_root: Path, split: SplitName) -> list[str]:
    split_file = dataset_root / "split" / f"{split}_ids.txt"
    split_dir = dataset_root / split
    if split_file.is_file():
        return [
            line.strip()
            for line in split_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    return sorted(path.name for path in split_dir.iterdir() if path.is_dir())


def discover_healthy_masks(
    case_dir: Path,
    case_id: str,
    expected_variants: Sequence[str] = DEFAULT_HEALTHY_VARIANTS,
) -> dict[str, Path]:
    masks: dict[str, Path] = {}
    for variant in expected_variants:
        path = case_dir / healthy_variant_to_filename(case_id, variant)
        if path.is_file():
            masks[variant] = path
    return masks


def build_sample_refs(
    dataset_root: str | Path,
    split: SplitName,
    expected_healthy_variants: Sequence[str] | None = None,
    missing_variant_policy: MissingVariantPolicy = "available",
    report_missing: bool = True,
) -> tuple[list[SampleRef], VariantAudit]:
    dataset_root = Path(dataset_root)
    if expected_healthy_variants is None:
        expected_healthy_variants = (
            DEFAULT_HEALTHY_VARIANTS if split == "train" else DEFAULT_EVAL_HEALTHY_VARIANTS
        )
    split_dir = dataset_root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    sample_refs: list[SampleRef] = []
    missing_by_case: dict[str, tuple[str, ...]] = {}
    complete_case_count = 0
    variant_counter: Counter[str] = Counter()

    for case_id in read_split_case_ids(dataset_root, split):
        case_dir = split_dir / case_id
        if not case_dir.is_dir():
            raise FileNotFoundError(f"Missing case directory: {case_dir}")

        unhealthy_mask_path = case_dir / f"{case_id}-mask-unhealthy.nii.gz"
        if not unhealthy_mask_path.is_file():
            raise FileNotFoundError(f"Missing unhealthy mask: {unhealthy_mask_path}")

        healthy_masks = discover_healthy_masks(case_dir, case_id, expected_healthy_variants)
        missing = tuple(
            variant for variant in expected_healthy_variants if variant not in healthy_masks
        )
        if missing:
            missing_by_case[case_id] = missing
        else:
            complete_case_count += 1

        if missing and missing_variant_policy == "strict":
            raise FileNotFoundError(
                f"Case {case_id} is missing healthy mask variants: {', '.join(missing)}"
            )
        if missing and missing_variant_policy == "complete_only":
            continue

        for variant in expected_healthy_variants:
            healthy_mask_path = healthy_masks.get(variant)
            if healthy_mask_path is None:
                continue
            sample_refs.append(
                SampleRef(
                    case_id=case_id,
                    case_dir=case_dir,
                    healthy_mask_path=healthy_mask_path,
                    healthy_mask_id=variant,
                    unhealthy_mask_path=unhealthy_mask_path,
                )
            )
            variant_counter[variant] += 1

    audit = VariantAudit(
        split=split,
        case_count=len(read_split_case_ids(dataset_root, split)),
        sample_count=len(sample_refs),
        complete_case_count=complete_case_count,
        missing_by_case=missing_by_case,
        variant_counts={variant: variant_counter[variant] for variant in expected_healthy_variants},
    )
    if report_missing and missing_by_case:
        audit.print_report()

    if not sample_refs:
        raise RuntimeError(
            f"No usable samples found for split={split} with policy={missing_variant_policy}."
        )
    return sample_refs, audit


def masked_mean(value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask = mask.to(dtype=value.dtype, device=value.device)
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def compose_pred_full(
    pred_raw: torch.Tensor,
    x: torch.Tensor,
    union_mask: torch.Tensor,
) -> torch.Tensor:
    t1n_voided = x[:, 0:1]
    union_mask = union_mask.to(dtype=pred_raw.dtype, device=pred_raw.device)
    return t1n_voided * (1.0 - union_mask) + pred_raw * union_mask


class BraTSInpaintingDataset(Dataset[dict[str, torch.Tensor | str]]):
    def __init__(
        self,
        dataset_root: str | Path,
        split: SplitName,
        crop_size: tuple[int, int, int] = (208, 208, 144),
        expected_healthy_variants: Sequence[str] | None = None,
        missing_variant_policy: MissingVariantPolicy = "available",
        report_missing: bool = True,
        void_value: float = -1.0,
        cache_root: str | Path | None = None,
        cache_format: CacheFormat = "auto",
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.crop_size = crop_size
        self.void_value = float(void_value)
        self.cache_root = Path(cache_root) if cache_root is not None else None
        self.cache_format = cache_format
        if expected_healthy_variants is None:
            expected_healthy_variants = (
                DEFAULT_HEALTHY_VARIANTS if split == "train" else DEFAULT_EVAL_HEALTHY_VARIANTS
            )
        self.expected_healthy_variants = tuple(expected_healthy_variants)
        self.sample_refs, self.audit = build_sample_refs(
            dataset_root=self.dataset_root,
            split=split,
            expected_healthy_variants=self.expected_healthy_variants,
            missing_variant_policy=missing_variant_policy,
            report_missing=report_missing,
        )

    def __len__(self) -> int:
        return len(self.sample_refs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample = self.sample_refs[index]
        if self.cache_root is not None:
            if self.cache_format in ("auto", "case"):
                cached = read_case_cache(
                    sample,
                    self.cache_root,
                    self.split,
                    void_value=self.void_value,
                )
                if cached is not None:
                    return cached
            if self.cache_format in ("auto", "sample"):
                cached = read_sample_cache(sample, self.cache_root, self.split)
                if cached is not None:
                    return cached

        arrays = build_sample_arrays(
            sample,
            crop_size=self.crop_size,
            void_value=self.void_value,
        )

        return tensor_sample_from_arrays(arrays, sample.case_id, sample.healthy_mask_id)


def create_inpainting_dataloader(
    dataset_root: str | Path,
    split: SplitName,
    batch_size: int = 1,
    num_workers: int = 0,
    shuffle: bool | None = None,
    crop_size: tuple[int, int, int] = (208, 208, 144),
    expected_healthy_variants: Sequence[str] | None = None,
    missing_variant_policy: MissingVariantPolicy = "available",
    report_missing: bool = True,
    cache_root: str | Path | None = None,
    cache_format: CacheFormat = "auto",
    persistent_workers: bool = False,
    prefetch_factor: int | None = None,
) -> DataLoader:
    dataset = BraTSInpaintingDataset(
        dataset_root=dataset_root,
        split=split,
        crop_size=crop_size,
        expected_healthy_variants=expected_healthy_variants,
        missing_variant_policy=missing_variant_policy,
        report_missing=report_missing,
        cache_root=cache_root,
        cache_format=cache_format,
    )
    if shuffle is None:
        shuffle = split == "train"

    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor

    return DataLoader(dataset, **loader_kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load BraTS inpainting volumes with on-the-fly voiding."
    )
    parser.add_argument("--dataset-root", default="BraTS_1000_200_51")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--cache-format", choices=("auto", "case", "sample"), default="auto")
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--prefetch-factor", type=int, default=None)
    parser.add_argument(
        "--missing-variant-policy",
        choices=("available", "strict", "complete_only"),
        default="available",
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--no-forward", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PaperTrainingConfig()
    dataloader = create_inpainting_dataloader(
        dataset_root=args.dataset_root,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        crop_size=config.crop_size,
        missing_variant_policy=args.missing_variant_policy,
        report_missing=False,
        cache_root=args.cache_root,
        cache_format=args.cache_format,
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
    )
    dataset: BraTSInpaintingDataset = dataloader.dataset
    dataset.audit.print_report()

    if args.audit_only:
        return

    batch = next(iter(dataloader))
    x = batch["x"]
    target = batch["target"]
    healthy_mask = batch["healthy_mask"]
    unhealthy_mask = batch["unhealthy_mask"]
    union_mask = batch["union_mask"]

    print(f"Case ids: {batch['case_id']}")
    print(f"Healthy mask ids: {batch['healthy_mask_id']}")
    print(f"Input x shape: {tuple(x.shape)}")
    print(f"Target shape: {tuple(target.shape)}")
    print(f"Healthy mask shape: {tuple(healthy_mask.shape)}")
    print(f"Unhealthy mask shape: {tuple(unhealthy_mask.shape)}")
    print(f"Union mask shape: {tuple(union_mask.shape)}")
    print(f"Voided channel range: [{x[:, 0].min().item():.3f}, {x[:, 0].max().item():.3f}]")
    print(f"Target range: [{target.min().item():.3f}, {target.max().item():.3f}]")
    print(f"Union mask values: {torch.unique(union_mask).tolist()}")

    assert x.shape[1:] == (config.input_channels, *config.crop_size)
    assert target.shape[1:] == (config.output_channels, *config.crop_size)
    assert healthy_mask.shape == target.shape
    assert unhealthy_mask.shape == target.shape
    assert union_mask.shape == target.shape
    assert torch.equal(union_mask.bool(), healthy_mask.bool() | unhealthy_mask.bool())
    assert not torch.any(healthy_mask.bool() & unhealthy_mask.bool())
    assert torch.allclose(x[:, 0:1][union_mask.bool()], torch.tensor(config.void_value))
    assert torch.allclose(x[:, 0:1][~union_mask.bool()], target[~union_mask.bool()])

    if args.no_forward:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PaperUNet3D(
        in_channels=config.input_channels,
        out_channels=config.output_channels,
        base_channels=args.base_channels,
        dropout_p=config.dropout_p,
    ).to(device)
    model.eval()

    with torch.no_grad():
        pred_raw = model(x.to(device))
        pred_full = compose_pred_full(pred_raw, x.to(device), union_mask.to(device))
        mae_healthy = masked_mean(
            torch.abs(pred_full - target.to(device)),
            healthy_mask.to(device),
        )

    print(f"Network raw output shape: {tuple(pred_raw.shape)}")
    print(f"Composed full prediction shape: {tuple(pred_full.shape)}")
    print(f"Healthy-region MAE smoke value: {mae_healthy.item():.6f}")
    assert pred_raw.shape == target.shape
    assert pred_full.shape == target.shape


if __name__ == "__main__":
    main()
