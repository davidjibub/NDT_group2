from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from tqdm import tqdm


DEFAULT_DATASET_ROOT = Path(
    r"D:\Learing_TANG\TaskInpainting\Group_InpaintingUnet\BraTS_1000_200_51\train"
)
DEFAULT_FASTWDM_ROOT = Path(r"D:\Learing_TANG\TaskInpainting\fastWDM3D-main\fastWDM3D-main")
DEFAULT_INCLUDE_PATH = Path(
    r"D:\Learing_TANG\TaskInpainting\2023_challenge_main\2023_challenge_main\dataset\include.py"
)
DEFAULT_TUMOR_POOL_CACHE_DIR = Path(
    r"D:\Learing_TANG\TaskInpainting\Group_Preprocess\Tang_Preprocess"
    r"\healthy_fastwdm_mask_full\cache\full\tumor_train_pool"
)

REQUIRED_SUFFIXES = ("t1n", "mask-unhealthy", "mask-healthy", "mask", "t1n-voided")
WORKER: dict[str, Any] = {}


@dataclass(frozen=True)
class CaseRef:
    case_id: str
    case_dir: Path
    t1n_path: Path
    unhealthy_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Append extra FastWDM healthy tissue mask variants to BraTS train cases. "
            "Existing official five-file case contents are preserved."
        )
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--fastwdm-root", type=Path, default=DEFAULT_FASTWDM_ROOT)
    parser.add_argument("--include-path", type=Path, default=DEFAULT_INCLUDE_PATH)
    parser.add_argument("--tumor-pool-cache-dir", type=Path, default=DEFAULT_TUMOR_POOL_CACHE_DIR)
    parser.add_argument("--variants-per-case", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case-limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tumor-dilation-distance", type=float, default=5.0)
    parser.add_argument("--min-distance-to-tumor", type=float, default=5.0)
    parser.add_argument("--size-range-tolerance", type=float, default=0.1)
    parser.add_argument("--rand-points-n", type=int, default=2)
    parser.add_argument("--minimal-brain-intersection-p", type=float, default=0.75)
    parser.add_argument("--normalized-background-value", type=float, default=-1.0)
    parser.add_argument("--background-epsilon", type=float, default=1e-6)
    parser.add_argument("--max-sampling-attempts", type=int, default=5000)
    return parser.parse_args()


def load_module(module_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def required_file(case_dir: Path, suffix: str) -> Path:
    path = case_dir / f"{case_dir.name}-{suffix}.nii.gz"
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return path


def discover_cases(dataset_root: Path, case_limit: int) -> list[CaseRef]:
    if not dataset_root.exists():
        raise FileNotFoundError(f"Missing dataset root: {dataset_root}")
    case_dirs = sorted(path for path in dataset_root.iterdir() if path.is_dir())
    if case_limit > 0:
        case_dirs = case_dirs[:case_limit]

    cases: list[CaseRef] = []
    for case_dir in case_dirs:
        for suffix in REQUIRED_SUFFIXES:
            required_file(case_dir, suffix)
        cases.append(
            CaseRef(
                case_id=case_dir.name,
                case_dir=case_dir,
                t1n_path=required_file(case_dir, "t1n"),
                unhealthy_path=required_file(case_dir, "mask-unhealthy"),
            )
        )
    return cases


def variant_path(case: CaseRef, variant_index: int) -> Path:
    return case.case_dir / f"{case.case_id}-mask-healthy-v{variant_index:02d}.nii.gz"


def missing_variant_indices(case: CaseRef, variants_per_case: int, overwrite: bool) -> list[int]:
    indices = []
    for variant_index in range(1, variants_per_case + 1):
        if overwrite or not variant_path(case, variant_index).exists():
            indices.append(variant_index)
    return indices


def stable_seed(base_seed: int, case_id: str, variant_index: int) -> int:
    key = f"{case_id}|healthy_variant|{variant_index}".encode("utf-8")
    offset = int(hashlib.sha256(key).hexdigest()[:12], 16) % 10_000_000
    return base_seed + offset


def generation_args(args_dict: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        tumor_dilation_distance=args_dict["tumor_dilation_distance"],
        min_distance_to_tumor=args_dict["min_distance_to_tumor"],
        size_range_tolerance=args_dict["size_range_tolerance"],
        rand_points_n=args_dict["rand_points_n"],
        minimal_brain_intersection_p=args_dict["minimal_brain_intersection_p"],
        samples_per_brain=1,
        max_sampling_attempts=args_dict["max_sampling_attempts"],
    )


def save_nifti(data: np.ndarray, reference_img: nib.Nifti1Image, output_path: Path) -> None:
    import nibabel as nib

    header = reference_img.header.copy()
    header.set_data_dtype(data.dtype)
    nib.save(nib.Nifti1Image(data, reference_img.affine, header), str(output_path))


def build_normalized_brain_mask(prep, t1_data: np.ndarray, args_dict: dict[str, Any]) -> np.ndarray:
    foreground = t1_data > (
        args_dict["normalized_background_value"] + args_dict["background_epsilon"]
    )
    return prep.build_brain_mask(foreground)


def as_bool_mask(mask_data: np.ndarray, name: str) -> np.ndarray:
    unique_values = set(np.unique(mask_data).tolist())
    if not unique_values.issubset({0, 1}):
        raise ValueError(f"{name} is not binary 0/1: {sorted(unique_values)[:10]}")
    return mask_data > 0


def init_worker(args_dict: dict[str, Any]) -> None:
    prep_path = Path(args_dict["fastwdm_root"]) / "WDM3D" / "David_eval" / "Test_dataprepare_david.py"
    include_path = Path(args_dict["include_path"])
    cache_dir = Path(args_dict["tumor_pool_cache_dir"])
    compartment_cache = cache_dir / "tumorCompartments.gz"

    if not compartment_cache.exists():
        raise FileNotFoundError(f"Missing tumor compartment cache: {compartment_cache}")

    prep = load_module(prep_path, f"fastwdm_test_dataprepare_worker_{id(args_dict)}")
    include = load_module(include_path, f"brats_official_include_worker_{id(args_dict)}")
    tumor_compartments = include.pd.read_pickle(compartment_cache)
    sorted_compartments = np.sort(tumor_compartments["p"].to_numpy())
    include.niftiShape = np.array([240, 240, 155])

    WORKER.clear()
    WORKER.update(
        {
            "args": args_dict,
            "prep": prep,
            "include": include,
            "tumor_compartments": tumor_compartments,
            "sorted_compartments": sorted_compartments,
        }
    )


def process_case(case_payload: dict[str, str]) -> list[dict[str, Any]]:
    import nibabel as nib

    args_dict = WORKER["args"]
    prep = WORKER["prep"]
    include = WORKER["include"]
    tumor_compartments = WORKER["tumor_compartments"]
    sorted_compartments = WORKER["sorted_compartments"]

    case = CaseRef(
        case_id=case_payload["case_id"],
        case_dir=Path(case_payload["case_dir"]),
        t1n_path=Path(case_payload["t1n_path"]),
        unhealthy_path=Path(case_payload["unhealthy_path"]),
    )

    t1_img = nib.load(str(case.t1n_path))
    t1_data = np.asarray(t1_img.get_fdata())
    unhealthy_img = nib.load(str(case.unhealthy_path))
    unhealthy_data = np.asarray(unhealthy_img.get_fdata())
    if unhealthy_data.shape != t1_data.shape:
        raise ValueError(
            f"{case.case_id} mask-unhealthy shape mismatch: "
            f"{unhealthy_data.shape} vs {t1_data.shape}"
        )

    brain_mask = build_normalized_brain_mask(prep, t1_data, args_dict)
    tumor_mask = np.logical_and(as_bool_mask(unhealthy_data, "mask-unhealthy"), brain_mask)
    if not np.any(tumor_mask):
        raise ValueError(f"{case.case_id} mask-unhealthy has no voxels inside brain mask.")

    rows: list[dict[str, Any]] = []
    for variant_index in case_payload["variant_indices"]:
        output_path = variant_path(case, variant_index)
        seed = stable_seed(args_dict["seed"], case.case_id, variant_index)
        try:
            rng = np.random.default_rng(seed)
            _, healthy_mask = prep.sample_healthy_mask(
                include=include,
                tumor_compartments=tumor_compartments,
                sorted_tumor_compartments=sorted_compartments,
                tumor_mask=tumor_mask,
                brain_mask=brain_mask,
                rng=rng,
                args=generation_args(args_dict),
            )
            healthy_mask = np.logical_and(healthy_mask, brain_mask)
            if not np.any(healthy_mask):
                raise ValueError("Sampled healthy mask is empty.")
            outside_brain_voxels = int(np.count_nonzero(np.logical_and(healthy_mask, ~brain_mask)))
            if outside_brain_voxels != 0:
                raise ValueError(f"Healthy mask has {outside_brain_voxels} voxels outside brain.")

            save_nifti(healthy_mask.astype(np.uint8), t1_img, output_path)
            rows.append(
                {
                    "case_id": case.case_id,
                    "variant": f"v{variant_index:02d}",
                    "output_path": str(output_path),
                    "seed": seed,
                    "status": "ok",
                    "brain_voxels": int(brain_mask.sum()),
                    "unhealthy_voxels": int(tumor_mask.sum()),
                    "healthy_voxels": int(healthy_mask.sum()),
                    "outside_brain_voxels": outside_brain_voxels,
                    "skipped_existing": False,
                    "error": "",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "case_id": case.case_id,
                    "variant": f"v{variant_index:02d}",
                    "output_path": str(output_path),
                    "seed": seed,
                    "status": "failed",
                    "brain_voxels": int(brain_mask.sum()),
                    "unhealthy_voxels": int(tumor_mask.sum()),
                    "healthy_voxels": "",
                    "outside_brain_voxels": "",
                    "skipped_existing": False,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
            )
    return rows


def skipped_rows(case: CaseRef, variants_per_case: int, base_seed: int) -> list[dict[str, Any]]:
    rows = []
    for variant_index in range(1, variants_per_case + 1):
        path = variant_path(case, variant_index)
        if path.exists():
            rows.append(
                {
                    "case_id": case.case_id,
                    "variant": f"v{variant_index:02d}",
                    "output_path": str(path),
                    "seed": stable_seed(base_seed, case.case_id, variant_index),
                    "status": "skipped",
                    "brain_voxels": "",
                    "unhealthy_voxels": "",
                    "healthy_voxels": "",
                    "outside_brain_voxels": "",
                    "skipped_existing": True,
                    "error": "",
                }
            )
    return rows


def args_to_worker_dict(args: argparse.Namespace) -> dict[str, Any]:
    keys = [
        "fastwdm_root",
        "include_path",
        "tumor_pool_cache_dir",
        "seed",
        "tumor_dilation_distance",
        "min_distance_to_tumor",
        "size_range_tolerance",
        "rand_points_n",
        "minimal_brain_intersection_p",
        "normalized_background_value",
        "background_epsilon",
        "max_sampling_attempts",
    ]
    result = {key: getattr(args, key) for key in keys}
    for key in ("fastwdm_root", "include_path", "tumor_pool_cache_dir"):
        result[key] = str(result[key])
    return result


def case_payload(case: CaseRef, variant_indices: list[int], base_seed: int) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "case_dir": str(case.case_dir),
        "t1n_path": str(case.t1n_path),
        "unhealthy_path": str(case.unhealthy_path),
        "variant_indices": variant_indices,
        "base_seed": base_seed,
    }


def failed_payload_rows(payload: dict[str, Any], exc: BaseException) -> list[dict[str, Any]]:
    rows = []
    for variant_index in payload["variant_indices"]:
        rows.append(
            {
                "case_id": payload["case_id"],
                "variant": f"v{variant_index:02d}",
                "output_path": str(variant_path(
                    CaseRef(
                        case_id=payload["case_id"],
                        case_dir=Path(payload["case_dir"]),
                        t1n_path=Path(payload["t1n_path"]),
                        unhealthy_path=Path(payload["unhealthy_path"]),
                    ),
                    variant_index,
                )),
                "seed": stable_seed(int(payload["base_seed"]), payload["case_id"], variant_index),
                "status": "failed",
                "brain_voxels": "",
                "unhealthy_voxels": "",
                "healthy_voxels": "",
                "outside_brain_voxels": "",
                "skipped_existing": False,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
        )
    return rows


def write_manifest(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "variant",
        "output_path",
        "seed",
        "status",
        "brain_voxels",
        "unhealthy_voxels",
        "healthy_voxels",
        "outside_brain_voxels",
        "skipped_existing",
        "error",
    ]
    csv_path = output_dir / "brats_train_healthy_variants_manifest.csv"
    json_path = output_dir / "brats_train_healthy_variants_manifest.json"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def write_summary(rows: list[dict[str, Any]], args: argparse.Namespace, output_dir: Path) -> None:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    failed_rows = [row for row in rows if row.get("status") == "failed"]
    skipped = [row for row in rows if row.get("status") == "skipped"]
    voxel_summary: dict[str, dict[str, float]] = {}
    for variant in sorted({row.get("variant") for row in ok_rows}):
        values = np.array(
            [int(row["healthy_voxels"]) for row in ok_rows if row.get("variant") == variant],
            dtype=float,
        )
        if values.size == 0:
            continue
        voxel_summary[str(variant)] = {
            "healthy_voxels_min": float(values.min()),
            "healthy_voxels_median": float(np.median(values)),
            "healthy_voxels_max": float(values.max()),
        }

    summary = {
        "dataset_root": str(args.dataset_root),
        "variants_per_case": args.variants_per_case,
        "case_limit": args.case_limit,
        "seed": args.seed,
        "workers": args.workers,
        "overwrite": bool(args.overwrite),
        "tumor_pool_cache_dir": str(args.tumor_pool_cache_dir),
        "total_rows": len(rows),
        "ok_rows": len(ok_rows),
        "failed_rows": len(failed_rows),
        "skipped_existing_rows": len(skipped),
        "healthy_voxel_summary_by_variant": voxel_summary,
        "failed_cases": [
            {
                "case_id": row.get("case_id"),
                "variant": row.get("variant"),
                "error": row.get("error"),
            }
            for row in failed_rows
        ],
    }
    path = output_dir / "brats_train_healthy_variants_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def dry_run(args: argparse.Namespace, cases: list[CaseRef]) -> None:
    pending = 0
    existing = 0
    for case in cases:
        missing = missing_variant_indices(case, args.variants_per_case, args.overwrite)
        pending += len(missing)
        existing += args.variants_per_case - len(missing)
    print(f"Dataset root: {args.dataset_root}")
    print(f"Cases: {len(cases)}")
    print(f"Variants per case: {args.variants_per_case}")
    print(f"Pending variants: {pending}")
    print(f"Existing variants skipped without --overwrite: {existing}")
    print(f"Tumor pool cache: {args.tumor_pool_cache_dir}")


def run_tasks(args: argparse.Namespace, cases: list[CaseRef]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    tasks = []
    for case in cases:
        variant_indices = missing_variant_indices(case, args.variants_per_case, args.overwrite)
        if args.overwrite:
            variant_indices = list(range(1, args.variants_per_case + 1))
        else:
            rows.extend(skipped_rows(case, args.variants_per_case, args.seed))
        if variant_indices:
            tasks.append(case_payload(case, variant_indices, args.seed))

    if not tasks:
        return rows

    worker_args = args_to_worker_dict(args)
    if args.workers <= 1:
        init_worker(worker_args)
        for payload in tqdm(tasks, desc="Generate healthy variants", unit="case"):
            rows.extend(process_case(payload))
        return rows

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(worker_args,),
    ) as executor:
        futures = {executor.submit(process_case, payload): payload for payload in tasks}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Generate healthy variants", unit="case"):
            payload = futures[future]
            try:
                rows.extend(future.result())
            except Exception as exc:
                rows.extend(failed_payload_rows(payload, exc))
    return rows


def main() -> None:
    args = parse_args()
    if args.variants_per_case < 1:
        raise ValueError("--variants-per-case must be >= 1")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    cases = discover_cases(args.dataset_root, args.case_limit)
    if args.dry_run:
        dry_run(args, cases)
        return

    output_dir = Path(__file__).resolve().parent / "outputs"
    rows = run_tasks(args, cases)
    rows.sort(key=lambda row: (str(row.get("case_id")), str(row.get("variant")), str(row.get("status"))))
    write_manifest(rows, output_dir)
    write_summary(rows, args, output_dir)

    ok = sum(row.get("status") == "ok" for row in rows)
    failed = sum(row.get("status") == "failed" for row in rows)
    skipped = sum(row.get("status") == "skipped" for row in rows)
    print(f"Complete: ok={ok}, failed={failed}, skipped_existing={skipped}")
    print(f"Manifest: {output_dir / 'brats_train_healthy_variants_manifest.csv'}")
    print(f"Summary: {output_dir / 'brats_train_healthy_variants_summary.json'}")


if __name__ == "__main__":
    main()
