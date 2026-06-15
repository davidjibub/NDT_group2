from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from brats_inpainting_dataloader import (
    DEFAULT_EVAL_HEALTHY_VARIANTS,
    DEFAULT_HEALTHY_VARIANTS,
    MissingVariantPolicy,
    PaperTrainingConfig,
    SampleRef,
    SplitName,
    build_sample_refs,
    write_case_cache,
    write_sample_cache,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare reproduction cache after dynamic union-mask and t1n-voided generation."
        )
    )
    parser.add_argument("--dataset-root", default="BraTS_1000_200_51")
    parser.add_argument("--cache-root", default="cache/reproduce_2511_20202")
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="all",
    )
    parser.add_argument(
        "--missing-variant-policy",
        choices=("available", "strict", "complete_only"),
        default="available",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cache-format", choices=("case", "sample"), default="case")
    parser.add_argument("--case-limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def selected_splits(split: str) -> list[SplitName]:
    if split == "all":
        return ["train", "val", "test"]
    return [split]  # type: ignore[list-item]


def expected_variants_for_split(split: SplitName) -> tuple[str, ...]:
    return DEFAULT_HEALTHY_VARIANTS if split == "train" else DEFAULT_EVAL_HEALTHY_VARIANTS


def cache_one(payload: tuple[SampleRef, str, SplitName, tuple[int, int, int], float, bool, str]) -> str:
    sample, cache_root, split, crop_size, void_value, overwrite, cache_format = payload
    if cache_format == "case":
        return str(
            write_case_cache(
                sample=sample,
                cache_root=cache_root,
                split=split,
                crop_size=crop_size,
                void_value=void_value,
                overwrite=overwrite,
            )
        )
    return str(
        write_sample_cache(
            sample=sample,
            cache_root=cache_root,
            split=split,
            crop_size=crop_size,
            void_value=void_value,
            overwrite=overwrite,
        )
    )


def build_payloads(
    dataset_root: str | Path,
    split: SplitName,
    cache_root: str | Path,
    missing_variant_policy: MissingVariantPolicy,
    case_limit: int,
    overwrite: bool,
    cache_format: str,
) -> tuple[list[tuple[SampleRef, str, SplitName, tuple[int, int, int], float, bool, str]], dict]:
    config = PaperTrainingConfig()
    sample_refs, audit = build_sample_refs(
        dataset_root=dataset_root,
        split=split,
        expected_healthy_variants=expected_variants_for_split(split),
        missing_variant_policy=missing_variant_policy,
        report_missing=False,
    )
    if case_limit > 0:
        allowed_cases = []
        seen = set()
        for sample in sample_refs:
            if sample.case_id not in seen:
                seen.add(sample.case_id)
                allowed_cases.append(sample.case_id)
            if len(allowed_cases) >= case_limit:
                break
        allowed = set(allowed_cases)
        sample_refs = [sample for sample in sample_refs if sample.case_id in allowed]

    payloads = [
        (sample, str(cache_root), split, config.crop_size, config.void_value, overwrite, cache_format)
        for sample in sample_refs
    ]
    audit_data = {
        "split": split,
        "case_count": audit.case_count,
        "sample_count": len(sample_refs),
        "complete_case_count": audit.complete_case_count,
        "variant_counts": audit.variant_counts,
        "missing_case_count": len(audit.missing_by_case),
        "case_limit": case_limit,
        "cache_format": cache_format,
        "mask_cache_dtype": "uint8" if cache_format == "case" else "float32",
    }
    return payloads, audit_data


def write_cache_manifest(cache_root: Path, rows: list[dict]) -> None:
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_root / "cache_manifest.json"
    manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Cache manifest: {manifest_path}")


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    cache_root = Path(args.cache_root)
    all_payloads = []
    manifest_rows = []
    for split in selected_splits(args.split):
        payloads, audit_data = build_payloads(
            dataset_root=args.dataset_root,
            split=split,
            cache_root=cache_root,
            missing_variant_policy=args.missing_variant_policy,
            case_limit=args.case_limit,
            overwrite=args.overwrite,
            cache_format=args.cache_format,
        )
        print(
            f"[{split}] cache format: {args.cache_format}; samples: {len(payloads)} "
            f"(complete cases: {audit_data['complete_case_count']}/{audit_data['case_count']})"
        )
        print(f"[{split}] variant counts: {audit_data['variant_counts']}")
        manifest_rows.append(audit_data)
        all_payloads.extend(payloads)

    if args.dry_run:
        print(f"Dry run only. Pending cache writes: {len(all_payloads)}")
        write_cache_manifest(cache_root, manifest_rows)
        return

    if args.workers == 1:
        for payload in tqdm(all_payloads, desc="Write cache", unit="sample"):
            cache_one(payload)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(cache_one, payload) for payload in all_payloads]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Write cache", unit="sample"):
                future.result()

    write_cache_manifest(cache_root, manifest_rows)
    print(f"Cache root: {cache_root}")
    print(f"Cached samples: {len(all_payloads)}")


if __name__ == "__main__":
    main()
