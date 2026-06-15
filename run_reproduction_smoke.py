from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from brats_inpainting_dataloader import (
    BraTSInpaintingDataset,
    PaperTrainingConfig,
    build_sample_refs,
    create_inpainting_dataloader,
    write_case_cache,
)
from losses import SSIM3DLoss, masked_mae_loss, ssim3d_loss
from paper_unet3d import PaperUNet3D
from train_reproduce import run_epoch, save_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end smoke test for paper reproduction code.")
    parser.add_argument("--dataset-root", default="BraTS_1000_200_51")
    parser.add_argument("--cache-root", default="cache/reproduce_2511_20202_smoke")
    parser.add_argument("--output-dir", default="runs/reproduction_smoke")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--base-channels", type=int, default=4)
    parser.add_argument("--ssim-window-size", type=int, default=3)
    parser.add_argument("--skip-train-step", action="store_true")
    return parser.parse_args()


def assert_loss_basics(device: torch.device) -> None:
    zeros = torch.zeros(1, 1, 8, 8, 8, device=device)
    ones = torch.ones(1, 1, 8, 8, 8, device=device)
    assert torch.isfinite(ssim3d_loss(zeros, zeros))
    assert torch.isfinite(ssim3d_loss(ones, ones))
    assert abs(float(ssim3d_loss(zeros, zeros).detach().cpu())) < 1e-5
    assert abs(float(ssim3d_loss(ones, ones).detach().cpu())) < 1e-5
    empty_mask = torch.zeros_like(zeros)
    assert torch.isfinite(masked_mae_loss(zeros, zeros, empty_mask))


def prepare_one_case_cache(dataset_root: str, cache_root: str, config: PaperTrainingConfig) -> None:
    sample_refs, audit = build_sample_refs(
        dataset_root=dataset_root,
        split="val",
        report_missing=False,
    )
    if not sample_refs:
        raise RuntimeError("No validation samples found for smoke test.")
    write_case_cache(
        sample_refs[0],
        cache_root=cache_root,
        split="val",
        crop_size=config.crop_size,
        void_value=config.void_value,
        overwrite=True,
    )
    print(json.dumps({"val_case_count": audit.case_count, "cached_case_id": sample_refs[0].case_id}, indent=2))


def assert_cache_matches_online(dataset_root: str, cache_root: str) -> None:
    online = BraTSInpaintingDataset(dataset_root, "val", report_missing=False)
    cached = BraTSInpaintingDataset(
        dataset_root,
        "val",
        report_missing=False,
        cache_root=cache_root,
        cache_format="case",
    )
    a = online[0]
    b = cached[0]
    for key in ("x", "target", "healthy_mask", "unhealthy_mask", "union_mask"):
        assert a[key].dtype == torch.float32
        assert b[key].dtype == torch.float32
        assert torch.allclose(a[key], b[key]), key
    assert set(torch.unique(b["union_mask"]).tolist()).issubset({0.0, 1.0})


def run_train_val_smoke(args: argparse.Namespace, config: PaperTrainingConfig, device: torch.device) -> None:
    train_loader = create_inpainting_dataloader(
        dataset_root=args.dataset_root,
        split="train",
        batch_size=1,
        num_workers=0,
        cache_root=args.cache_root,
        cache_format="case",
        report_missing=False,
    )
    val_loader = create_inpainting_dataloader(
        dataset_root=args.dataset_root,
        split="val",
        batch_size=1,
        num_workers=0,
        cache_root=args.cache_root,
        cache_format="case",
        report_missing=False,
    )
    model = PaperUNet3D(
        in_channels=config.input_channels,
        out_channels=config.output_channels,
        base_channels=args.base_channels,
        dropout_p=config.dropout_p,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=config.betas)
    ssim = SSIM3DLoss(window_size=args.ssim_window_size, data_range=2.0).to(device)
    train_metrics = run_epoch(model, train_loader, device, ssim, optimizer, max_batches=1)
    val_metrics = run_epoch(model, val_loader, device, ssim, optimizer=None, max_batches=1)
    for metrics in (train_metrics, val_metrics):
        for value in metrics.values():
            assert torch.isfinite(torch.tensor(value))
    output_dir = Path(args.output_dir)
    save_checkpoint(
        output_dir / "best_validation_loss.pt",
        model,
        optimizer,
        epoch=1,
        val_metrics=val_metrics,
        args=args,
    )
    (output_dir / "smoke_metrics.json").write_text(
        json.dumps({"train": train_metrics, "val": val_metrics}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"train": train_metrics, "val": val_metrics}, indent=2))


def main() -> None:
    args = parse_args()
    config = PaperTrainingConfig()
    device = torch.device(args.device)
    assert_loss_basics(device)
    prepare_one_case_cache(args.dataset_root, args.cache_root, config)
    assert_cache_matches_online(args.dataset_root, args.cache_root)

    model = PaperUNet3D(
        in_channels=config.input_channels,
        out_channels=config.output_channels,
        base_channels=args.base_channels,
        dropout_p=config.dropout_p,
    ).to(device)
    model.eval()
    with torch.no_grad():
        dummy = torch.randn(1, 2, *config.crop_size, device=device)
        output = model(dummy)
    assert output.shape == (1, 1, *config.crop_size)

    if not args.skip_train_step:
        run_train_val_smoke(args, config, device)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
