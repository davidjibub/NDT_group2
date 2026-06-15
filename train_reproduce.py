from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from brats_inpainting_dataloader import (
    PaperTrainingConfig,
    compose_pred_full,
    create_inpainting_dataloader,
)
from losses import SSIM3DLoss, paper_inpainting_loss
from paper_unet3d import PaperUNet3D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FP32 eager reproduction training baseline.")
    parser.add_argument("--dataset-root", default="BraTS_1000_200_51")
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--cache-format", choices=("auto", "case", "sample"), default="auto")
    parser.add_argument("--output-dir", default="runs/reproduce_2511_20202")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--ssim-window-size", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def move_batch(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: batch[key].to(device, non_blocking=True)
        for key in ("x", "target", "healthy_mask", "union_mask")
    }


def run_epoch(
    model: PaperUNet3D,
    dataloader,
    device: torch.device,
    loss_fn: SSIM3DLoss,
    optimizer: torch.optim.Optimizer | None,
    max_batches: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "mae_healthy": 0.0, "ssim_loss": 0.0}
    count = 0

    for batch_idx, batch in enumerate(dataloader, start=1):
        if max_batches > 0 and batch_idx > max_batches:
            break
        tensors = move_batch(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            pred_raw = model(tensors["x"])
            pred_full = compose_pred_full(pred_raw, tensors["x"], tensors["union_mask"])
            loss, parts = paper_inpainting_loss(
                pred_full,
                tensors["target"],
                tensors["healthy_mask"],
                ssim_loss_fn=loss_fn,
            )
            if training:
                loss.backward()
                optimizer.step()

        totals["loss"] += float(loss.detach().cpu())
        totals["mae_healthy"] += float(parts["mae_healthy"].cpu())
        totals["ssim_loss"] += float(parts["ssim_loss"].cpu())
        count += 1

    if count == 0:
        raise RuntimeError("No batches were processed.")
    return {key: value / count for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    model: PaperUNet3D,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_metrics: dict[str, float],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
            "args": vars(args),
            "baseline_type": "paper_faithful_fp32_eager",
        },
        path,
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    config = PaperTrainingConfig()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)

    train_loader = create_inpainting_dataloader(
        dataset_root=args.dataset_root,
        split="train",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        crop_size=config.crop_size,
        cache_root=args.cache_root,
        cache_format=args.cache_format,
        report_missing=True,
    )
    val_loader = create_inpainting_dataloader(
        dataset_root=args.dataset_root,
        split="val",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        crop_size=config.crop_size,
        cache_root=args.cache_root,
        cache_format=args.cache_format,
        report_missing=False,
    )

    model = PaperUNet3D(
        in_channels=config.input_channels,
        out_channels=config.output_channels,
        base_channels=args.base_channels,
        dropout_p=config.dropout_p,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        betas=config.betas,
    )
    ssim_loss = SSIM3DLoss(window_size=args.ssim_window_size, data_range=2.0).to(device)

    best_val = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            ssim_loss,
            optimizer,
            args.max_train_batches,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            device,
            ssim_loss,
            optimizer=None,
            max_batches=args.max_val_batches,
        )
        elapsed = time.perf_counter() - start
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "seconds": elapsed,
        }
        history.append(row)
        print(json.dumps(row, indent=2))

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            save_checkpoint(output_dir / "best_validation_loss.pt", model, optimizer, epoch, val_metrics, args)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
