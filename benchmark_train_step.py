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
    parser = argparse.ArgumentParser(description="Benchmark one FP32 train step.")
    parser.add_argument("--dataset-root", default="BraTS_1000_200_51")
    parser.add_argument("--cache-root", default="cache/reproduce_2511_20202")
    parser.add_argument("--mode", choices=("none", "sample", "case"), default="none")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PaperTrainingConfig()
    cache_root = None if args.mode == "none" else args.cache_root
    cache_format = "auto" if args.mode == "none" else args.mode
    device = torch.device(args.device)

    dataloader = create_inpainting_dataloader(
        dataset_root=args.dataset_root,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        crop_size=config.crop_size,
        cache_root=cache_root,
        cache_format=cache_format,
        shuffle=False,
        report_missing=False,
    )
    model = PaperUNet3D(
        in_channels=config.input_channels,
        out_channels=config.output_channels,
        base_channels=args.base_channels,
        dropout_p=config.dropout_p,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=config.betas)
    ssim_loss = SSIM3DLoss(window_size=3, data_range=2.0).to(device)

    timings = []
    iterator = iter(dataloader)
    for step in range(1, args.steps + 1):
        start = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            batch = next(iterator)
        load_done = time.perf_counter()

        x = batch["x"].to(device)
        target = batch["target"].to(device)
        healthy_mask = batch["healthy_mask"].to(device)
        union_mask = batch["union_mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        pred_raw = model(x)
        pred_full = compose_pred_full(pred_raw, x, union_mask)
        loss, parts = paper_inpainting_loss(
            pred_full,
            target,
            healthy_mask,
            ssim_loss_fn=ssim_loss,
        )
        loss.backward()
        optimizer.step()
        end = time.perf_counter()
        timings.append(
            {
                "step": step,
                "data_seconds": load_done - start,
                "train_seconds": end - load_done,
                "total_seconds": end - start,
                "loss": float(loss.detach().cpu()),
                "mae_healthy": float(parts["mae_healthy"].cpu()),
                "ssim_loss": float(parts["ssim_loss"].cpu()),
            }
        )

    result = {
        "mode": args.mode,
        "cache_root": str(Path(args.cache_root)),
        "split": args.split,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "base_channels": args.base_channels,
        "timings": timings,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
