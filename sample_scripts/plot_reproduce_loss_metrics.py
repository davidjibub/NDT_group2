from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = PROJECT_ROOT / "server_results" / "reproduce_2511_20202"
DEFAULT_RESULTS_DIR = DEFAULT_RUN_DIR / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot train/validation loss with val/test SSIM, PSNR, and MSE trends."
    )
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--output-name", default="loss_with_val_test_metrics.png")
    return parser.parse_args()


def load_inputs(run_dir: Path, results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    history_path = run_dir / "history.csv"
    summary_path = results_dir / "metrics" / "metrics_summary_by_checkpoint_split.csv"
    if not history_path.is_file():
        raise FileNotFoundError(f"Missing history CSV: {history_path}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing metrics summary CSV: {summary_path}")

    history = pd.read_csv(history_path)
    summary = pd.read_csv(summary_path)
    required_history = {"epoch", "train_loss", "val_loss"}
    required_summary = {"epoch", "split", "ssim_mean", "psnr_mean", "mse_mean"}
    missing_history = required_history - set(history.columns)
    missing_summary = required_summary - set(summary.columns)
    if missing_history:
        raise ValueError(f"history.csv missing columns: {sorted(missing_history)}")
    if missing_summary:
        raise ValueError(f"metrics summary missing columns: {sorted(missing_summary)}")
    return history, summary


def plot_curves(history: pd.DataFrame, summary: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = summary.sort_values(["split", "epoch"])

    fig, axes = plt.subplots(4, 1, figsize=(13, 15), sharex=True)
    fig.suptitle("Training Loss with Healthy-Mask Val/Test Metrics", fontsize=15)

    axes[0].plot(history["epoch"], history["train_loss"], color="tab:blue", linewidth=1.6, label="train loss")
    axes[0].plot(history["epoch"], history["val_loss"], color="tab:orange", linewidth=1.6, label="valid loss")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Train and Validation Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    plot_specs = [
        ("ssim_mean", "SSIM", "Mean SSIM", "tab:green"),
        ("psnr_mean", "PSNR", "Mean PSNR", "tab:purple"),
        ("mse_mean", "MSE", "Mean MSE", "tab:red"),
    ]
    split_styles = {
        "val": {"marker": "o", "linestyle": "-", "label": "validation"},
        "test": {"marker": "s", "linestyle": "--", "label": "test"},
    }
    for ax, (column, metric_name, ylabel, color) in zip(axes[1:], plot_specs):
        for split, group in summary.groupby("split"):
            style = split_styles.get(split, {"marker": "o", "linestyle": "-", "label": split})
            ax.plot(
                group["epoch"],
                group[column],
                color=color,
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.8,
                markersize=5,
                label=f"{style['label']} {metric_name}",
            )
        ax.set_ylabel(ylabel)
        ax.set_title(f"Healthy-Mask {metric_name} by Checkpoint")
        ax.grid(alpha=0.25)
        ax.legend(loc="best")

    axes[-1].set_xlabel("epoch")
    all_epochs = sorted(set(history["epoch"].astype(int)) | set(summary["epoch"].astype(int)))
    if all_epochs:
        max_epoch = max(all_epochs)
        ticks = [epoch for epoch in range(0, max_epoch + 1, 10)]
        if 1 not in ticks:
            ticks = [1] + ticks
        axes[-1].set_xticks(sorted(set(ticks)))

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    results_dir = Path(args.results_dir)
    history, summary = load_inputs(run_dir, results_dir)
    output_path = results_dir / "figures" / args.output_name
    plot_curves(history, summary, output_path)
    print(f"Saved figure: {output_path}")


if __name__ == "__main__":
    main()
