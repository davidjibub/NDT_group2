# BraTS Train Healthy Mask Variants

Append four extra FastWDM healthy tissue mask variants to each case in:

```text
D:\Learing_TANG\TaskInpainting\Group_InpaintingUnet\BraTS_1000_200_51\train
```

The official five-file case contents are preserved. The script only adds:

```text
<case>-mask-healthy-v01.nii.gz
<case>-mask-healthy-v02.nii.gz
<case>-mask-healthy-v03.nii.gz
<case>-mask-healthy-v04.nii.gz
```

## Quick Check

```powershell
python run_brats_train_healthy_mask_variants.py --dry-run --case-limit 3
python run_brats_train_healthy_mask_variants.py --case-limit 3 --workers 1
```

## Full Run

```powershell
python run_brats_train_healthy_mask_variants.py --workers 4
```

By default, existing variant files are skipped. Add `--overwrite` to rebuild them.

## Reports

Reports are written under `outputs`:

```text
brats_train_healthy_variants_manifest.csv
brats_train_healthy_variants_manifest.json
brats_train_healthy_variants_summary.json
```

## Reproduction Data Flow

The paper-reproduction path is locked by:

```text
configs/reproduce_2511_20202.yaml
```

The dataloader does not use the fixed official `t1n-voided.nii.gz` as training input.
For each sample it reads `t1n`, one healthy mask variant, and `mask-unhealthy`, then
builds `union_mask` and `t1n_voided` on the fly.

Quick smoke test:

```powershell
python brats_inpainting_dataloader.py --dataset-root BraTS_1000_200_51 --split val --batch-size 1
```

Prepare case-level cache. `t1n_norm_crop` is stored once per case, masks are
stored as `uint8`, and `union_mask` / `t1n_voided` are rebuilt when loading:

```powershell
python prepare_cache_reproduce.py --dataset-root BraTS_1000_200_51 --cache-root cache/reproduce_2511_20202 --split all --workers 4
```

Read through cache:

```powershell
python brats_inpainting_dataloader.py --dataset-root BraTS_1000_200_51 --split val --cache-root cache/reproduce_2511_20202
```

Run a short FP32 eager training smoke test:

```powershell
python train_reproduce.py --dataset-root BraTS_1000_200_51 --cache-root cache/reproduce_2511_20202 --epochs 1 --max-train-batches 1 --max-val-batches 1 --base-channels 4
```

Benchmark one FP32 train step without changing the paper baseline:

```powershell
python benchmark_train_step.py --dataset-root BraTS_1000_200_51 --mode none --steps 1
python benchmark_train_step.py --dataset-root BraTS_1000_200_51 --cache-root cache/reproduce_2511_20202 --mode case --steps 1
```

## Linux Server Setup

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate InpaintingUnet
```

Run the end-to-end smoke test before full training:

```bash
python run_reproduction_smoke.py \
  --dataset-root BraTS_1000_200_51 \
  --cache-root cache/reproduce_2511_20202_smoke \
  --output-dir runs/reproduction_smoke \
  --base-channels 4
```

Prepare the full case-level cache:

```bash
python prepare_cache_reproduce.py \
  --dataset-root BraTS_1000_200_51 \
  --cache-root cache/reproduce_2511_20202 \
  --split all \
  --workers 4 \
  --cache-format case
```

Launch the paper-faithful FP32 eager baseline:

```bash
python train_reproduce.py \
  --dataset-root BraTS_1000_200_51 \
  --cache-root cache/reproduce_2511_20202 \
  --cache-format case \
  --output-dir runs/reproduce_2511_20202 \
  --epochs 500 \
  --batch-size 1 \
  --num-workers 4
```
