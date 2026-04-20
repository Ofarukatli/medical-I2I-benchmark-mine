# Medical I2I Benchmark: Flow Matching Adaptation

This working tree is adapted for the flow matching part of the original
`medical-I2I-benchmark` repository only.

The adapted flow pipeline supports paired, registered, grayscale medical image
translation where each sample is one side-by-side PNG:

- left half: source/input image
- right half: target/output image

The non-flow benchmark methods are intentionally not refactored here. Pix2Pix,
diffusion, ControlNet, and other historical scripts may still exist in the
repository, but the maintained entry point for this adaptation is:

```bash
python scripts/flow_matching.py
```

## What changed for flow matching

- Added `PairedSideBySidePNGsDataset` for task folders such as `PD_T2`.
- Replaced T1/T2-specific flow scripts with a generic `source` to `target` flow pipeline.
- Added a Python 3.12-friendly local time-conditioned U-Net for flow matching.
- Removed the flow path dependency on `monai-generative` and WandB.
- Added direct grayscale metrics: PSNR, SSIM, MSE, and MAE.
- Added optional LPIPS evaluation with `--lpips` if the optional package is installed.
- Added prediction saving for source, target, prediction, triptych images, tensors, and CSV metrics.

## Expected dataset structure

```text
/auto/data2/odalmaz/Datasets/IXI/
├── PD_T1/
│   ├── train/
│   ├── val/
│   └── test/
├── PD_T2/
│   ├── train/
│   │   ├── 1.png
│   │   ├── 2.png
│   │   └── ...
│   ├── val/
│   └── test/
├── T1_PD/
├── T1_T2/
├── T2_PD/
└── T2_T1/
```

Each PNG is expected to be grayscale and side-by-side. For 256x256 images, the
stored PNG is 512x256:

```text
┌───────────────512 px───────────────┐
│ source 256x256 │ target 256x256    │ 256 px
└────────────────┴───────────────────┘
```

The task folder defines the semantic direction. For `PD_T2`, the left half is
PD and the right half is T2.

## Linux server setup

Use Python 3.12 on the Linux server. The commands below assume the repository is
already cloned on the server.

```bash
cd /path/to/medical-I2I-benchmark

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
```

Install PyTorch with CUDA support first. For a current RTX 4090 setup, use the
official PyTorch CUDA wheel. The PyTorch selector currently provides CUDA 12.8
wheels, so the recommended command is:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

If your server driver/runtime requires another supported CUDA wheel, use the
official selector at https://pytorch.org/get-started/locally/ and keep the rest
of the setup the same.

Install the flow pipeline dependencies and the local package:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Optional LPIPS support:

```bash
python -m pip install -e ".[lpips]"
```

Verify CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Train on PD_T2

```bash
python scripts/flow_matching.py train \
  --dataset-root /auto/data2/odalmaz/Datasets/IXI \
  --task-name PD_T2 \
  --image-size 256 \
  --batch-size 6 \
  --epochs 300 \
  --lr 3e-4 \
  --lr-min 1e-6 \
  --num-workers 8 \
  --device cuda \
  --seed 42 \
  --generation-steps 100 \
  --output-dir /auto/data2/odalmaz/flow_outputs \
  --checkpoint-dir /auto/data2/odalmaz/flow_checkpoints \
  --experiment-name pd_t2_source_flow_seed42
```

By default, the flow starts from the registered source image and learns the
source-to-target velocity field. This is the recommended mode for paired
one-to-one translation. A conditional noise-start variant is available with
`--start-mode noise`, but it is not the default.

Training writes:

```text
/auto/data2/odalmaz/flow_outputs/
└── paired-flow-unet/PD_T2/pd_t2_source_flow_seed42/
    ├── config.json
    ├── training_history.csv
    └── validation_previews/

/auto/data2/odalmaz/flow_checkpoints/
└── paired-flow-unet/PD_T2/pd_t2_source_flow_seed42/
    ├── checkpoint_pd_t2_source_flow_seed42_best.pth
    ├── checkpoint_pd_t2_source_flow_seed42_last.pth
    └── checkpoint_pd_t2_source_flow_seed42_epoch_XXXX.pth
```

## Validate a checkpoint

```bash
python scripts/flow_matching.py validate \
  --dataset-root /auto/data2/odalmaz/Datasets/IXI \
  --task-name PD_T2 \
  --split val \
  --image-size 256 \
  --batch-size 6 \
  --num-workers 8 \
  --device cuda \
  --generation-steps 100 \
  --checkpoint-path /auto/data2/odalmaz/flow_checkpoints/paired-flow-unet/PD_T2/pd_t2_source_flow_seed42/checkpoint_pd_t2_source_flow_seed42_best.pth \
  --output-dir /auto/data2/odalmaz/flow_outputs
```

Validation writes outputs under:

```text
/auto/data2/odalmaz/flow_outputs/
└── paired-flow-unet/PD_T2/val/checkpoint_pd_t2_source_flow_seed42_best/
    ├── prediction/
    ├── source/
    ├── target/
    ├── triptych/
    ├── tensors/
    ├── metrics_per_image.csv
    └── metrics_summary.csv
```

## Run inference on PD_T2 test

```bash
python scripts/flow_matching.py infer \
  --dataset-root /auto/data2/odalmaz/Datasets/IXI \
  --task-name PD_T2 \
  --split test \
  --image-size 256 \
  --batch-size 6 \
  --num-workers 8 \
  --device cuda \
  --generation-steps 100 \
  --checkpoint-path /auto/data2/odalmaz/flow_checkpoints/paired-flow-unet/PD_T2/pd_t2_source_flow_seed42/checkpoint_pd_t2_source_flow_seed42_best.pth \
  --output-dir /auto/data2/odalmaz/flow_outputs
```

Inference writes the same folder structure as validation, with `test` in the
path:

```text
/auto/data2/odalmaz/flow_outputs/
└── paired-flow-unet/PD_T2/test/checkpoint_pd_t2_source_flow_seed42_best/
```

Because your test PNGs include the right-half target, inference also reports
PSNR, SSIM, MSE, and MAE by default.

## CLI reference

```bash
python scripts/flow_matching.py --help
python scripts/flow_matching.py train --help
python scripts/flow_matching.py validate --help
python scripts/flow_matching.py infer --help
```

Important options:

| Option | Purpose |
| --- | --- |
| `--dataset-root` | Root directory containing task folders such as `PD_T2`. |
| `--task-name` | Translation direction folder, for example `PD_T2`, `T1_T2`, `T2_PD`. |
| `--split` | Split for validation/inference: `train`, `val`, or `test`. |
| `--image-size` | Size of each half after splitting, default `256`. |
| `--batch-size` | Batch size. |
| `--lr`, `--lr-min` | Initial and minimum learning rates. |
| `--epochs` | Training epochs. |
| `--num-workers` | DataLoader worker count. |
| `--output-dir` | Root for generated predictions, previews, and metric CSVs. |
| `--checkpoint-dir` | Root for training checkpoints. |
| `--checkpoint-path` | Checkpoint used by `validate` or `infer`. |
| `--device` | `cuda`, `cuda:0`, `cpu`, or `auto`. |
| `--seed` | Random seed. |
| `--generation-steps` | Euler integration steps for generation. |
| `--start-mode` | `source` for paired one-to-one translation, `noise` for conditional noise-start flow. |
| `--lpips` | Optional LPIPS metric if installed with `.[lpips]`. |

## Flow path files

- `src/t1t2converter/datasets.py`: paired side-by-side PNG dataset.
- `src/t1t2converter/flow_model.py`: time-conditioned paired flow U-Net.
- `src/t1t2converter/flow_utils.py`: generation, metrics, saving, and reproducibility helpers.
- `src/t1t2converter/flow_cli.py`: train/validate/infer CLI implementation.
- `scripts/flow_matching.py`: canonical script entry point.
- `scripts/unetflow-t1t2.py` and `scripts/unetflow-noiset1t2.py`: compatibility wrappers only.
